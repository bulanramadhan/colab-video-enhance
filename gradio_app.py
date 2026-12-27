#!/usr/bin/env python3
"""Authenticated Gradio front end for the Colab anime enhancement worker."""
from __future__ import annotations

import copy
import json
import os
import re
import secrets
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import gradio as gr

import job_store

REPO_DIR = Path(__file__).resolve().parent
DRIVE_ROOT = Path("/content/drive/MyDrive/colab-projects/video-enhance")
SOURCE_DIR = DRIVE_ROOT / "source"
OUTPUT_DIR = Path(os.environ.get("ANIME_ENHANCE_OUTPUT_DIR", str(DRIVE_ROOT / "output")))
PROFILE_DIR = DRIVE_ROOT / "profiles"
MODEL_DIR = DRIVE_ROOT / "models"
LOG_DIR = Path(os.environ.get("ANIME_ENHANCE_LOG_DIR", str(DRIVE_ROOT / "log")))
WORKER = REPO_DIR / "anime_enhance.py"
DEFAULT_CONFIG = REPO_DIR / "config" / "default.json"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}

JOB_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
ACTIVE_PROCESS: subprocess.Popen[str] | None = None
ACTIVE_QUEUE_JOB_ID: str | None = None
QUEUE_WAKE = threading.Event()
STOP_REQUESTED = threading.Event()
JOB_STATE_FILE = LOG_DIR / "gradio-job-state.json"
RECENT_LOGS: deque[str] = deque(maxlen=500)
PROGRESS_RE = re.compile(
    r"Progres\s+(\d+)/(\d+)\s+\(([\d.]+)%\).*?estimasi sisa\s+([0-9:]+)",
    re.IGNORECASE,
)


def log(message: str) -> None:
    line = f"[GRADIO] {message}"
    print(line, flush=True)
    with STATE_LOCK:
        RECENT_LOGS.append(line)


def save_job_state(status: str, progress: float, eta: str, logs: str, output: str | None = None) -> None:
    """Persist latest job UI state on Drive for browser reconnection."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"status": str(status), "progress": float(progress), "eta": str(eta),
               "logs": str(logs)[-60000:], "output": output, "updated_at": time.time()}
    temporary = JOB_STATE_FILE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(JOB_STATE_FILE)
    if ACTIVE_QUEUE_JOB_ID:
        job_store.update_job(
            ACTIVE_QUEUE_JOB_ID, progress=payload["progress"], eta=payload["eta"],
            logs=payload["logs"], output=payload["output"],
        )


def read_job_state() -> dict:
    try:
        value = json.loads(JOB_STATE_FILE.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, json.JSONDecodeError):
        return {"status": "Siap.", "progress": 0, "eta": "—", "logs": "", "output": None}


def poll_job_state():
    state = read_job_state()
    queue = job_store.list_jobs(1)
    if queue and queue[0]["status"] == "queued":
        queued = queue[0]
        paused = job_store.is_queue_paused()
        prefix = "Antrean dijeda" if paused else "Menunggu antrean"
        return (f"{prefix}: {queued['source']} ({queued['job_id']})", 0.0,
                "Dijeda" if paused else "Menunggu", state.get("logs", ""), None)
    output = state.get("output")
    if output and not Path(output).is_file():
        output = None
    return (state.get("status", "Status tidak tersedia."), float(state.get("progress", 0) or 0),
            state.get("eta", "—"), state.get("logs", ""), output)

def deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_default_config() -> dict:
    with DEFAULT_CONFIG.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def list_videos() -> list[str]:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        path.name for path in SOURCE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def probe_source_video(filename: str) -> dict:
    """Read native dimensions and average frame rate without changing the source."""
    if not filename:
        raise ValueError("Pilih video terlebih dahulu.")
    source = (SOURCE_DIR / Path(filename).name).resolve()
    if source.parent != SOURCE_DIR.resolve() or not source.is_file():
        raise FileNotFoundError("Video tidak ditemukan di folder source.")
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate",
        "-of", "json", str(source),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
        streams = json.loads(result.stdout).get("streams", [])
        if not streams:
            raise ValueError("Video tidak memiliki stream gambar.")
        stream = streams[0]
        rate = stream.get("avg_frame_rate") or "0/0"
        numerator, _, denominator = rate.partition("/")
        fps_value = float(numerator) / float(denominator or 0) if float(denominator or 0) else 0.0
        if fps_value <= 0:
            rate = stream.get("r_frame_rate") or "0/0"
            numerator, _, denominator = rate.partition("/")
            fps_value = float(numerator) / float(denominator or 0) if float(denominator or 0) else 0.0
        width_value, height_value = int(stream["width"]), int(stream["height"])
    except FileNotFoundError:
        # OpenCV is already a worker dependency; use it if ffprobe is not on PATH.
        import cv2
        capture = cv2.VideoCapture(str(source))
        try:
            width_value = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height_value = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps_value = float(capture.get(cv2.CAP_PROP_FPS))
        finally:
            capture.release()
    if width_value < 2 or height_value < 2 or fps_value <= 0:
        raise ValueError("Metadata resolusi/FPS video tidak dapat dibaca.")
    return {"width": width_value, "height": height_value, "fps": fps_value}


def source_defaults_for_ui(filename: str):
    """Return native source settings for the three output controls and a status note."""
    try:
        info = probe_source_video(filename)
        fps_value = round(float(info["fps"]), 3)
        note = (
            f"**Default mengikuti video sumber:** {info['width']} × {info['height']} "
            f"· {fps_value:g} FPS. Enhancement tidak mengubah resolusi/FPS kecuali Anda mengedit nilainya "
            "atau mengaktifkan interpolasi."
        )
        return (
            gr.update(value=info["width"]),
            gr.update(value=info["height"]),
            gr.update(value=fps_value),
            note,
        )
    except Exception as exc:
        return (
            gr.update(), gr.update(), gr.update(),
            f"**Metadata video tidak terbaca:** {type(exc).__name__}: {exc}",
        )


def apply_preset_for_video(preset: str, filename: str):
    """Apply quality-only preset values while keeping native source dimensions/FPS."""
    values = list(preset_values(preset))
    if filename:
        info = probe_source_video(filename)
        values[0], values[1], values[2] = (
            info["width"], info["height"], round(float(info["fps"]), 3)
        )
    return (*values, f"Preset {preset} diterapkan; resolusi dan FPS mengikuti video sumber.")


def list_profiles() -> list[str]:
    names = {"(Tanpa profil)"}
    for root in (PROFILE_DIR, REPO_DIR / "profiles" / "custom"):
        if root.is_dir():
            names.update(path.stem for path in root.glob("*.json") if path.is_file())
    return ["(Tanpa profil)", *sorted(names - {"(Tanpa profil)"})]


def load_profile(name: str) -> dict:
    if not name or name == "(Tanpa profil)":
        return {}
    safe_name = Path(name).name
    candidates = (
        PROFILE_DIR / f"{safe_name}.json",
        REPO_DIR / "profiles" / "custom" / f"{safe_name}.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            with candidate.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
            if not isinstance(value, dict):
                raise ValueError(f"Profil {safe_name} harus berupa object JSON.")
            return value
    raise FileNotFoundError(f"Profil tidak ditemukan: {safe_name}")


def preset_values(preset: str):
    if preset == "Cepat":
        return 1280, 720, 30, True, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "h264_nvenc"
    if preset == "Bagus":
        return 1920, 1080, 60, True, True, 0.0, 0.20, 0.25, 0.15, 0.10, 0.15, "hevc_nvenc"
    return 1920, 1080, 60, True, False, 0.0, 0.15, 0.20, 0.10, 0.05, 0.08, "h264_nvenc"


def apply_preset(preset: str):
    values = preset_values(preset)
    return (*values, f"Preset {preset} diterapkan. Nilai lanjutan tetap dapat diubah.")


def apply_profile_to_controls(name: str, preset: str):
    """Load a profile into visible controls; later user edits remain authoritative."""
    if not name or name == "(Tanpa profil)":
        values = (*preset_values(preset), 20, 2, True, True)
        notice = "Tanpa profil. Menggunakan preset dan nilai web yang terlihat."
        return (*values[:4], "AnimeVideoV3 (khusus video anime)", *values[4:], notice)
    config = deep_merge(load_default_config(), load_profile(name))
    target = config.get("target", {})
    upscale = config.get("upscale", {})
    image = config.get("image", {})
    temporal = config.get("temporal", {})
    output = config.get("output", {})
    values = (
        int(target.get("width", 1280)),
        int(target.get("height", 720)),
        float(target.get("fps", 30)),
        bool(upscale.get("enabled", False)),
        bool(temporal.get("interpolation_enabled", False)),
        float(image.get("denoise_strength", 0)),
        float(image.get("sharpen_strength", 0)),
        float(image.get("detail_recovery", 0)),
        float(image.get("line_art_strength", 0)),
        float(temporal.get("temporal_denoise_strength", 0)),
        float(temporal.get("temporal_consistency_strength", 0)),
        str(output.get("video_codec", "h264_nvenc")),
        int(output.get("crf", 20)),
        int(upscale.get("batch_size", 2)),
        bool(upscale.get("half_precision", True)),
        bool(target.get("preserve_aspect_ratio", True)),
    )
    model_choice = "AnimeVideoV3 (khusus video anime)" if upscale.get("model", "realesr-animevideov3") == "realesr-animevideov3" else "Real-ESRGAN x4plus Anime"
    return (*values[:4], model_choice, *values[4:], f"Profil '{name}' dimuat ke kontrol. Perubahan web setelah ini menjadi nilai akhir.")


def refresh_video_choices():
    choices = list_videos()
    return gr.update(choices=choices, value=choices[0] if choices else None)


def refresh_profile_choices():
    choices = list_profiles()
    return gr.update(choices=choices, value="(Tanpa profil)")


def preview_video(
    filename, preset, profile_name, width, height, fps, enable_upscale, model_choice,
    enable_interpolation, denoise, sharpen, detail, line_art,
    temporal_denoise, temporal_consistency, codec, crf, batch_size,
    fp16, preserve_aspect,
):
    """Render a real five-second enhancement preview with current web settings."""
    global ACTIVE_PROCESS
    if not JOB_LOCK.acquire(blocking=False):
        yield None, "Job lain sedang berjalan; preview menunggu job selesai.", ""
        return
    STOP_REQUESTED.clear()
    preview_work = None
    log_lines: deque[str] = deque(maxlen=250)
    try:
        preview_work = Path(tempfile.mkdtemp(prefix="anime-preview-", dir="/content"))
        preview_input = preview_work / "preview-input.mp4"
        preview_dir = OUTPUT_DIR / ".previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        preview_output = preview_dir / "preview-input_preview.mp4"
        log_path = LOG_DIR / f"preview-{time.strftime('%Y%m%d-%H%M%S')}.log"
        if not filename:
            raise gr.Error("Pilih video dari folder source terlebih dahulu.")
        config, source = build_job_config(
            filename, preset, profile_name, width, height, fps,
            enable_upscale, model_choice, enable_interpolation, denoise, sharpen,
            detail, line_art, temporal_denoise, temporal_consistency,
            codec, crf, batch_size, fp16, preserve_aspect,
        )
        source = source.resolve()
        if source.parent != SOURCE_DIR.resolve() or not source.is_file():
            raise gr.Error("File sumber tidak ditemukan atau nama file tidak valid.")
        log(f"Membuat preview enhancement 5 detik: {source.name}")
        cut_command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source), "-t", "5", "-map", "0:v:0", "-an",
            "-c:v", "h264_nvenc", "-preset", "p2", "-rc", "vbr",
            "-cq", "24", "-b:v", "0", "-pix_fmt", "yuv420p",
            str(preview_input),
        ]
        cut_result = subprocess.run(
            cut_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        if cut_result.returncode or not preview_input.is_file():
            raise gr.Error("Gagal membuat klip preview 5 detik: " + cut_result.stdout[-1200:])
        if STOP_REQUESTED.is_set():
            yield None, "Preview dihentikan.", "\n".join(log_lines)
            return

        config["input"]["path"] = str(preview_input)
        config["output"].update(
            directory=str(preview_dir),
            suffix="_preview",
            container="mp4",
            overwrite=True,
            keep_subtitles=False,
        )
        preview_output.unlink(missing_ok=True)
        worker_command = [
            sys.executable, "-u", str(WORKER),
            "--config-json", json.dumps(config, ensure_ascii=False),
        ]
        with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
            process = subprocess.Popen(
                worker_command, cwd=str(REPO_DIR), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", bufsize=1, start_new_session=True,
            )
            with STATE_LOCK:
                ACTIVE_PROCESS = process
            assert process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.rstrip()
                print(line, flush=True)
                log_file.write(line + "\n")
                log_lines.append(line)
                yield None, "Sedang memproses preview 5 detik...", "\n".join(log_lines)
            return_code = process.wait()
            with STATE_LOCK:
                ACTIVE_PROCESS = None
        if STOP_REQUESTED.is_set():
            yield None, "Preview dihentikan.", "\n".join(log_lines)
            return
        if return_code != 0:
            yield None, f"Preview gagal (exit {return_code}).", "\n".join(log_lines)
            return
        if not preview_output.is_file():
            yield None, "Worker selesai tetapi file preview tidak ditemukan.", "\n".join(log_lines)
            return
        log(f"Preview enhancement siap: {preview_output}")
        yield str(preview_output), "Preview hasil enhancement (5 detik) siap.", "\n".join(log_lines)
    except Exception as exc:
        message = f"Preview ERROR: {type(exc).__name__}: {exc}"
        log(message)
        log_lines.append(message)
        yield None, message, "\n".join(log_lines)
    finally:
        with STATE_LOCK:
            ACTIVE_PROCESS = None
        if preview_work is not None:
            shutil.rmtree(preview_work, ignore_errors=True)
        JOB_LOCK.release()


def build_job_config(
    filename: str,
    preset: str,
    profile_name: str,
    width: int,
    height: int,
    fps: float,
    enable_upscale: bool,
    model_choice: str,
    enable_interpolation: bool,
    denoise: float,
    sharpen: float,
    detail: float,
    line_art: float,
    temporal_denoise: float,
    temporal_consistency: float,
    codec: str,
    crf: int,
    batch_size: int,
    fp16: bool,
    preserve_aspect: bool,
) -> tuple[dict, Path]:
    if not filename:
        raise ValueError("Pilih video dari folder source.")
    source = (SOURCE_DIR / Path(filename).name).resolve()
    if source.parent != SOURCE_DIR.resolve() or not source.is_file():
        raise ValueError("File video tidak ditemukan di folder source.")
    config = deep_merge(load_default_config(), load_profile(profile_name))

    # Apply every visible web control AFTER loading the profile. This ordering
    # is intentional: a selected profile is a base, never an invisible override.
    config.setdefault("input", {})["path"] = str(source)
    config.setdefault("output", {}).update(
        directory=str(OUTPUT_DIR),
        suffix="_enhanced",
        container="mp4",
        video_codec=codec,
        crf=int(crf),
        preset="veryfast" if preset == "Cepat" else "fast",
        overwrite=True,
        keep_subtitles=True,
        audio_mode="copy",
    )
    config.setdefault("target", {}).update(
        width=int(width), height=int(height), fps=float(fps),
        preserve_aspect_ratio=bool(preserve_aspect), crop=False,
    )
    config.setdefault("upscale", {}).update(
        enabled=bool(enable_upscale),
        backend="realesrgan",
        model=("realesr-animevideov3" if model_choice == "AnimeVideoV3 (khusus video anime)" else "RealESRGAN_x4plus_anime_6B"),
        scale=2,
        batch_size=int(batch_size),
        half_precision=bool(fp16),
    )
    config.setdefault("image", {}).update(
        denoise_strength=float(denoise),
        deblur_strength=0.0,
        sharpen_strength=float(sharpen),
        detail_recovery=float(detail),
        line_art_strength=float(line_art),
    )
    config.setdefault("temporal", {}).update(
        interpolation_enabled=bool(enable_interpolation),
        interpolation_backend="rife",
        target_fps=float(fps),
        temporal_denoise_strength=float(temporal_denoise),
        temporal_consistency_strength=float(temporal_consistency),
        half_precision=bool(fp16),
    )
    config.setdefault("processing", {}).update(device="cuda", keep_temp=False)
    config.setdefault("runtime", {}).update(
        log_dir=str(LOG_DIR),
        profile_dir=str(PROFILE_DIR),
        model_dir=str(MODEL_DIR),
    )

    # The worker uses the compact realesr-animevideov3 CUDA backend. The
    # worker skips AI when the source already meets the requested canvas.
    return config, source


def request_stop():
    global ACTIVE_PROCESS
    STOP_REQUESTED.set()
    with STATE_LOCK:
        process = ACTIVE_PROCESS
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            log("Perintah Stop dikirim ke worker.")
            return "Menghentikan job..."
        except ProcessLookupError:
            return "Worker sudah berhenti."
        except Exception as exc:
            log(f"Gagal menghentikan worker: {exc}")
            return f"Gagal menghentikan worker: {exc}"
    return "Tidak ada job yang sedang berjalan."


def _run_job_background(
    filename, preset, profile_name, width, height, fps, enable_upscale, model_choice,
    enable_interpolation, denoise, sharpen, detail, line_art,
    temporal_denoise, temporal_consistency, codec, crf, batch_size, fp16, preserve_aspect,
    config_override: dict | None = None,
):
    global ACTIVE_PROCESS
    if not JOB_LOCK.acquire(blocking=False):
        save_job_state("Job lain masih berjalan. Tunggu sampai selesai.", 0, "—", "Job aktif; permintaan baru ditolak.")
        return

    STOP_REQUESTED.clear()
    output_path = None
    log_path = None
    log_lines: deque[str] = deque(maxlen=500)
    started = time.monotonic()
    try:
        if config_override is None:
            config, source = build_job_config(
                filename, preset, profile_name, width, height, fps,
                enable_upscale, model_choice, enable_interpolation, denoise, sharpen,
                detail, line_art, temporal_denoise, temporal_consistency,
                codec, crf, batch_size, fp16, preserve_aspect,
            )
        else:
            config = copy.deepcopy(config_override)
            source = Path(config.get("input", {}).get("path", "")).resolve()
            if source.parent != SOURCE_DIR.resolve() or not source.is_file():
                raise ValueError("File sumber antrean tidak ditemukan di folder source.")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        output_config = config.get("output", {})
        output_suffix = str(output_config.get("suffix", "_enhanced"))
        output_container = str(output_config.get("container", "mp4")).lstrip(".")
        output_directory = Path(output_config.get("directory", str(OUTPUT_DIR)))
        output_path = output_directory / f"{source.stem}{output_suffix}.{output_container}"
        log_path = LOG_DIR / f"gradio-{time.strftime('%Y%m%d-%H%M%S')}.log"
        command = [
            sys.executable, "-u", str(WORKER),
            "--config-json", json.dumps(config, ensure_ascii=False),
        ]
        log(f"Memulai job: {source.name} | preset={preset} | profile={profile_name}")
        save_job_state("Menyiapkan worker...", 0, "Menghitung...", "")
        log("Konfigurasi web diterapkan setelah profil; pilihan web menjadi nilai akhir.")
        with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
            process = subprocess.Popen(
                command,
                cwd=str(REPO_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=True,
            )
            with STATE_LOCK:
                ACTIVE_PROCESS = process
            progress = 0.0
            eta = "Menghitung..."
            status = "Memproses..."
            last_state_write = 0.0
            assert process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.rstrip()
                print(line, flush=True)
                log_file.write(line + "\n")
                log_lines.append(line)
                match = PROGRESS_RE.search(line)
                if match:
                    progress = float(match.group(3))
                    eta = match.group(4)
                if "Tahap RIFE dimulai" in line:
                    progress = max(progress, 85.0)
                    eta = "RIFE berjalan"
                    status = "Interpolasi RIFE sedang berjalan..."
                elif "Tahap RIFE selesai" in line:
                    progress = max(progress, 97.0)
                    eta = "Finalisasi"
                    status = "Finalisasi audio/video..."
                if STOP_REQUESTED.is_set():
                    status = "Permintaan Stop diterima..."
                now = time.monotonic()
                if now - last_state_write >= 2.0:
                    save_job_state(status, progress, eta, "\n".join(log_lines))
                    last_state_write = now
            return_code = process.wait()
            with STATE_LOCK:
                ACTIVE_PROCESS = None
            if STOP_REQUESTED.is_set():
                status = "Job dihentikan pengguna."
                progress = 0
                eta = "Dihentikan"
                log("Job dihentikan.")
                save_job_state(status, progress, eta, "\n".join(log_lines))
                return
            if return_code != 0:
                status = f"Job gagal (exit {return_code})."
                log(status)
                save_job_state(status, progress, eta, "\n".join(log_lines))
                return
        elapsed = time.monotonic() - started
        if not output_path.is_file():
            # Worker may use a configured container/suffix; discover only this
            # source's newest output in the configured output directory.
            candidates = sorted(
                OUTPUT_DIR.glob(f"{source.stem}*_enhanced*.mp4"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            output_path = candidates[0] if candidates else None
        if output_path and output_path.is_file():
            status = f"Selesai dalam {elapsed / 60:.1f} menit. Output tersimpan di Drive."
            log(f"Job selesai: {output_path} | durasi proses {elapsed:.1f}s")
            save_job_state(status, 100, "00:00:00", "\n".join(log_lines), str(output_path))
        else:
            status = "Worker selesai tetapi file output tidak ditemukan."
            log(status)
            save_job_state(status, progress, "—", "\n".join(log_lines))
    except Exception as exc:
        message = f"ERROR: {type(exc).__name__}: {exc}"
        log(message)
        log_lines.append(message)
        save_job_state(message, 0, "—", "\n".join(log_lines))
    finally:
        with STATE_LOCK:
            ACTIVE_PROCESS = None
        JOB_LOCK.release()


def run_job(*args):
    """Add a configured video job to the persistent SQLite queue."""
    filename = args[0] if args else ""
    try:
        config, source = build_job_config(*args)
        queued_args = (*args, config)
        job_id = job_store.enqueue(source.name, queued_args)
    except Exception as exc:
        message = f"Gagal menambahkan job ke antrean: {type(exc).__name__}: {exc}"
        log(message)
        return message, 0, "—", message, None
    QUEUE_WAKE.set()
    message = f"Job {job_id} masuk antrean. Video: {filename}. Proses berjalan otomatis sesuai urutan."
    log(message)
    return message, 0, "Menunggu antrean", message, None


def queue_rows():
    rows = job_store.list_jobs(100)
    labels = {
        "queued": "Menunggu", "running": "Diproses", "interrupted": "Terputus",
        "failed": "Gagal", "cancelled": "Dibatalkan", "completed": "Selesai",
    }
    return [
        [row["job_id"], row["source"], labels.get(row["status"], row["status"]),
         round(float(row["progress"] or 0), 1), row["eta"],
         row["position"] if row["status"] == "queued" else None]
        for row in rows
    ]


def refresh_queue_view():
    return queue_rows()


def manage_queue(job_id: str, action: str):
    selected = (job_id or "").strip()
    if not selected:
        return "Masukkan ID job dari tabel antrean.", queue_rows()
    actions = {
        "Naikkan": lambda: job_store.reorder(selected, -1),
        "Turunkan": lambda: job_store.reorder(selected, 1),
        "Hapus antrean": lambda: job_store.remove_queued(selected),
        "Ulangi": lambda: job_store.retry(selected),
    }
    operation = actions.get(action)
    if operation is None:
        return "Perintah antrean tidak dikenal.", queue_rows()
    changed = operation()
    QUEUE_WAKE.set()
    return ("Perubahan antrean berhasil." if changed else
            "Tidak ada perubahan. Pastikan ID benar dan status job sesuai aksi."), queue_rows()


def queue_worker_loop():
    """Run one persisted queue item at a time; queued work survives runtime loss."""
    global ACTIVE_QUEUE_JOB_ID
    while True:
        if job_store.is_queue_paused():
            QUEUE_WAKE.wait(timeout=3)
            QUEUE_WAKE.clear()
            continue
        job = job_store.claim_next()
        if job is None:
            QUEUE_WAKE.wait(timeout=5)
            QUEUE_WAKE.clear()
            continue
        job_id = str(job["job_id"])
        ACTIVE_QUEUE_JOB_ID = job_id
        try:
            args = json.loads(job["args_json"])
            # Preview owns the same GPU/process lock. Wait rather than fail a
            # queued job merely because a preview is currently rendering.
            while JOB_LOCK.locked():
                time.sleep(1)
            _run_job_background(*args)
            state = read_job_state()
            progress = float(state.get("progress", 0) or 0)
            status_text = str(state.get("status", ""))
            output_path = state.get("output")
            if progress >= 100 and output_path and Path(output_path).is_file():
                final_status = "completed"
                job_store.update_job(job_id, status=final_status, progress=100,
                                     eta="00:00:00", output=output_path,
                                     completed_at=time.time(), error=None)
            elif "dihentikan" in status_text.lower():
                job_store.update_job(job_id, status="cancelled", eta="Dihentikan",
                                     error=status_text)
            elif any(word in status_text.lower() for word in ("gagal", "error", "tidak ditemukan")):
                job_store.update_job(job_id, status="failed", eta="Gagal",
                                     error=status_text)
            else:
                job_store.update_job(job_id, status="interrupted", eta="Perlu diperiksa",
                                     error=status_text or "Worker berhenti sebelum status selesai.")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            log(f"Queue job {job_id} gagal: {message}")
            job_store.update_job(job_id, status="failed", eta="Gagal", error=message)
        finally:
            ACTIVE_QUEUE_JOB_ID = None
            QUEUE_WAKE.set()


def set_queue_paused(paused: bool):
    job_store.set_queue_paused(paused)
    QUEUE_WAKE.set()
    message = "Antrean dijeda. Job yang sedang berjalan tetap diselesaikan." if paused else "Antrean dilanjutkan."
    return message, queue_rows()


def start_queue_worker():
    thread = threading.Thread(target=queue_worker_loop, daemon=True, name="enhancement-queue")
    thread.start()
    return thread


def save_profile(
    name, preset, width, height, fps, enable_upscale, model_choice, enable_interpolation,
    denoise, sharpen, detail, line_art, temporal_denoise, temporal_consistency,
    codec, crf, batch_size, fp16, preserve_aspect,
):
    safe = re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", (name or "").strip())
    if not safe or name in (".", ".."):
        raise gr.Error("Nama profil hanya boleh berisi huruf, angka, titik, garis bawah, dan tanda hubung.")
    profile = {
        "target": {
            "width": int(width), "height": int(height), "fps": float(fps),
            "preserve_aspect_ratio": bool(preserve_aspect), "crop": False,
        },
        "upscale": {
            "enabled": bool(enable_upscale), "backend": "realesrgan",
            "model": ("realesr-animevideov3" if model_choice == "AnimeVideoV3 (khusus video anime)" else "RealESRGAN_x4plus_anime_6B"), "scale": 2,
            "batch_size": int(batch_size), "half_precision": bool(fp16),
        },
        "image": {
            "denoise_strength": float(denoise), "deblur_strength": 0.0,
            "sharpen_strength": float(sharpen), "detail_recovery": float(detail),
            "line_art_strength": float(line_art),
        },
        "temporal": {
            "interpolation_enabled": bool(enable_interpolation),
            "interpolation_backend": "rife", "target_fps": float(fps),
            "temporal_denoise_strength": float(temporal_denoise),
            "temporal_consistency_strength": float(temporal_consistency),
            "half_precision": bool(fp16),
        },
        "output": {"video_codec": codec, "crf": int(crf), "overwrite": True},
    }
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    destination = PROFILE_DIR / f"{name.strip()}.json"
    destination.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Profil disimpan: {destination}")
    return f"Profil tersimpan: {destination.name}", gr.update(choices=list_profiles(), value=name.strip())



def upload_source_videos(files):
    """Copy one or more Gradio uploads into the persistent Drive source folder."""
    if not files:
        return gr.update(choices=list_videos(), value=None), "Pilih video terlebih dahulu."
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    if not isinstance(files, (list, tuple)):
        files = [files]
    saved, skipped, errors = [], [], []
    for item in files:
        raw_path = getattr(item, "name", None) or getattr(item, "path", None) or item
        try:
            source = Path(str(raw_path)).expanduser().resolve()
            if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
                skipped.append(source.name if source.name else str(raw_path))
                continue
            destination = SOURCE_DIR / source.name
            if destination.exists():
                if source.stat().st_size == destination.stat().st_size:
                    skipped.append(source.name)
                    continue
                stem, suffix = source.stem, source.suffix
                counter = 2
                while destination.exists():
                    destination = SOURCE_DIR / f"{stem}_{counter}{suffix}"
                    counter += 1
            shutil.copy2(source, destination)
            saved.append(destination.name)
        except Exception as exc:
            errors.append(f"{raw_path}: {type(exc).__name__}: {exc}")
    choices = list_videos()
    selected = saved[-1] if saved else (choices[0] if choices else None)
    message = []
    if saved:
        message.append(f"Berhasil menyimpan {len(saved)} video ke Google Drive/source: " + ", ".join(saved))
    if skipped:
        message.append("Dilewati (format tidak didukung atau file sudah ada): " + ", ".join(skipped))
    if errors:
        message.append("Gagal: " + " | ".join(errors))
    return gr.update(choices=choices, value=selected), "\n".join(message) or "Tidak ada video yang diunggah."

def make_app():
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    videos = list_videos()
    restored = read_job_state()
    restored_output = restored.get("output")
    if restored_output and not Path(restored_output).is_file():
        restored_output = None
    profiles = list_profiles()
    initial_source = videos[0] if videos else None
    try:
        initial_metadata = probe_source_video(initial_source) if initial_source else {
            "width": 1280, "height": 720, "fps": 30.0
        }
        initial_metadata_note = (
            f"**Default mengikuti video sumber:** {initial_metadata['width']} × "
            f"{initial_metadata['height']} · {initial_metadata['fps']:.3f} FPS."
        )
    except Exception as exc:
        initial_metadata = {"width": 1280, "height": 720, "fps": 30.0}
        initial_metadata_note = (
            f"Metadata video awal belum dapat dibaca ({type(exc).__name__}). "
            "Pilih ulang video untuk mencoba membaca resolusi dan FPS."
        )

    custom_css = """
    /* Mobile-first layout: comfortable touch targets and no forced horizontal layout. */
    .gradio-container {width: min(100%, 1440px) !important; max-width: 1440px !important; margin: 0 auto !important; padding: clamp(8px, 2.2vw, 22px) !important;}
    .app-hero {padding: clamp(18px, 4vw, 30px); border-radius: 18px; margin-bottom: 14px;
      background: linear-gradient(120deg, #172554 0%, #1e3a8a 52%, #312e81 100%); color: white;}
    .app-hero h1 {font-size: clamp(23px, 5vw, 36px); line-height: 1.15; margin: 0 0 8px 0; color: white;}
    .app-hero p {opacity: .9; margin: 0; font-size: clamp(13px, 2.5vw, 15px); line-height: 1.5;}
    .section-card {border: 1px solid var(--border-color-primary); border-radius: 15px; padding: clamp(12px, 2.5vw, 18px);}
    .muted-note {color: var(--body-text-color-subdued); font-size: 13px; line-height: 1.5;}
    button {min-height: 44px !important; touch-action: manipulation;}
    input, textarea {font-size: 16px !important;}
    .tab-nav {gap: 6px !important; overflow-x: auto !important; flex-wrap: nowrap !important; scrollbar-width: thin;}
    .tab-nav button {min-height: 44px !important; white-space: nowrap !important; flex: 0 0 auto !important; padding-inline: 14px !important;}
    .queue-table {overflow-x: auto !important;}
    footer {display:none !important;}
    @media (max-width: 700px) {
      .gradio-container {padding: 8px !important;}
      .app-hero {border-radius: 14px; margin-bottom: 10px;}
      .app-hero h1 {font-size: 24px;}
      .app-hero p {font-size: 13px;}
      .gradio-container .row {flex-direction: column !important; align-items: stretch !important; gap: 10px !important;}
      .gradio-container .row > * {min-width: 0 !important; width: 100% !important; flex: 1 1 auto !important;}
      .gradio-container button {width: 100% !important; min-height: 46px !important;}
      .gradio-container .tab-nav {flex-direction: row !important; align-items: stretch !important;}
      .gradio-container .tab-nav button {width: auto !important; min-width: max-content !important;}
      .gradio-container .block {border-radius: 12px;}
      .gradio-container label {font-size: 14px !important;}
      .gradio-container input, .gradio-container textarea, .gradio-container select {font-size: 16px !important;}
      .queue-table table {min-width: 620px;}
    }
    @media (min-width: 701px) {
      .gradio-container .row {align-items: stretch;}
    }
    """
    with gr.Blocks(title="Anime Video Studio", theme=gr.themes.Soft(), css=custom_css) as demo:
        gr.HTML(
            '<div class="app-hero"><h1>Anime Video Studio</h1>'
            '<p>Studio peningkatan kualitas video anime · Google Colab GPU T4 · Google Drive</p></div>'
        )
        with gr.Tabs():
            with gr.Tab("Beranda & Upload", id="home"):
                gr.Markdown("### Perpustakaan video")
                gr.Markdown("Upload video dari perangkat atau pilih video yang sudah tersimpan di Google Drive.")
                with gr.Row():
                    with gr.Column(scale=3, elem_classes=["section-card"]):
                        upload_files = gr.File(
                            label="Upload video dari perangkat",
                            file_count="multiple",
                            file_types=sorted(VIDEO_EXTENSIONS),
                            type="filepath",
                        )
                        upload_button = gr.Button("Upload ke folder source", variant="primary")
                        upload_status = gr.Markdown("Format: MP4, MKV, AVI, MOV, WEBM, M4V.")
                    with gr.Column(scale=2, elem_classes=["section-card"]):
                        gr.Markdown("#### Folder sumber")
                        video = gr.Dropdown(
                            label="Pilih video untuk diproses",
                            choices=videos,
                            value=videos[0] if videos else None,
                            interactive=True,
                        )
                        with gr.Row():
                            refresh_videos = gr.Button("Refresh daftar")
                            open_enhance_hint = gr.Markdown("Pilih tab **Enhancement** untuk mengatur kualitas.")
                upload_button.click(
                    upload_source_videos, inputs=upload_files,
                    outputs=[video, upload_status],
                )
                refresh_videos.click(refresh_video_choices, outputs=video)
                gr.Markdown("### Status pemrosesan")
                status = gr.Textbox(label="Status job", value=restored.get("status", "Siap."), interactive=False)
                with gr.Row():
                    progress = gr.Number(label="Progres (%)", value=float(restored.get("progress", 0) or 0), precision=1, interactive=False)
                    eta = gr.Textbox(label="Estimasi sisa", value=restored.get("eta", "—"), interactive=False)
                output = gr.Video(label="Hasil enhancement terakhir", value=restored_output, interactive=False)
                logs = gr.Textbox(label="Log worker langsung", value=restored.get("logs", ""), lines=10, max_lines=18, interactive=False)
                state_timer = gr.Timer(value=3.0, active=True)
                state_timer.tick(
                    poll_job_state, inputs=None,
                    outputs=[status, progress, eta, logs, output],
                    show_progress="hidden",
                )

            with gr.Tab("Enhancement", id="enhance"):
                gr.Markdown("### Pengaturan enhancement")
                gr.Markdown("Pilih model Real-ESRGAN sesuai kebutuhan. **AnimeVideoV3** direkomendasikan untuk video anime; **x4plus Anime** adalah model anime general yang lebih berat. "
                            "Nilai awal resolusi dan FPS otomatis mengikuti video sumber.")
                with gr.Row():
                    preset = gr.Radio(["Cepat", "Seimbang", "Bagus"], value="Cepat", label="Preset kualitas")
                    profile = gr.Dropdown(choices=profiles, value="(Tanpa profil)", label="Muat profil", scale=2)
                profile_notice = gr.Markdown("Profil menjadi nilai dasar; kontrol di halaman ini menjadi nilai akhir.")
                with gr.Row():
                    width = gr.Number(value=initial_metadata["width"], precision=0, label="Lebar output (px)")
                    height = gr.Number(value=initial_metadata["height"], precision=0, label="Tinggi output (px)")
                    fps = gr.Number(value=round(float(initial_metadata["fps"]), 3), precision=3, label="FPS output")
                source_video_info = gr.Markdown(initial_metadata_note)
                video.change(
                    source_defaults_for_ui,
                    inputs=video,
                    outputs=[width, height, fps, source_video_info],
                    show_progress="hidden",
                )
                with gr.Row():
                    enable_upscale = gr.Checkbox(value=True, label="Aktifkan AI upscaling (CUDA)")
                    model_choice = gr.Dropdown(
                        choices=["AnimeVideoV3 (khusus video anime)", "Real-ESRGAN x4plus Anime"],
                        value="AnimeVideoV3 (khusus video anime)",
                        label="Model AI Real-ESRGAN",
                        info="AnimeVideoV3 lebih ringan untuk video anime; x4plus Anime memakai model anime general yang lebih berat.",
                    )
                    enable_interpolation = gr.Checkbox(value=False, label="Interpolasi RIFE (CUDA)")
                    preserve_aspect = gr.Checkbox(value=True, label="Pertahankan rasio aspek")
                with gr.Accordion("Pengaturan lanjutan", open=False):
                    with gr.Row():
                        denoise = gr.Slider(0, 1, value=0, step=0.05, label="Denoise")
                        sharpen = gr.Slider(0, 1, value=0, step=0.05, label="Sharpen")
                    with gr.Row():
                        detail = gr.Slider(0, 1, value=0, step=0.05, label="Detail recovery")
                        line_art = gr.Slider(0, 1, value=0, step=0.05, label="Line-art enhancement")
                    with gr.Row():
                        temporal_denoise = gr.Slider(0, 1, value=0, step=0.05, label="Temporal denoise")
                        temporal_consistency = gr.Slider(0, 1, value=0, step=0.05, label="Temporal consistency")
                    with gr.Row():
                        codec = gr.Radio(["h264_nvenc", "hevc_nvenc"], value="h264_nvenc", label="Encoder GPU")
                        crf = gr.Slider(14, 30, value=20, step=1, label="Kualitas output (CRF)")
                    with gr.Row():
                        batch_size = gr.Dropdown([1, 2, 3, 4, 6], value=2, label="Batch frame GPU")
                        fp16 = gr.Checkbox(value=True, label="FP16")
                    gr.Markdown('<div class="muted-note">Filter default dinonaktifkan agar proses dasar lebih cepat. Batch dapat diturunkan jika VRAM penuh.</div>')
                with gr.Row():
                    preview_button = gr.Button("Buat preview 5 detik", variant="secondary")
                    start_button = gr.Button("Tambahkan ke antrean", variant="primary")
                    stop_button = gr.Button("Stop proses aktif", variant="stop")
                preview_status = gr.Textbox(label="Status preview", interactive=False)
                preview = gr.Video(label="Preview enhancement 5 detik", interactive=False)
                preview_logs = gr.Textbox(label="Log preview", lines=6, max_lines=12, interactive=False)

                profile.change(
                    apply_profile_to_controls,
                    inputs=[profile, preset],
                    outputs=[width, height, fps, enable_upscale, model_choice, enable_interpolation,
                             denoise, sharpen, detail, line_art, temporal_denoise,
                             temporal_consistency, codec, crf, batch_size, fp16,
                             preserve_aspect, profile_notice],
                )
                preset.change(
                    apply_preset_for_video,
                    inputs=[preset, video],
                    outputs=[width, height, fps, enable_upscale, model_choice, enable_interpolation,
                             denoise, sharpen, detail, line_art, temporal_denoise,
                             temporal_consistency, codec, profile_notice],
                )
                preview_button.click(
                    preview_video,
                    inputs=[video, preset, profile, width, height, fps, enable_upscale, model_choice,
                            enable_interpolation, denoise, sharpen, detail, line_art,
                            temporal_denoise, temporal_consistency, codec, crf,
                            batch_size, fp16, preserve_aspect],
                    outputs=[preview, preview_status, preview_logs],
                    concurrency_limit=1, concurrency_id="enhancement-job",
                )
                start_button.click(
                    run_job,
                    inputs=[video, preset, profile, width, height, fps, enable_upscale, model_choice,
                            enable_interpolation, denoise, sharpen, detail, line_art,
                            temporal_denoise, temporal_consistency, codec, crf,
                            batch_size, fp16, preserve_aspect],
                    outputs=[status, progress, eta, logs, output],
                    concurrency_limit=1, concurrency_id="enhancement-job",
                )
                stop_button.click(request_stop, outputs=status, concurrency_limit=4, concurrency_id="job-control")

            with gr.Tab("Antrean", id="queue"):
                gr.Markdown("### Manajemen antrean")
                gr.Markdown("Job diproses satu per satu. Antrean disimpan di SQLite lokal Colab dan dicadangkan ke Google Drive.")
                queue_table = gr.Dataframe(
                    headers=["ID job", "Video", "Status", "Progres (%)", "ETA", "Posisi"],
                    value=queue_rows(), datatype=["str", "str", "str", "number", "str", "number"],
                    interactive=False, wrap=True, label="Antrean dan riwayat job", elem_classes=["queue-table"],
                )
                with gr.Row():
                    queue_job_id = gr.Textbox(label="ID job", placeholder="Salin ID job dari tabel")
                    queue_refresh = gr.Button("Refresh antrean")
                with gr.Row():
                    queue_up = gr.Button("Naikkan")
                    queue_down = gr.Button("Turunkan")
                    queue_remove = gr.Button("Hapus antrean", variant="stop")
                    queue_retry = gr.Button("Ulangi job gagal/terputus")
                with gr.Row():
                    queue_pause = gr.Button("Jeda antrean")
                    queue_resume = gr.Button("Lanjutkan antrean", variant="primary")
                queue_action_status = gr.Textbox(label="Status manajemen antrean", interactive=False)
                queue_refresh.click(refresh_queue_view, outputs=queue_table)
                queue_up.click(lambda jid: manage_queue(jid, "Naikkan"), inputs=queue_job_id, outputs=[queue_action_status, queue_table])
                queue_down.click(lambda jid: manage_queue(jid, "Turunkan"), inputs=queue_job_id, outputs=[queue_action_status, queue_table])
                queue_remove.click(lambda jid: manage_queue(jid, "Hapus antrean"), inputs=queue_job_id, outputs=[queue_action_status, queue_table])
                queue_retry.click(lambda jid: manage_queue(jid, "Ulangi"), inputs=queue_job_id, outputs=[queue_action_status, queue_table])
                queue_pause.click(lambda: set_queue_paused(True), outputs=[queue_action_status, queue_table])
                queue_resume.click(lambda: set_queue_paused(False), outputs=[queue_action_status, queue_table])
                state_timer.tick(refresh_queue_view, inputs=None, outputs=queue_table, show_progress="hidden")

            with gr.Tab("Profil", id="profiles"):
                gr.Markdown("### Profil konfigurasi")
                gr.Markdown("Simpan kombinasi pengaturan sebagai profil di Google Drive agar dapat digunakan kembali.")
                with gr.Row():
                    profile_name = gr.Textbox(label="Nama profil", placeholder="misalnya anime-1080p")
                    save_profile_button = gr.Button("Simpan pengaturan saat ini", variant="primary")
                save_profile_status = gr.Textbox(label="Status profil", interactive=False)
                refresh_profile_button = gr.Button("Refresh daftar profil")
                refresh_profile_button.click(refresh_profile_choices, outputs=profile)
                save_profile_button.click(
                    save_profile,
                    inputs=[profile_name, preset, width, height, fps, enable_upscale, model_choice,
                            enable_interpolation, denoise, sharpen, detail, line_art,
                            temporal_denoise, temporal_consistency, codec, crf, batch_size,
                            fp16, preserve_aspect],
                    outputs=[save_profile_status, profile],
                )
                gr.Markdown(f"**Lokasi penyimpanan:** `{PROFILE_DIR}`")

    return demo

def recover_interrupted_job() -> None:
    """Do not present a stale persisted 'running' state after this server starts."""
    state = read_job_state()
    status = str(state.get("status", "")).lower()
    active_markers = (
        "memproses", "menyiapkan worker", "interpolasi rife",
        "finalisasi audio/video", "permintaan stop",
    )
    if any(marker in status for marker in active_markers):
        note = (
            "\\n[RECOVERY] Server Gradio dimulai ulang saat job sebelumnya berstatus aktif. "
            "Proses worker lama tidak lagi dapat dipastikan hidup. Output parsial mungkin ada, "
            "tetapi pipeline saat ini belum mendukung resume otomatis dari frame terakhir. "
            "Periksa file .partial dan log sebelum menjalankan ulang."
        )
        save_job_state(
            "Job terputus saat runtime/server berhenti. Periksa output parsial dan log; "
            "resume otomatis belum tersedia.",
            float(state.get("progress", 0) or 0),
            "Tidak tersedia",
            str(state.get("logs", ""))[-55000:] + note,
            state.get("output"),
        )


def main():
    job_store.initialize()
    job_store.migrate_legacy_state(read_job_state())
    recover_interrupted_job()
    start_queue_worker()
    username = "anime-" + secrets.token_hex(3)
    password = secrets.token_urlsafe(12)
    log(f"Login Gradio: username={username} password={password}")
    log("Akses hanya melalui link share Gradio; jangan bagikan kredensial ke orang lain.")
    demo = make_app()
    result = demo.queue(default_concurrency_limit=4, max_size=8).launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        auth=(username, password),
        allowed_paths=[str(DRIVE_ROOT)],
        show_error=True,
        prevent_thread_lock=True,
    )
    share_url = result[2] if isinstance(result, tuple) and len(result) > 2 else None
    if share_url:
        log(f"LINK GRADIO: {share_url}")
    else:
        log("PERINGATAN: Gradio tidak mengembalikan share URL; periksa log server di atas.")
    log("Aplikasi aktif. Biarkan sesi Colab dan terminal Termux tetap berjalan.")
    threading.Event().wait()


if __name__ == "__main__":
    main()
