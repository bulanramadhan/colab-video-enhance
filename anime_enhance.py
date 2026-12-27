#!/usr/bin/env python3
"""Colab worker for configurable anime video enhancement.

AI upscaling can use Real-ESRGAN, Real-CUGAN, or Anime4KCPP. Frame interpolation
supports FFmpeg minterpolate and the neural ECCV2022-RIFE pipeline.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise RuntimeError("OpenCV and NumPy are required. Install opencv-python-headless and numpy.") from exc

LOG = logging.getLogger("anime_enhance")
DEFAULT_CONFIG = Path(__file__).parent / "config" / "default.json"


def deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(args):
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        config = json.load(f)
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            config = deep_merge(config, json.load(f))
    if args.profile:
        profile = Path(args.profile)
        if not profile.is_file():
            profile = Path(__file__).parent / "profiles" / "custom" / (args.profile + ".json")
        with open(profile, encoding="utf-8") as f:
            config = deep_merge(config, json.load(f))
    if args.config_json:
        runtime_config = json.loads(args.config_json)
        profile_name = runtime_config.get("runtime", {}).get("profile")
        config = deep_merge(config, runtime_config)
        if profile_name:
            profile_path = Path(profile_name).expanduser()
            profile_file = profile_name if str(profile_name).endswith(".json") else profile_name + ".json"
            if not profile_path.is_file():
                profile_root = Path(runtime_config.get("runtime", {}).get("profile_dir", ""))
                if not profile_root.exists():
                    if str(profile_root).startswith("/content/drive/My Drive"):
                        alternative = Path(str(profile_root).replace("/content/drive/My Drive", "/content/drive/MyDrive", 1))
                        if alternative.exists() or Path("/content/drive/MyDrive").exists():
                            profile_root = alternative
                    elif str(profile_root).startswith("/content/drive/MyDrive"):
                        alternative = Path(str(profile_root).replace("/content/drive/MyDrive", "/content/drive/My Drive", 1))
                        if alternative.exists() or Path("/content/drive/My Drive").exists():
                            profile_root = alternative
                profile_path = profile_root / profile_file
            if not profile_path.is_file():
                profile_path = Path(__file__).parent / "profiles" / "custom" / profile_file
            if not profile_path.is_file():
                raise FileNotFoundError(f"Profil tidak ditemukan di Drive atau repository: {profile_file}")
            with open(profile_path, encoding="utf-8") as f:
                config = deep_merge(config, json.load(f))
            # The selected job's source/destination and Drive service paths always win.
            config.setdefault("input", {})["path"] = runtime_config.get("input", {}).get("path", "")
            config.setdefault("output", {})["directory"] = runtime_config.get("output", {}).get("directory", "")
            config["runtime"] = deep_merge(config.get("runtime", {}), runtime_config.get("runtime", {}))
    return config


def validate_config(cfg):
    for section in ("input", "output", "target", "upscale", "image", "temporal", "processing"):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Bagian konfigurasi '{section}' harus berupa object JSON.")
    target = cfg["target"]
    if int(target.get("width", 0)) < 2 or int(target.get("height", 0)) < 2:
        raise ValueError("Target width dan height harus lebih besar dari 1.")
    if int(target["width"]) % 2 or int(target["height"]) % 2:
        raise ValueError("Target width dan height harus genap untuk kompatibilitas yuv420p.")
    if float(cfg["temporal"].get("target_fps", target.get("fps", 24))) <= 0:
        raise ValueError("Target FPS harus lebih besar dari 0.")
    if not 0 <= int(cfg["output"].get("crf", 18)) <= 51:
        raise ValueError("CRF harus berada pada rentang 0-51.")
    if int(cfg["upscale"].get("scale", 4)) <= 0:
        raise ValueError("Upscale scale harus lebih besar dari 0.")
    for key in ("denoise_strength", "deblur_strength", "sharpen_strength", "detail_recovery", "line_art_strength"):
        value = float(cfg["image"].get(key, 0))
        if not 0 <= value <= 1:
            raise ValueError(f"image.{key} harus berada pada rentang 0-1.")
    if target.get("crop", False):
        raise ValueError("Crop tidak diizinkan; gunakan preserve_aspect_ratio untuk mempertahankan seluruh frame.")
    if cfg["output"].get("container", "mp4").lower() not in ("mp4", "mkv", "mov"):
        raise ValueError("Container output yang didukung: mp4, mkv, mov.")
    if cfg["output"].get("audio_mode", "copy") not in ("copy", "encode"):
        raise ValueError("output.audio_mode harus 'copy' atau 'encode'.")
    if cfg["processing"].get("device", "auto") not in ("auto", "cuda", "cpu"):
        raise ValueError("processing.device harus auto, cuda, atau cpu.")
    backend = str(cfg["upscale"].get("backend", "realesrgan")).lower()
    if backend not in ("realesrgan", "realcugan", "anime4kcpp"):
        raise ValueError("upscale.backend harus realesrgan, realcugan, atau anime4kcpp.")
    interpolation_backend = str(cfg["temporal"].get("interpolation_backend", "ffmpeg_minterpolate")).lower()
    if interpolation_backend not in ("ffmpeg_minterpolate", "rife"):
        raise ValueError("temporal.interpolation_backend harus ffmpeg_minterpolate atau rife.")
    if backend == "realcugan":
        if int(cfg["upscale"].get("scale", 2)) not in (1, 2, 3, 4):
            raise ValueError("Real-CUGAN scale harus 1, 2, 3, atau 4.")
        if int(cfg["upscale"].get("noise_level", -1)) not in (-1, 0, 1, 2, 3):
            raise ValueError("Real-CUGAN noise_level harus -1, 0, 1, 2, atau 3.")
        if int(cfg["upscale"].get("gpu_id", 0)) < -1:
            raise ValueError("Real-CUGAN gpu_id harus -1 (CPU) atau indeks Vulkan GPU non-negatif.")
        tile = int(cfg["upscale"].get("tile", 0))
        if tile != 0 and tile < 32:
            raise ValueError("Real-CUGAN tile harus 0 (auto) atau minimal 32.")
    for key in ("contrast", "saturation", "gamma"):
        value = float(cfg["image"].get(key, 1))
        if value <= 0 or value > 4:
            raise ValueError(f"image.{key} harus lebih besar dari 0 dan maksimal 4.")
    for key in ("temporal_denoise_strength", "temporal_consistency_strength"):
        value = float(cfg["temporal"].get(key, 0))
        if not 0 <= value <= 1:
            raise ValueError(f"temporal.{key} harus berada pada rentang 0-1.")


def run(cmd, label, cwd=None, env=None, stream=False):
    LOG.info("%s", label)
    if stream:
        lines = []
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                lines.append(line)
                if len(lines) > 35:
                    lines.pop(0)
                LOG.info("%s", line)
        code = proc.wait()
        output = "\n".join(lines)
    else:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        code, output = proc.returncode, proc.stdout
    if code:
        tail = "\n".join(output.splitlines()[-35:])
        raise RuntimeError(f"{label} gagal (exit {code}).\n{tail}")
    return output


def ensure_python_dependencies():
    """Install only missing inference packages; never replace Colab's Torch stack."""
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "PyTorch/torchvision dari runtime Colab tidak siap. Aktifkan runtime standar "
            "Colab; worker sengaja tidak mengganti versi Torch secara otomatis."
        ) from exc
    try:
        import realesrgan  # noqa: F401
        import basicsr  # noqa: F401
        return
    except Exception:
        pass
    LOG.info("Memasang paket inference Real-ESRGAN tanpa mengubah Torch/torchvision...")
    # PyPI BasicSR 1.4.2 is incompatible with Python 3.13: its setup.py
    # reads __version__ through exec()/locals(), whose behavior changed in
    # Python 3.13. Use the upstream BasicSR source containing the Python 3.13
    # packaging fix, while keeping dependency resolution disabled so Colab's
    # preinstalled Torch/torchvision stack is never replaced.
    try:
        import setuptools  # noqa: F401
        import wheel  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Tool build Python (setuptools/wheel) tidak tersedia di runtime Colab."
        ) from exc
    run([
        sys.executable, "-m", "pip", "install",
        "--disable-pip-version-check", "--no-build-isolation", "--no-deps",
        "git+https://github.com/Disty0/BasicSR.git@master",
    ], "Memasang BasicSR dengan perbaikan Python 3.13", stream=True)
    run([
        sys.executable, "-m", "pip", "install",
        "--disable-pip-version-check", "--no-build-isolation", "--no-deps",
        "realesrgan==0.3.0",
        "addict", "future", "lmdb", "PyYAML", "requests",
        "scikit-image", "scipy", "tqdm", "yapf"
    ], "Memasang dependency Real-ESRGAN", stream=True)
    # BasicSR 1.4.2 imports a torchvision module removed by newer torchvision.
    try:
        import torchvision.transforms.functional_tensor  # noqa: F401
    except ImportError:
        import types
        import torchvision.transforms as transforms
        legacy = types.ModuleType("torchvision.transforms.functional_tensor")
        from torchvision.transforms import functional as functional
        legacy.rgb_to_grayscale = functional.rgb_to_grayscale
        sys.modules["torchvision.transforms.functional_tensor"] = legacy
    try:
        import basicsr  # noqa: F401
        import realesrgan  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Instalasi Real-ESRGAN gagal kompatibilitas. Torch/torchvision tidak diubah; "
            "periksa log pip dan versi runtime Colab."
        ) from exc


def ensure_rife_backend(cfg):
    runtime = cfg.get("runtime", {})
    repo_dir = Path(runtime.get("rife_repo_dir", "/content/ECCV2022-RIFE"))
    model_dir = Path(runtime.get("rife_model_dir", str(Path(runtime.get("model_dir", "/content/AnimeEnhancerModels")) / "RIFE")))
    if not (repo_dir / "inference_video.py").is_file():
        if repo_dir.exists() and any(repo_dir.iterdir()):
            raise RuntimeError(f"Folder RIFE ada tetapi bukan checkout yang valid: {repo_dir}")
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", "https://github.com/hzwer/ECCV2022-RIFE.git", str(repo_dir)], "Mengambil source RIFE", stream=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        import skvideo.io  # noqa: F401
    except ImportError:
        LOG.info("Memasang dependensi video RIFE tanpa mengubah Torch/NumPy...")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "gdown", "scikit-video"], check=True)
        import skvideo.io  # noqa: F401
    if not list(model_dir.rglob("*.pkl")):
        LOG.info("Mengunduh model pretrained RIFE resmi ke cache Google Drive...")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "gdown"], check=True)
        archive = model_dir / "rife-models.zip"
        run(["gdown", "--fuzzy", "https://drive.google.com/uc?id=1APIzVeI-4ZZCEuIRE1m6WYfSCaOsi_7_", "-O", str(archive)], "Mengunduh model pretrained RIFE", stream=True)
        import zipfile
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(model_dir)
        archive.unlink(missing_ok=True)
    checkpoints = list(model_dir.rglob("*.pkl"))
    if not checkpoints:
        raise RuntimeError(f"Checkpoint RIFE tidak ditemukan di {model_dir}; ekstraksi model gagal.")
    model_dir = checkpoints[0].parent
    runtime["rife_repo_dir"] = str(repo_dir)
    runtime["rife_model_dir"] = str(model_dir)
    LOG.info("RIFE source: %s | model cache: %s", repo_dir, model_dir)


def require_tools():
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        LOG.info("Memasang FFmpeg...")
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)
    for name in ("ffmpeg", "ffprobe"):
        if shutil.which(name) is None:
            raise RuntimeError(f"{name} tidak tersedia setelah instalasi.")


def ffmpeg_video_args(codec, preset, quality, pixel_format):
    """Use NVIDIA NVENC when selected; never silently fall back to software encoding."""
    if codec in ("h264_nvenc", "hevc_nvenc"):
        nvenc_preset = {"slow": "p7", "medium": "p5", "fast": "p4", "veryfast": "p2"}.get(str(preset), "p5")
        return ["-c:v", codec, "-preset", nvenc_preset, "-rc", "vbr",
                "-cq", str(quality), "-b:v", "0", "-pix_fmt", pixel_format]
    return ["-c:v", codec, "-preset", str(preset), "-crf", str(quality), "-pix_fmt", pixel_format]


def require_nvenc(codec):
    if codec not in ("h264_nvenc", "hevc_nvenc"):
        raise RuntimeError(
            f"GPU encoding diwajibkan, tetapi codec '{codec}' bukan NVENC. "
            "Gunakan h264_nvenc atau hevc_nvenc; software encoder libx264/libx265 tidak diizinkan."
        )
    result = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode or codec not in result.stdout:
        raise RuntimeError(
            f"FFmpeg tidak menyediakan encoder {codec}. Pastikan runtime Colab memiliki "
            "FFmpeg dengan dukungan NVIDIA NVENC. Worker tidak akan fallback ke CPU."
        )
    LOG.info("Encoder video GPU tersedia: %s (NVENC)", codec)


def gpu_report():
    LOG.info("Python: %s", sys.version.split()[0])
    try:
        import torch
        LOG.info("PyTorch: %s | CUDA build: %s", torch.__version__, torch.version.cuda or "none")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            LOG.info("CUDA AKTIF: %s | VRAM %.1f GiB | device=cuda:0", p.name, p.total_memory / 1024**3)
            LOG.info("CUDA runtime: %s", torch.version.cuda)
            return True
        LOG.warning("CUDA TIDAK TERSEDIA pada runtime ini.")
        return False
    except Exception as exc:
        LOG.warning("Informasi PyTorch/GPU tidak tersedia: %s", exc)
        return False


def require_cuda_for_job(cfg):
    """Fail fast rather than silently running CUDA-dependent AI inference on CPU."""
    backend = str(cfg.get("upscale", {}).get("backend", "realesrgan")).lower()
    upscale_enabled = bool(cfg.get("upscale", {}).get("enabled", True))
    temporal = cfg.get("temporal", {})
    rife_enabled = bool(temporal.get("interpolation_enabled")) and str(
        temporal.get("interpolation_backend", "")
    ).lower() == "rife"
    device = str(cfg.get("processing", {}).get("device", "auto")).lower()
    needs_cuda = device == "cuda" and (
        (upscale_enabled and backend == "realesrgan") or rife_enabled
    )
    if needs_cuda:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA diwajibkan oleh konfigurasi, tetapi torch.cuda.is_available()=False. "
                "Pastikan Colab memakai runtime GPU (T4), bukan CPU: Runtime > Change runtime type > T4 GPU, "
                "lalu mulai ulang sesi. Proses dihentikan agar tidak diam-diam berjalan lambat di CPU."
            )


def probe(path):
    raw = run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], "Menganalisis video")
    data = json.loads(raw)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video:
        raise RuntimeError(f"Video stream tidak ditemukan: {path}")
    def rate(value):
        if not value or value == "0/0":
            return 0.0
        a, _, b = value.partition("/")
        return float(a) / float(b or 1)
    return {
        "width": int(video.get("width", 0)),
        "height": int(video.get("height", 0)),
        "fps": rate(video.get("avg_frame_rate") or video.get("r_frame_rate")),
        "duration": float(data.get("format", {}).get("duration", 0) or 0),
        "has_audio": any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
    }


class RealESRGANBackend:
    def __init__(self, settings, device):
        try:
            import torch
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
        except Exception as exc:
            raise RuntimeError(
                "Backend Real-ESRGAN belum siap. Dependensi yang dibutuhkan: "
                "realesrgan, basicsr, opencv-python-headless. "
                "Pastikan runtime Colab menggunakan pasangan Torch/torchvision yang kompatibel; "
                "worker tidak mengganti stack CUDA bawaan. "
                f"Detail: {exc}"
            ) from exc
        self.torch = torch
        model_name = settings.get("model", "RealESRGAN_x4plus_anime_6B")
        if model_name != "RealESRGAN_x4plus_anime_6B":
            raise ValueError(f"Model belum didukung adapter ini: {model_name}")
        self.scale = int(settings.get("scale", 4))
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
        cache_root = os.environ.get("ANIME_ENHANCER_MODEL_DIR", "/content/AnimeEnhancerModels")
        weight_dir = Path(cache_root).expanduser()
        weight_dir.mkdir(parents=True, exist_ok=True)
        weight = weight_dir / (model_name + ".pth")
        if not weight.exists() or weight.stat().st_size < 1_000_000:
            url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
            temporary = weight.with_suffix(".pth.part")
            temporary.unlink(missing_ok=True)
            run(["wget", "-q", "--show-progress", "-O", str(temporary), url], "Mengunduh bobot Real-ESRGAN anime", stream=True)
            if not temporary.exists() or temporary.stat().st_size < 1_000_000:
                temporary.unlink(missing_ok=True)
                raise RuntimeError("File bobot Real-ESRGAN tidak lengkap; unduhan dibatalkan.")
            temporary.replace(weight)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("processing.device=cuda dipilih tetapi CUDA tidak tersedia.")
        use_cuda = torch.cuda.is_available() and device != "cpu"
        if not use_cuda:
            LOG.warning("Real-ESRGAN berjalan pada CPU; proses akan jauh lebih lambat.")
        self.engine = RealESRGANer(
            scale=4, model_path=str(weight), model=model,
            tile=int(settings.get("tile", 256)),
            tile_pad=int(settings.get("tile_pad", 10)),
            pre_pad=int(settings.get("pre_pad", 0)),
            half=bool(settings.get("half_precision", True)) and use_cuda,
            device=torch.device("cuda" if use_cuda else "cpu"),
        )

    def enhance(self, frame):
        result, _ = self.engine.enhance(frame, outscale=self.scale)
        return result


class AnimeVideoV3Backend:
    """Batched FP16 CUDA inference using the compact Real-ESRGAN anime video model."""
    MODEL_URL = (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.2.5.0/realesr-animevideov3.pth"
    )

    def __init__(self, settings, device):
        try:
            import torch
            from realesrgan.archs.srvgg_arch import SRVGGNetCompact
        except Exception as exc:
            raise RuntimeError(
                "Model realesr-animevideov3 membutuhkan realesrgan, BasicSR, dan PyTorch."
            ) from exc
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA diwajibkan untuk realesr-animevideov3, tetapi tidak tersedia.")
        if not torch.cuda.is_available() or device == "cpu":
            raise RuntimeError("realesr-animevideov3 pada jalur ini hanya diizinkan berjalan di CUDA.")
        self.torch = torch
        self.device = torch.device("cuda:0")
        self.scale = int(settings.get("scale", 2))
        if self.scale not in (1, 2, 3, 4):
            raise ValueError("realesr-animevideov3 mendukung scale 1, 2, 3, atau 4.")
        self.batch_size = max(1, min(8, int(settings.get("batch_size", 2))))
        self.half = bool(settings.get("half_precision", True))
        model_dir = Path(os.environ.get("ANIME_ENHANCER_MODEL_DIR", "/content/AnimeEnhancerModels"))
        model_dir.mkdir(parents=True, exist_ok=True)
        self.weight = model_dir / "realesr-animevideov3.pth"
        if not self.weight.is_file() or self.weight.stat().st_size < 1_000_000:
            temporary = self.weight.with_suffix(".pth.part")
            temporary.unlink(missing_ok=True)
            run(["wget", "-q", "--show-progress", "-O", str(temporary), self.MODEL_URL],
                "Mengunduh model realesr-animevideov3", stream=True)
            if not temporary.is_file() or temporary.stat().st_size < 1_000_000:
                temporary.unlink(missing_ok=True)
                raise RuntimeError("Bobot realesr-animevideov3 tidak lengkap.")
            temporary.replace(self.weight)

        self.model = SRVGGNetCompact(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_conv=16, upscale=4, act_type="prelu",
        )
        try:
            checkpoint = torch.load(str(self.weight), map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(str(self.weight), map_location="cpu")
        state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)
        if self.half:
            self.model = self.model.half()
        # Channels-last is beneficial for Tensor Core convolution on T4.
        self.model = self.model.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
        LOG.info(
            "Model realesr-animevideov3 siap | device=cuda:0 | precision=%s | batch=%d | scale=x%d",
            "FP16" if self.half else "FP32", self.batch_size, self.scale,
        )

    def _infer_tensor(self, frames):
        torch = self.torch
        batch = np.stack(frames, axis=0)
        rgb = np.ascontiguousarray(batch[:, :, :, ::-1])
        tensor = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(
            device=self.device,
            dtype=torch.float16 if self.half else torch.float32,
            memory_format=torch.channels_last,
        ).div_(255.0)
        with torch.inference_mode():
            output = self.model(tensor).clamp_(0.0, 1.0)
            if self.scale != 4:
                target_h = max(1, round(output.shape[-2] * self.scale / 4))
                target_w = max(1, round(output.shape[-1] * self.scale / 4))
                output = torch.nn.functional.interpolate(
                    output, size=(target_h, target_w), mode="bilinear",
                    align_corners=False,
                )
            output = output.mul(255.0).round().byte()
            result = output.permute(0, 2, 3, 1).cpu().numpy()
        return [np.ascontiguousarray(frame[:, :, ::-1]) for frame in result]

    def enhance_batch(self, frames):
        try:
            return self._infer_tensor(frames)
        except RuntimeError as exc:
            if len(frames) > 1 and "out of memory" in str(exc).lower():
                self.torch.cuda.empty_cache()
                midpoint = max(1, len(frames) // 2)
                self.batch_size = min(self.batch_size, midpoint)
                LOG.warning(
                    "CUDA OOM pada batch %d; batch berikutnya diturunkan menjadi %d.",
                    len(frames), self.batch_size,
                )
                return self.enhance_batch(frames[:midpoint]) + self.enhance_batch(frames[midpoint:])
            raise

    def enhance_files(self, files, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        for offset in range(0, len(files), self.batch_size):
            chunk = files[offset:offset + self.batch_size]
            frames = []
            for path in chunk:
                frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if frame is None:
                    raise RuntimeError(f"Gagal membaca frame untuk AI: {path.name}")
                frames.append(frame)
            started = time.perf_counter()
            enhanced = self.enhance_batch(frames)
            for path, frame in zip(chunk, enhanced):
                destination = output_dir / path.name
                if not cv2.imwrite(str(destination), frame):
                    raise RuntimeError(f"Gagal menulis hasil AI: {destination.name}")
            LOG.info(
                "AI batch %d-%d/%d | batch=%d | %.2fs",
                offset + 1, offset + len(chunk), len(files), len(chunk),
                time.perf_counter() - started,
            )
        LOG.info("Inferensi batch realesr-animevideov3 selesai: %d frame.", len(files))

    def enhance(self, frame):
        return self.enhance_batch([frame])[0]


class Anime4KCPPBackend:
    """Anime4KCPP v3 image processor, built once and cached on Google Drive."""
    def __init__(self, settings, runtime):
        cache = Path(runtime.get("model_dir", "/content/AnimeEnhancerModels")) / "anime4kcpp"
        cached_bin = cache / "bin"
        executable = next(iter(cached_bin.rglob("ac_cli")), None) if cached_bin.exists() else None
        if executable is None:
            subprocess.run(["apt-get", "update", "-qq"], check=True)
            subprocess.run(["apt-get", "install", "-y", "-qq", "git", "cmake", "build-essential"], check=True)
            source = Path("/content/Anime4KCPP")
            build = Path("/content/Anime4KCPP-build")
            if not (source / "CMakeLists.txt").is_file():
                run(["git", "clone", "--depth", "1", "--branch", "v3.2.0",
                     "https://github.com/TianZerL/Anime4KCPP.git", str(source)], "Mengambil source Anime4KCPP", stream=True)
            run(["cmake", "-S", str(source), "-B", str(build),
                 "-DAC_CORE_WITH_OPENCL=OFF", "-DAC_CORE_WITH_CUDA=OFF",
                 "-DAC_BUILD_CLI=ON", "-DAC_BUILD_GUI=OFF", "-DAC_BUILD_VIDEO=OFF",
                 "-DCMAKE_BUILD_TYPE=Release"], "Mengonfigurasi Anime4KCPP", stream=True)
            run(["cmake", "--build", str(build), "--config", "Release", "-j2"], "Membangun Anime4KCPP", stream=True)
            build_bin = build / "bin"
            if not build_bin.is_dir():
                raise RuntimeError("Folder hasil build Anime4KCPP tidak ditemukan.")
            shutil.copytree(build_bin, cached_bin, dirs_exist_ok=True)
            executable = next(iter(cached_bin.rglob("ac_cli")), None)
        if executable is None:
            raise RuntimeError("Executable ac_cli Anime4KCPP tidak ditemukan.")
        local_bin = Path("/content/AnimeEnhancerBin/anime4kcpp")
        shutil.rmtree(local_bin, ignore_errors=True)
        shutil.copytree(cached_bin, local_bin, dirs_exist_ok=True)
        executable = next(iter(local_bin.rglob("ac_cli")), None)
        if executable is None:
            raise RuntimeError("Gagal menyalin executable Anime4KCPP ke penyimpanan runtime lokal.")
        self.binary = executable
        self.binary.chmod(self.binary.stat().st_mode | 0o111)
        os.environ["LD_LIBRARY_PATH"] = str(self.binary.parent) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        self.model = str(settings.get("model", "acnet-legacy-gan"))
        self.processor = str(settings.get("processor", "cpu"))
        self.device = int(settings.get("device_id", 0))
        self.factor = float(settings.get("scale", 2))
        self.threads = int(settings.get("threads", 2))
        self.temp = Path(tempfile.mkdtemp(prefix="anime4kcpp_", dir="/content"))

    def enhance_files(self, files, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        chunk_size = 32
        for offset in range(0, len(files), chunk_size):
            chunk = files[offset:offset + chunk_size]
            outputs = [output_dir / path.name for path in chunk]
            cmd = [str(self.binary), "-i", *[str(path) for path in chunk],
                   "-o", *[str(path) for path in outputs],
                   "-m", self.model, "-p", self.processor, "-d", str(self.device),
                   "-f", str(self.factor), "-t", str(self.threads)]
            run(cmd, f"Anime4KCPP batch {offset + 1}-{offset + len(chunk)}", cwd=str(self.binary.parent), stream=True)
            missing = [str(path) for path in outputs if not path.is_file()]
            if missing:
                raise RuntimeError("Anime4KCPP tidak menghasilkan seluruh frame: " + ", ".join(missing[:5]))

    def enhance(self, frame):
        source = self.temp / "input.png"
        target = self.temp / "output.png"
        if not cv2.imwrite(str(source), frame):
            raise RuntimeError("Gagal menulis frame sementara untuk Anime4KCPP.")
        cmd = [str(self.binary), "-i", str(source), "-o", str(target),
               "-m", self.model, "-p", self.processor, "-d", str(self.device),
               "-f", str(self.factor), "-t", str(self.threads)]
        run(cmd, "Anime4KCPP inference", cwd=str(self.binary.parent))
        result = cv2.imread(str(target), cv2.IMREAD_COLOR)
        target.unlink(missing_ok=True)
        if result is None:
            raise RuntimeError("Anime4KCPP tidak menghasilkan frame output.")
        return result


class RealCUGANBackend:
    """Real-CUGAN ncnn-vulkan CLI with both CPU (-g -1) and Vulkan GPU modes."""
    def __init__(self, settings, runtime):
        cache = Path(runtime.get("model_dir", "/content/AnimeEnhancerModels")) / "realcugan"
        cache.mkdir(parents=True, exist_ok=True)
        candidates = list(cache.rglob("realcugan-ncnn-vulkan"))
        if not candidates:
            subprocess.run(["apt-get", "update", "-qq"], check=True)
            subprocess.run(["apt-get", "install", "-y", "-qq", "unzip", "libvulkan1", "libgomp1"], check=True)
            archive = cache / "realcugan-linux.zip"
            url = "https://github.com/nihui/realcugan-ncnn-vulkan/releases/download/20220728/realcugan-ncnn-vulkan-20220728-ubuntu.zip"
            run(["wget", "-q", "--show-progress", "-O", str(archive), url], "Mengunduh Real-CUGAN", stream=True)
            import zipfile
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(cache)
            archive.unlink(missing_ok=True)
            candidates = list(cache.rglob("realcugan-ncnn-vulkan"))
        if not candidates:
            raise RuntimeError("Executable realcugan-ncnn-vulkan tidak ditemukan setelah ekstraksi.")
        cached_binary = candidates[0]
        cached_model_dir = cached_binary.parent / "models-se"
        if not cached_model_dir.is_dir():
            raise RuntimeError(f"Model Real-CUGAN models-se tidak ditemukan: {cached_model_dir}")
        local_dir = Path("/content/AnimeEnhancerBin/realcugan")
        shutil.rmtree(local_dir, ignore_errors=True)
        shutil.copytree(cached_binary.parent, local_dir, dirs_exist_ok=True)
        self.binary = local_dir / cached_binary.name
        self.binary.chmod(self.binary.stat().st_mode | 0o111)
        self.model_dir = local_dir / "models-se"
        self.scale = int(settings.get("scale", 2))
        self.noise = int(settings.get("noise_level", 0))
        self.tile = int(settings.get("tile", 0))
        self.gpu = int(settings.get("gpu_id", 0))
        self.temp = Path(tempfile.mkdtemp(prefix="realcugan_", dir="/content"))

    def enhance_files(self, files, output_dir):
        if not files:
            return
        input_dir = files[0].parent
        output_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(self.binary), "-i", str(input_dir), "-o", str(output_dir),
               "-m", str(self.model_dir), "-s", str(self.scale), "-n", str(self.noise),
               "-t", str(self.tile), "-g", str(self.gpu)]
        run(cmd, "Real-CUGAN batch inference", cwd=str(self.binary.parent), stream=True)
        missing = [str(output_dir / path.name) for path in files if not (output_dir / path.name).is_file()]
        if missing:
            raise RuntimeError("Real-CUGAN tidak menghasilkan seluruh frame: " + ", ".join(missing[:5]))

    def enhance(self, frame):
        source = self.temp / "input.png"
        target = self.temp / "output.png"
        if not cv2.imwrite(str(source), frame):
            raise RuntimeError("Gagal menulis frame sementara untuk Real-CUGAN.")
        cmd = [str(self.binary), "-i", str(source), "-o", str(target), "-m", str(self.model_dir),
               "-s", str(self.scale), "-n", str(self.noise), "-t", str(self.tile), "-g", str(self.gpu)]
        run(cmd, "Real-CUGAN inference", cwd=str(self.binary.parent))
        result = cv2.imread(str(target), cv2.IMREAD_COLOR)
        target.unlink(missing_ok=True)
        if result is None:
            raise RuntimeError("Real-CUGAN tidak menghasilkan frame output.")
        return result


def postprocess(frame, settings):
    image = settings
    denoise = float(image.get("denoise_strength", 0))
    if denoise > 0:
        strength = max(1, min(30, round(denoise * 30)))
        frame = cv2.fastNlMeansDenoisingColored(frame, None, strength, strength, 7, 21)
    # Configurable deblur/sharpen/detail recovery using restrained unsharp masking.
    deblur = max(0.0, float(image.get("deblur_strength", 0)))
    sharpen = max(0.0, float(image.get("sharpen_strength", 0)))
    detail = max(0.0, float(image.get("detail_recovery", 0)))
    amount = min(2.5, deblur * 0.8 + sharpen * 1.2 + detail * 0.5)
    if amount > 0:
        blur = cv2.GaussianBlur(frame, (0, 0), 1.0 if deblur else 1.2)
        frame = cv2.addWeighted(frame, 1.0 + amount, blur, -amount, 0)
    # Line-art enhancement is edge-masked to avoid globally increasing contrast.
    line_strength = max(0.0, min(1.0, float(image.get("line_art_strength", 0))))
    if line_strength > 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 55, 135)
        mask = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        mask = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32) / 255.0
        high = cv2.GaussianBlur(frame, (0, 0), 0.8)
        edge_detail = cv2.addWeighted(frame, 1.0 + line_strength, high, -line_strength, 0)
        frame = np.clip(frame.astype(np.float32) * (1.0 - mask[:, :, None]) +
                        edge_detail.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)
    contrast = float(image.get("contrast", 1.0))
    brightness = float(image.get("brightness", 0.0)) * 255
    if contrast != 1.0 or brightness:
        frame = cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)
    saturation = float(image.get("saturation", 1.0))
    gamma = float(image.get("gamma", 1.0))
    if saturation != 1.0 or gamma != 1.0:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * saturation, 0, 255).astype(np.uint8)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        if gamma > 0 and gamma != 1.0:
            lut = np.clip(((np.arange(256) / 255.0) ** (1.0 / gamma)) * 255, 0, 255).astype(np.uint8)
            frame = cv2.LUT(frame, lut)
    return frame


def rife_interpolation_plan(input_fps, target_fps):
    """RIFE creates power-of-two intermediate frames; final mux resamples to exact target FPS."""
    ratio = target_fps / input_fps
    if ratio <= 1:
        return 0, int(round(input_fps))
    exponent = max(1, int(np.ceil(np.log2(ratio))))
    native_fps = max(1, int(round(input_fps * (2 ** exponent))))
    return exponent, native_fps


def fit_frame(frame, target):
    """Resize into the target canvas without cropping or distorting the source."""
    tw, th = int(target["width"]), int(target["height"])
    if target.get("preserve_aspect_ratio", True):
        scale = min(tw / frame.shape[1], th / frame.shape[0])
        nw = max(1, round(frame.shape[1] * scale))
        nh = max(1, round(frame.shape[0] * scale))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        x, y = (tw - nw) // 2, (th - nh) // 2
        canvas[y:y + nh, x:x + nw] = resized
        return canvas
    if target.get("crop", False):
        raise ValueError("crop=true tidak didukung; desain default mempertahankan seluruh gambar.")
    return cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LANCZOS4)


def make_backend(cfg):
    settings = cfg["upscale"]
    if not settings.get("enabled", True):
        return None
    backend = settings.get("backend", "realesrgan").lower()
    if backend == "realesrgan":
        model_name = str(settings.get("model", "RealESRGAN_x4plus_anime_6B"))
        if model_name == "realesr-animevideov3":
            return AnimeVideoV3Backend(settings, cfg["processing"].get("device", "auto"))
        return RealESRGANBackend(settings, cfg["processing"].get("device", "auto"))
    if backend == "realcugan":
        return RealCUGANBackend(settings, cfg.get("runtime", {}))
    if backend == "anime4kcpp":
        return Anime4KCPPBackend(settings, cfg.get("runtime", {}))
    raise ValueError(f"Backend AI tidak dikenal atau belum tersedia: {backend}")


def temporal_stabilize(current, previous, settings):
    denoise = float(settings.get("temporal_denoise_strength", 0))
    consistency = float(settings.get("temporal_consistency_strength", 0))
    strength = min(0.65, denoise * 0.5 + consistency)
    if previous is None or strength <= 0 or previous.shape != current.shape:
        return current
    prev_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    height, width = curr_gray.shape
    flow_scale = min(1.0, 720.0 / max(height, width))
    if flow_scale < 1.0:
        small_size = (max(1, round(width * flow_scale)), max(1, round(height * flow_scale)))
        prev_small = cv2.resize(prev_gray, small_size, interpolation=cv2.INTER_AREA)
        curr_small = cv2.resize(curr_gray, small_size, interpolation=cv2.INTER_AREA)
    else:
        prev_small, curr_small = prev_gray, curr_gray
    flow = cv2.calcOpticalFlowFarneback(prev_small, curr_small, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    if flow_scale < 1.0:
        flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
        flow[:, :, 0] /= flow_scale
        flow[:, :, 1] /= flow_scale
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    warped = cv2.remap(previous, grid_x - flow[:, :, 0], grid_y - flow[:, :, 1],
                       interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    difference = np.mean(np.abs(current.astype(np.float32) - warped.astype(np.float32)), axis=2)
    confidence = np.exp(-difference / 24.0).astype(np.float32)
    alpha = np.clip(strength * confidence, 0.0, 0.65)[:, :, None]
    result = current.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
    return np.rint(np.clip(result, 0, 255)).astype(np.uint8)


def read_raw_bgr_frame(stream, width, height):
    """Read one complete BGR24 frame from an FFmpeg stdout pipe."""
    frame_bytes = width * height * 3
    buffer = bytearray()
    while len(buffer) < frame_bytes:
        chunk = stream.read(frame_bytes - len(buffer))
        if not chunk:
            break
        buffer.extend(chunk)
    if not buffer:
        return None
    if len(buffer) != frame_bytes:
        raise RuntimeError(
            f"FFmpeg rawvideo pipe terpotong: {len(buffer)} dari {frame_bytes} byte."
        )
    return np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 3).copy()


def process_video_pipe(source, cfg, info, backend, output, partial_output, backend_init_seconds=0.0):
    """Decode/encode raw frames through FFmpeg pipes, including optional RIFE."""
    target = cfg["target"]
    temporal = cfg["temporal"]
    source_fps = info["fps"] or 24.0
    requested_fps = float(temporal.get("target_fps", target.get("fps", source_fps)))
    interpolation = bool(temporal.get("interpolation_enabled"))
    interpolation_backend = str(temporal.get("interpolation_backend", "rife")).lower()
    use_rife = (
        interpolation and interpolation_backend == "rife"
        and requested_fps > source_fps + 0.01
    )
    use_minterpolate = (
        interpolation and interpolation_backend == "ffmpeg_minterpolate"
        and requested_fps > source_fps + 0.01
    )

    decode_fps = source_fps
    input_filter = []
    # Downsample before AI inference when no temporal interpolation is needed.
    if not use_rife and not use_minterpolate and 0 < requested_fps < source_fps - 0.01:
        decode_fps = requested_fps
        input_filter = ["-vf", f"fps={decode_fps:g}"]
        LOG.info(
            "FPS sampling aktif sebelum inference: %.3f -> %.3f FPS.",
            source_fps, decode_fps,
        )

    width, height = info["width"], info["height"]
    target_width, target_height = int(target["width"]), int(target["height"])
    frame_batch_size = backend.batch_size if isinstance(backend, AnimeVideoV3Backend) else 8
    frame_bytes = width * height * 3
    estimated_frames = max(1, int(round(info["duration"] * decode_fps)))
    input_command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(source),
        *input_filter, "-map", "0:v:0", "-vsync", "0",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]

    encode_args = ffmpeg_video_args(
        cfg["output"].get("video_codec", "h264_nvenc"),
        str(cfg["output"].get("preset", "veryfast")),
        str(cfg["output"].get("crf", 20)),
        str(cfg["output"].get("pixel_format", "yuv420p")),
    )
    audio_args = (
        ["-c:a", "copy"]
        if cfg["output"].get("audio_mode", "copy") == "copy"
        else [
            "-c:a", cfg["output"].get("audio_codec", "aac"),
            "-b:a", cfg["output"].get("audio_bitrate", "192k"),
        ]
    )
    subtitle_args = []
    if cfg["output"].get("keep_subtitles", False):
        subtitle_args = [
            "-map", "1:s?",
            "-c:s", "mov_text" if output.suffix.lower() in (".mp4", ".mov") else "copy",
        ]
    faststart_args = ["-movflags", "+faststart"] if output.suffix.lower() == ".mp4" else []

    rife_work = Path(tempfile.mkdtemp(prefix="anime-rife-pipe_", dir="/content")) if use_rife else None
    intermediate = rife_work / "pre_rife.mp4" if rife_work else None
    interpolated = rife_work / "rife_interpolated.mp4" if rife_work else None

    output_command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", f"{target_width}x{target_height}",
        "-framerate", f"{decode_fps:.8f}", "-i", "pipe:0",
    ]
    if use_rife:
        # RIFE consumes an NVENC intermediate; original audio/subtitles are
        # muxed only after interpolation, avoiding an unnecessary PNG sequence.
        output_command += [
            "-an", "-c:v", "h264_nvenc", "-preset", "p2", "-rc", "vbr",
            "-cq", "10", "-b:v", "0", "-pix_fmt", "yuv420p",
            str(intermediate),
        ]
    else:
        output_command += [
            "-i", str(source), "-map", "0:v:0", "-map", "1:a?",
            "-map_metadata", "1", "-map_chapters", "1",
        ]
        if use_minterpolate:
            output_command += [
                "-vf",
                f"minterpolate=fps={requested_fps:g}:mi_mode=mci:"
                "mc_mode=aobmc:me_mode=bidir:vsbmc=1",
            ]
        output_command += subtitle_args + encode_args + audio_args + faststart_args
        output_command.append(str(partial_output))

    pipeline_mode = "RIFE via pipe" if use_rife else (
        "FFmpeg minterpolate via pipe" if use_minterpolate else "direct NVENC pipe"
    )
    LOG.info(
        "Pipeline FFmpeg pipe aktif (%s) | decode=%dx%d | output=%dx%d | "
        "batch=%d | AI=%s",
        pipeline_mode, width, height, target_width, target_height,
        frame_batch_size, "realesr-animevideov3" if backend else "non-AI",
    )
    started = time.perf_counter()
    processing_started = started
    stage_times = {
        "backend_init": backend_init_seconds,
        "ai_inference": 0.0, "resize": 0.0, "filters": 0.0,
        "temporal": 0.0, "frame_pipe_io": 0.0,
        "ffmpeg_decode": 0.0, "ffmpeg_encode_mux": 0.0, "rife": 0.0,
    }
    processed = 0
    last_report = 0
    previous_frame = None
    input_error_file = tempfile.TemporaryFile()
    output_error_file = tempfile.TemporaryFile()
    decoder = None
    encoder = None
    try:
        decoder_started = time.perf_counter()
        decoder = subprocess.Popen(
            input_command, stdout=subprocess.PIPE, stderr=input_error_file,
            bufsize=frame_bytes,
        )
        encoder_started = time.perf_counter()
        encoder = subprocess.Popen(
            output_command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=output_error_file, bufsize=frame_bytes,
        )
        assert decoder.stdout is not None and encoder.stdin is not None
        eof = False
        while not eof:
            frames = []
            for _ in range(frame_batch_size):
                frame = read_raw_bgr_frame(decoder.stdout, width, height)
                if frame is None:
                    eof = True
                    break
                frames.append(frame)
            if not frames:
                break

            if backend is not None:
                ai_started = time.perf_counter()
                if isinstance(backend, AnimeVideoV3Backend):
                    frames = backend.enhance_batch(frames)
                else:
                    frames = [backend.enhance(frame) for frame in frames]
                stage_times["ai_inference"] += time.perf_counter() - ai_started

            for frame in frames:
                resize_started = time.perf_counter()
                frame = fit_frame(frame, target)
                stage_times["resize"] += time.perf_counter() - resize_started

                filter_started = time.perf_counter()
                frame = postprocess(frame, cfg["image"])
                stage_times["filters"] += time.perf_counter() - filter_started

                temporal_started = time.perf_counter()
                frame = temporal_stabilize(frame, previous_frame, temporal)
                stage_times["temporal"] += time.perf_counter() - temporal_started
                previous_frame = frame

                pipe_started = time.perf_counter()
                encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
                stage_times["frame_pipe_io"] += time.perf_counter() - pipe_started
                processed += 1

            if processed - last_report >= max(5, frame_batch_size) or eof:
                elapsed = time.perf_counter() - processing_started
                rate = processed / elapsed if elapsed > 0 else 0.0
                remaining = max(0, estimated_frames - processed) / rate if rate > 0 else 0.0
                progress_ceiling = 85.0 if use_rife else (95.0 if use_minterpolate else 100.0)
                LOG.info(
                    "Progres %d/%d (%.1f%%) | rata-rata %.2f fps | estimasi sisa %s",
                    processed, estimated_frames,
                    min(progress_ceiling, processed * progress_ceiling / estimated_frames),
                    rate, time.strftime("%H:%M:%S", time.gmtime(remaining)),
                )
                last_report = processed

        encoder.stdin.close()
        encoder_code = encoder.wait()
        stage_times["ffmpeg_encode_mux"] += time.perf_counter() - encoder_started
        decoder_code = decoder.wait()
        stage_times["ffmpeg_decode"] += time.perf_counter() - decoder_started
        input_error_file.seek(0)
        output_error_file.seek(0)
        input_error = input_error_file.read().decode("utf-8", "replace").strip()
        output_error = output_error_file.read().decode("utf-8", "replace").strip()
        if decoder_code:
            raise RuntimeError("FFmpeg decode gagal: " + input_error[-2000:])
        if encoder_code:
            raise RuntimeError("FFmpeg pipe encode gagal: " + output_error[-2000:])
        if processed == 0:
            raise RuntimeError("FFmpeg pipe tidak menghasilkan frame.")

        if use_rife:
            runtime = cfg.get("runtime", {})
            rife_repo = Path(runtime.get("rife_repo_dir", "/content/ECCV2022-RIFE"))
            rife_model = Path(runtime.get(
                "rife_model_dir",
                str(Path(runtime.get("model_dir", "/content/AnimeEnhancerModels")) / "RIFE"),
            ))
            runner = rife_work / "rife_runner.py"
            runner.write_text(
                "import runpy, sys, os, numpy as np, torch\n"
                "if os.environ.get('ANIME_RIFE_FORCE_CPU') == '1': torch.cuda.is_available = lambda: False\n"
                "for n, v in {'float': float, 'int': int, 'bool': bool, 'complex': complex, 'object': object, 'str': str}.items():\n"
                "    if not hasattr(np, n): setattr(np, n, v)\n"
                "_torch_load = torch.load\n"
                "def _trusted_checkpoint_load(*a, **kw):\n"
                "    kw.setdefault('weights_only', False)\n"
                "    return _torch_load(*a, **kw)\n"
                "torch.load = _trusted_checkpoint_load\n"
                "sys.argv = [sys.argv[1]] + sys.argv[2:]\n"
                "runpy.run_path(sys.argv[0], run_name='__main__')\n",
                encoding="utf-8",
            )
            rife_exp, rife_native_fps = rife_interpolation_plan(source_fps, requested_fps)
            rife_command = [
                sys.executable, str(runner), str(rife_repo / "inference_video.py"),
                "--video", str(intermediate), "--output", str(interpolated),
                "--fps", str(rife_native_fps), "--exp", str(rife_exp),
                "--model", str(rife_model),
            ]
            try:
                import torch
                if bool(temporal.get("half_precision", True)) and torch.cuda.is_available():
                    rife_command.append("--fp16")
            except Exception:
                pass
            rife_env = os.environ.copy()
            if cfg.get("processing", {}).get("device", "auto") == "cpu":
                rife_env["ANIME_RIFE_FORCE_CPU"] = "1"
            LOG.info("Tahap RIFE dimulai; progres keseluruhan 85%%.")
            rife_started = time.perf_counter()
            run(rife_command, "Interpolasi neural RIFE", cwd=str(rife_repo), env=rife_env, stream=True)
            stage_times["rife"] += time.perf_counter() - rife_started
            LOG.info("Tahap RIFE selesai; progres keseluruhan 97%%.")

            mux_command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(interpolated), "-i", str(source),
                "-map", "0:v:0", "-map", "1:a?",
                "-map_metadata", "1", "-map_chapters", "1",
                "-vf", f"fps={requested_fps:g}",
            ]
            mux_command += encode_args + audio_args + subtitle_args + faststart_args
            mux_command.append(str(partial_output))
            mux_started = time.perf_counter()
            run(mux_command, "Mux hasil RIFE dengan audio/subtitle asli", stream=True)
            stage_times["ffmpeg_encode_mux"] += time.perf_counter() - mux_started

        if not partial_output.is_file() or partial_output.stat().st_size < 1024:
            raise RuntimeError("FFmpeg pipe tidak menghasilkan file output yang valid.")
        check = probe(partial_output)
        if check["width"] != target_width or check["height"] != target_height:
            raise RuntimeError(
                f"Resolusi output tidak sesuai target: {check['width']}x{check['height']}"
            )
        if (use_rife or use_minterpolate) and check["fps"] < requested_fps * 0.98:
            raise RuntimeError(
                f"FPS output tidak mencapai target: {check['fps']:.3f} < {requested_fps:.3f}"
            )
        os.replace(partial_output, output)
        total = time.perf_counter() - started
        LOG.info(
            "Durasi tahap pipe (detik): %s | total=%.2f",
            " | ".join(f"{key}={value:.2f}" for key, value in stage_times.items()),
            total,
        )
        LOG.info(
            "Selesai: %s | %d frame input | %.2f GiB",
            output, processed, output.stat().st_size / 1024**3,
        )
        return output
    except Exception:
        for process in (decoder, encoder):
            if process is not None and process.poll() is None:
                process.terminate()
        for process in (decoder, encoder):
            if process is not None:
                try:
                    process.wait(timeout=10)
                except Exception:
                    process.kill()
        raise
    finally:
        input_error_file.close()
        output_error_file.close()
        if partial_output.exists():
            partial_output.unlink(missing_ok=True)
        if rife_work is not None:
            shutil.rmtree(rife_work, ignore_errors=True)


def source_meets_target(info, target):
    """Return true when fitting the source to the target would not enlarge it."""
    target_width = int(target["width"])
    target_height = int(target["height"])
    if target.get("preserve_aspect_ratio", True):
        scale = min(target_width / info["width"], target_height / info["height"])
        return scale <= 1.0
    return info["width"] >= target_width and info["height"] >= target_height


def should_skip_upscale(info, target):
    """Skip SR only when the source is strictly larger than the requested canvas.

    At an exact source-size target, Real-ESRGAN is still useful as a restoration
    pass: it reconstructs at higher internal resolution and the pipeline then
    downsamples back to the requested native dimensions.
    """
    return (
        source_meets_target(info, target)
        and info["width"] >= int(target["width"])
        and info["height"] >= int(target["height"])
        and (info["width"] > int(target["width"]) or info["height"] > int(target["height"]))
    )


def process_video(source, cfg):
    info = probe(source)
    LOG.info("Input: %s | %dx%d | %.3f FPS | %.1fs", source.name, info["width"], info["height"], info["fps"], info["duration"])
    temporal = cfg["temporal"]
    interpolation = bool(temporal.get("interpolation_enabled"))
    interpolation_backend = str(temporal.get("interpolation_backend", "ffmpeg_minterpolate")).lower()
    target_fps = float(temporal.get("target_fps", cfg["target"].get("fps", 120)))
    if interpolation and interpolation_backend not in ("ffmpeg_minterpolate", "rife"):
        raise RuntimeError(f"Backend interpolasi tidak dikenal: {interpolation_backend}")
    if interpolation and interpolation_backend == "rife" and abs(target_fps - round(target_fps)) > 0.001:
        raise ValueError("Backend RIFE memerlukan target_fps berupa bilangan bulat.")
    if interpolation and interpolation_backend == "rife" and target_fps > info["fps"] + 0.01:
        ensure_rife_backend(cfg)
    out_dir = Path(cfg["output"].get("directory") or source.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = cfg["output"].get("suffix", "_enhanced")
    container = cfg["output"].get("container", "mp4")
    output = out_dir / f"{source.stem}{suffix}.{container}"
    if output.exists() and not cfg["output"].get("overwrite", False):
        LOG.warning("Lewati karena output sudah ada dan overwrite=false: %s", output)
        return output
    # Skip any super-resolution backend when fitting the source to the target
    # canvas would not enlarge it. For stretch mode, both source dimensions must
    # meet the requested dimensions before the model can be skipped.
    upscale_settings = cfg.get("upscale", {})
    upscale_backend_name = str(upscale_settings.get("backend", "realesrgan")).lower()
    target = cfg["target"]
    backend_started = time.perf_counter()
    requested_scale = min(
        int(target["width"]) / info["width"],
        int(target["height"]) / info["height"],
    )
    already_meets_target = source_meets_target(info, target)
    skip_upscale = should_skip_upscale(info, target)
    if upscale_settings.get("enabled", True) and skip_upscale:
        LOG.info(
            "AI upscaling dilewati: sumber %dx%d sudah memenuhi/melebihi target %dx%d "
            "(skala fit %.3fx).",
            info["width"], info["height"], int(target["width"]), int(target["height"]),
            requested_scale,
        )
        backend = None
    else:
        if (
            upscale_settings.get("enabled", True)
            and upscale_backend_name == "realesrgan"
        ):
            ensure_python_dependencies()
        backend = make_backend(cfg)
    backend_init_seconds = time.perf_counter() - backend_started
    LOG.info("Upscale backend: %s", upscale_backend_name if backend else "disabled")
    LOG.info("Interpolation backend: %s", interpolation_backend if interpolation else "disabled")
    partial_output = output.with_name(output.stem + ".partial" + output.suffix)
    partial_output.unlink(missing_ok=True)
    if backend is None or isinstance(backend, AnimeVideoV3Backend):
        return process_video_pipe(
            source, cfg, info, backend, output, partial_output, backend_init_seconds
        )
    work = Path(tempfile.mkdtemp(prefix="anime_enhance_", dir="/content"))
    stage_times = {
        "backend_init": backend_init_seconds, "extract_frames": 0.0,
        "ai_inference": 0.0, "frame_read_write": 0.0,
        "resize": 0.0, "filters": 0.0, "temporal": 0.0,
        "encode_mux": 0.0,
    }
    total_started = time.perf_counter()
    try:
        frames_in, frames_out = work / "input", work / "output"
        frames_in.mkdir(); frames_out.mkdir()
        extract_started = time.perf_counter()
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(source), "-map", "0:v:0", "-vsync", "0", str(frames_in / "%08d.png")], "Mengekstrak frame")
        stage_times["extract_frames"] += time.perf_counter() - extract_started
        files = sorted(frames_in.glob("*.png"))
        limit = int(cfg["processing"].get("max_frames", 0))
        if limit > 0:
            files = files[:limit]
        if not files:
            raise RuntimeError("Tidak ada frame yang berhasil diekstrak.")
        LOG.info("Memproses %d frame...", len(files))
        batch_output_dir = None
        if backend and hasattr(backend, "enhance_files"):
            selected_dir = frames_in
            if limit > 0 and len(files) < len(list(frames_in.glob("*.png"))):
                selected_dir = work / "selected"
                selected_dir.mkdir()
                selected_files = []
                for path in files:
                    link = selected_dir / path.name
                    shutil.copy2(path, link)
                    selected_files.append(link)
                files = selected_files
            batch_output_dir = work / "upscaled"
            ai_started = time.perf_counter()
            backend.enhance_files(files, batch_output_dir)
            stage_times["ai_inference"] += time.perf_counter() - ai_started
        previous_frame = None
        processing_started = time.perf_counter()
        last_report = processing_started
        for index, path in enumerate(files, 1):
            frame_started = time.perf_counter()
            read_started = time.perf_counter()
            input_frame = (batch_output_dir / path.name) if batch_output_dir is not None else path
            frame = cv2.imread(str(input_frame), cv2.IMREAD_COLOR)
            stage_times["frame_read_write"] += time.perf_counter() - read_started
            if frame is None:
                raise RuntimeError(f"Gagal membaca frame: {input_frame.name}")
            if backend and batch_output_dir is None:
                if index == 1:
                    LOG.info("Inference AI frame pertama dimulai (model sudah dimuat; tile=%s)...",
                             cfg["upscale"].get("tile", "auto"))
                ai_started = time.perf_counter()
                frame = backend.enhance(frame)
                stage_times["ai_inference"] += time.perf_counter() - ai_started

            # Resize/canvas-fit first to cap the pixel count processed by CPU
            # filters. This avoids filtering a 4x model output before shrinking it.
            resize_started = time.perf_counter()
            frame = fit_frame(frame, target)
            stage_times["resize"] += time.perf_counter() - resize_started

            filter_started = time.perf_counter()
            frame = postprocess(frame, cfg["image"])
            stage_times["filters"] += time.perf_counter() - filter_started

            temporal_started = time.perf_counter()
            frame = temporal_stabilize(frame, previous_frame, cfg["temporal"])
            stage_times["temporal"] += time.perf_counter() - temporal_started
            previous_frame = frame.copy()

            dest = frames_out / path.name
            write_started = time.perf_counter()
            if not cv2.imwrite(str(dest), frame):
                raise RuntimeError(f"Gagal menulis frame: {dest.name}")
            stage_times["frame_read_write"] += time.perf_counter() - write_started
            now = time.perf_counter()
            if index == 1 or index == len(files) or index % 5 == 0:
                elapsed = now - processing_started
                rate = index / elapsed if elapsed > 0 else 0.0
                remaining = (len(files) - index) / rate if rate > 0 else 0.0
                LOG.info(
                    "Progres %d/%d (%.1f%%) | frame %.1fs | rata-rata %.2f fps | estimasi sisa %s",
                    index, len(files), index * 100 / len(files), now - frame_started,
                    rate, time.strftime("%H:%M:%S", time.gmtime(remaining))
                )
                last_report = now
        fps = info["fps"] or 24.0
        video_codec = cfg["output"].get("video_codec", "hevc_nvenc")
        preset = str(cfg["output"].get("preset", "medium"))
        crf = str(cfg["output"].get("crf", 18))
        pixel_format = str(cfg["output"].get("pixel_format", "yuv420p"))
        encode_args = ffmpeg_video_args(video_codec, preset, crf, pixel_format)
        audio_args = (["-c:a", "copy"] if cfg["output"].get("audio_mode", "copy") == "copy"
                      else ["-c:a", cfg["output"].get("audio_codec", "aac"), "-b:a", cfg["output"].get("audio_bitrate", "192k")])
        subtitle_args = []
        if cfg["output"].get("keep_subtitles", False):
            subtitle_args = ["-map", "1:s?", "-c:s", "mov_text" if container.lower() in ("mp4", "mov") else "copy"]
        faststart_args = ["-movflags", "+faststart"] if container.lower() == "mp4" else []
        encode_started = time.perf_counter()
        if interpolation and target_fps > fps + 0.01 and interpolation_backend == "rife":
            intermediate = work / "pre_rife.mp4"
            interpolated = work / "rife_interpolated.mp4"
            run(["ffmpeg", "-hide_banner", "-y", "-framerate", f"{fps:.8f}", "-i",
                 str(frames_out / "%08d.png"), "-an", "-c:v", "h264_nvenc", "-preset", "p2", "-rc", "vbr",
                 "-cq", "10", "-b:v", "0", "-pix_fmt", "yuv420p", str(intermediate)], "Menyusun video sementara untuk RIFE")
            runtime = cfg.get("runtime", {})
            rife_repo = Path(runtime.get("rife_repo_dir", "/content/ECCV2022-RIFE"))
            rife_model = Path(runtime.get("rife_model_dir", "/content/AnimeEnhancerModels/RIFE"))
            runner = work / "rife_runner.py"
            runner.write_text(
                "import runpy, sys, os, numpy as np, torch\n"
                "if os.environ.get('ANIME_RIFE_FORCE_CPU') == '1': torch.cuda.is_available = lambda: False\n"
                "for n, v in {'float': float, 'int': int, 'bool': bool, 'complex': complex, 'object': object, 'str': str}.items():\n"
                "    if not hasattr(np, n): setattr(np, n, v)\n"
                "_torch_load = torch.load\n"
                "def _trusted_checkpoint_load(*a, **kw):\n"
                "    kw.setdefault('weights_only', False)\n"
                "    return _torch_load(*a, **kw)\n"
                "torch.load = _trusted_checkpoint_load\n"
                "sys.argv = [sys.argv[1]] + sys.argv[2:]\n"
                "runpy.run_path(sys.argv[0], run_name='__main__')\n",
                encoding="utf-8"
            )
            rife_exp, rife_native_fps = rife_interpolation_plan(fps, target_fps)
            rife_cmd = [sys.executable, str(runner), str(rife_repo / "inference_video.py"),
                        "--video", str(intermediate), "--output", str(interpolated),
                        "--fps", str(rife_native_fps), "--exp", str(rife_exp), "--model", str(rife_model)]
            try:
                import torch
                if bool(temporal.get("half_precision", True)) and cfg["processing"].get("device", "auto") != "cpu" and torch.cuda.is_available():
                    rife_cmd.append("--fp16")
            except Exception:
                pass
            rife_env = os.environ.copy()
            if cfg["processing"].get("device", "auto") == "cpu":
                rife_env["ANIME_RIFE_FORCE_CPU"] = "1"
            run(rife_cmd, "Interpolasi neural RIFE", cwd=str(rife_repo), env=rife_env, stream=True)
            mux = ["ffmpeg", "-hide_banner", "-y", "-i", str(interpolated), "-i", str(source),
                   "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1", "-map_chapters", "1",
                   "-vf", f"fps={target_fps:g}"]
            mux += encode_args
            mux += audio_args
            if cfg["output"].get("keep_subtitles", False):
                mux += ["-map", "1:s?", "-c:s", "mov_text" if container.lower() in ("mp4", "mov") else "copy"]
            mux += faststart_args + [str(partial_output)]
            run(mux, "Mux hasil RIFE dengan audio/subtitle asli")
            LOG.info("Interpolasi neural RIFE: %.3f -> %.3f FPS", fps, target_fps)
        else:
            cmd = ["ffmpeg", "-hide_banner", "-y", "-framerate", f"{fps:.8f}",
                   "-i", str(frames_out / "%08d.png"), "-i", str(source),
                   "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1", "-map_chapters", "1"]
            if interpolation and target_fps > fps + 0.01:
                vf = (f"minterpolate=fps={target_fps:g}:mi_mode=mci:"
                      "mc_mode=aobmc:me_mode=bidir:vsbmc=1")
                cmd += ["-vf", vf]
                LOG.info("Interpolasi optical-flow: %.3f -> %.3f FPS", fps, target_fps)
            else:
                LOG.info("FPS output dipertahankan: %.3f", fps)
            cmd += encode_args
            cmd += audio_args + subtitle_args + faststart_args + [str(partial_output)]
            run(cmd, "Menyusun video dan mempertahankan audio")
        stage_times["encode_mux"] += time.perf_counter() - encode_started
        if not partial_output.is_file() or partial_output.stat().st_size < 1024:
            raise RuntimeError("File output sementara tidak terbentuk atau ukurannya tidak valid.")
        check = probe(partial_output)
        if check["width"] != int(cfg["target"]["width"]) or check["height"] != int(cfg["target"]["height"]):
            raise RuntimeError(f"Resolusi output tidak sesuai target: {check['width']}x{check['height']}")
        if cfg["temporal"].get("interpolation_enabled") and target_fps > fps + 0.01 and check["fps"] < target_fps * 0.98:
            raise RuntimeError(f"FPS output tidak mencapai target: {check['fps']:.3f} < {target_fps:.3f}")
        os.replace(partial_output, output)
        stage_times["total"] = time.perf_counter() - total_started
        LOG.info("Durasi tahap (detik): %s", " | ".join(
            f"{name}={seconds:.2f}" for name, seconds in stage_times.items()
        ))
        LOG.info("Selesai: %s (%.2f GiB)", output, output.stat().st_size / 1024**3)
    finally:
        if backend is not None and hasattr(backend, "temp"):
            shutil.rmtree(backend.temp, ignore_errors=True)
        if partial_output.exists():
            partial_output.unlink(missing_ok=True)
        if cfg["processing"].get("keep_temp"):
            LOG.info("Temporary frames disimpan: %s", work)
        else:
            shutil.rmtree(work, ignore_errors=True)


def normalize_drive_paths(cfg):
    """Accept both Colab Drive mount spellings: MyDrive and My Drive."""
    roots = (Path("/content/drive/MyDrive"), Path("/content/drive/My Drive"))
    existing = next((root for root in roots if root.exists()), None)
    if existing is None:
        return
    def normalize(value):
        if not value:
            return value
        raw = str(value)
        for root in roots:
            root_text = str(root)
            if raw == root_text or raw.startswith(root_text + os.sep):
                suffix = raw[len(root_text):]
                return str(existing) + suffix
        return raw
    cfg.setdefault("input", {})["path"] = normalize(cfg.get("input", {}).get("path", ""))
    cfg.setdefault("output", {})["directory"] = normalize(cfg.get("output", {}).get("directory", ""))
    runtime = cfg.setdefault("runtime", {})
    for key in ("log_dir", "profile_dir", "model_dir", "rife_model_dir"):
        if runtime.get(key):
            runtime[key] = normalize(runtime[key])


def main():
    parser = argparse.ArgumentParser(description="Custom anime video enhancement worker")
    parser.add_argument("--config", help="Path to JSON configuration")
    parser.add_argument("--profile", help="Profile name or JSON path")
    parser.add_argument("--config-json", help="Runtime JSON configuration supplied by controller")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args)
    normalize_drive_paths(cfg)
    validate_config(cfg)
    log_dir = cfg.get("runtime", {}).get("log_dir")
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        log_file = Path(log_dir) / f"anime-enhance-{time.strftime('%Y%m%d-%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        LOG.addHandler(file_handler)
        LOG.info("Log disimpan ke Google Drive: %s", log_file)
    source = Path(cfg["input"].get("path", "")).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"Input tidak ditemukan: {source}")
    if not os.path.isdir("/content"):
        raise RuntimeError("Worker ini harus dijalankan di Google Colab.")
    if not os.path.ismount("/content/drive"):
        raise RuntimeError("Google Drive belum ter-mount.")
    require_tools()
    runtime = cfg.get("runtime", {})
    model_dir = runtime.get("model_dir")
    if model_dir:
        os.environ["ANIME_ENHANCER_MODEL_DIR"] = str(model_dir)
        Path(model_dir).mkdir(parents=True, exist_ok=True)
    gpu_report()
    require_cuda_for_job(cfg)
    require_nvenc(cfg["output"].get("video_codec", "hevc_nvenc"))
    if cfg.get("temporal", {}).get("interpolation_enabled") and str(cfg.get("temporal", {}).get("interpolation_backend", "")).lower() == "rife":
        require_nvenc("h264_nvenc")
    if source.is_file():
        videos = [source]
    else:
        extensions = {e.lower() for e in cfg["input"].get("extensions", [])}
        iterator = source.rglob("*") if cfg["input"].get("recursive") else source.iterdir()
        videos = sorted(p for p in iterator if p.is_file() and p.suffix.lower() in extensions)
    if not videos:
        raise RuntimeError(f"Tidak ada video yang ditemukan di {source}")
    LOG.info("Jumlah video: %d", len(videos))
    start = time.time()
    for index, video in enumerate(videos, 1):
        LOG.info("========== VIDEO %d/%d ==========", index, len(videos))
        process_video(video, cfg)
    LOG.info("Semua video selesai dalam %.1f detik.", time.time() - start)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logging.exception("Enhancement gagal: %s", exc)
        sys.exit(1)
