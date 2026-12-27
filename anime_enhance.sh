#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail

SESSION_NAME="anime-enhance"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"
TMP_DIR="$(mktemp -d "${TMPDIR:-$PREFIX/tmp}/anime-enhance.XXXXXX")"
CONFIG_FILE="$TMP_DIR/config.json"
WRAPPER_FILE="$TMP_DIR/colab_bootstrap.py"
OUTPUT_FILE="$TMP_DIR/colab_output.txt"
DRIVE_BASE="/content/drive/MyDrive/colab-projects/video-enhance"
LEGACY_FOLDER="/content/drive/My Drive/Anime"

cleanup() { [[ -n "${TMP_DIR:-}" && -d "$TMP_DIR" ]] && rm -rf "$TMP_DIR"; }
trap cleanup EXIT

run_visible() {
    if command -v script >/dev/null 2>&1; then
        local line
        printf -v line '%q ' "$@"
        script -q -e -c "$line" /dev/null
    else
        "$@"
    fi
}

for command_name in colab python; do
    command -v "$command_name" >/dev/null 2>&1 || { echo "[ERROR] Perintah $command_name tidak ditemukan."; exit 1; }
done
bash -n "$SCRIPT_DIR/anime_enhance.sh" || { echo "[ERROR] Sintaks controller shell tidak valid."; exit 1; }

[[ -f "$ENV_FILE" ]] || { echo "[ERROR] .env tidak ditemukan. Salin .env.example menjadi .env."; exit 1; }
chmod 600 "$ENV_FILE" 2>/dev/null || true
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

GITHUB_REPO="${GITHUB_REPO:-https://github.com/bulanramadhan/colab-video-enhance.git}"
GITHUB_BRANCH="${GITHUB_BRANCH:-main}"
COLAB_REPO_DIR="${COLAB_REPO_DIR:-/content/colab-video-enhance}"
DRIVE_SOURCE="${DRIVE_SOURCE:-$DRIVE_BASE/source}"
DRIVE_OUTPUT="${DRIVE_OUTPUT:-$DRIVE_BASE/output}"
DRIVE_LOG_DIR="${DRIVE_LOG_DIR:-$DRIVE_BASE/log}"
DRIVE_PROFILE_DIR="${DRIVE_PROFILE_DIR:-$DRIVE_BASE/profiles}"
DRIVE_MODEL_DIR="${DRIVE_MODEL_DIR:-$DRIVE_BASE/models}"
# Migrate values copied from the previous .env.example defaults, but preserve custom paths.
if [[ "$DRIVE_SOURCE" == "$LEGACY_FOLDER" ]]; then DRIVE_SOURCE="$DRIVE_BASE/source"; fi
if [[ "$DRIVE_OUTPUT" == "$LEGACY_FOLDER/Enhanced" ]]; then DRIVE_OUTPUT="$DRIVE_BASE/output"; fi
if [[ "$DRIVE_LOG_DIR" == "$LEGACY_FOLDER/EnhancerLogs" ]]; then DRIVE_LOG_DIR="$DRIVE_BASE/log"; fi
if [[ "$DRIVE_PROFILE_DIR" == "$LEGACY_FOLDER/EnhancerProfiles" ]]; then DRIVE_PROFILE_DIR="$DRIVE_BASE/profiles"; fi
if [[ "$DRIVE_MODEL_DIR" == "$LEGACY_FOLDER/EnhancerModels" ]]; then DRIVE_MODEL_DIR="$DRIVE_BASE/models"; fi
DEFAULT_CONFIG="${DEFAULT_CONFIG:-config/default.json}"

echo "============================================================"
echo "          ANIME VIDEO ENHANCEMENT - COLAB"
echo "============================================================"
echo "[INFO] Repository : $GITHUB_REPO"
echo "[INFO] Branch     : $GITHUB_BRANCH"
echo "[INFO] Session    : $SESSION_NAME"
command -v timeout >/dev/null 2>&1 || { echo "[ERROR] Perintah timeout tidak tersedia. Install: pkg install coreutils"; exit 1; }

# Distinguish a genuinely missing session from an ambiguous status failure.
# Only the exact "Session '<name>' not found." response triggers auto-creation.
STATUS_FILE="$TMP_DIR/colab_status.txt"
echo "[INFO] Memeriksa status Colab session..."
if ! timeout 35s colab status -s "$SESSION_NAME" >"$STATUS_FILE" 2>&1; then
    if grep -Fq "[colab] Session '$SESSION_NAME' not found." "$STATUS_FILE"; then
        cat "$STATUS_FILE"
        echo "[INFO] Sesi belum ada. Membuat sesi Colab baru dengan GPU T4..."
        run_visible colab new -s "$SESSION_NAME" --gpu T4 || {
            echo "[ERROR] Gagal membuat sesi Colab baru."
            exit 1
        }
        echo "[INFO] Memverifikasi sesi yang baru dibuat..."
        SESSION_READY=0
        for attempt in 1 2 3 4 5; do
            : >"$STATUS_FILE"
            if timeout 35s colab status -s "$SESSION_NAME" >"$STATUS_FILE" 2>&1; then
                SESSION_READY=1
                break
            fi
            echo "[INFO] Sesi belum siap (percobaan $attempt/5); menunggu 6 detik..."
            sleep 6
        done
        if [[ "$SESSION_READY" != "1" ]]; then
            cat "$STATUS_FILE"
            echo "[ERROR] Sesi baru dibuat tetapi statusnya belum dapat diverifikasi."
            exit 1
        fi
    else
        cat "$STATUS_FILE"
        echo "[ERROR] Status sesi tidak dapat dipastikan (koneksi/API/auth timeout atau error CLI)."
        echo "[INFO] Tidak membuat sesi baru karena kegagalan status belum membuktikan sesi tidak ada."
        exit 1
    fi
fi
cat "$STATUS_FILE"

cat > "$TMP_DIR/check_drive.py" <<'PY'
import os
print("DRIVE_MOUNTED=" + ("1" if os.path.ismount("/content/drive") else "0"), flush=True)
PY

check_drive_mount() {
    local label="$1"
    : >"$OUTPUT_FILE"
    echo "[INFO] $label"
    if ! timeout 120s colab exec -s "$SESSION_NAME" -f "$TMP_DIR/check_drive.py" --timeout 90 >"$OUTPUT_FILE" 2>&1; then
        cat "$OUTPUT_FILE"
        echo "[ERROR] Pemeriksaan Drive gagal atau timeout saat menjalankan colab exec."
        echo "[INFO] Periksa sesi: colab status -s $SESSION_NAME"
        echo "[INFO] Jika sesi tidak merespons, pulihkan/restart sesi dari Colab lalu jalankan ulang."
        return 1
    fi
    cat "$OUTPUT_FILE"
    grep -q "DRIVE_MOUNTED=1" "$OUTPUT_FILE"
}

if ! check_drive_mount "Memeriksa Google Drive pada sesi Colab..."; then
    if ! grep -q "DRIVE_MOUNTED=0" "$OUTPUT_FILE"; then
        echo "[ERROR] Status Drive tidak diketahui; tidak akan mencoba mount atau membuat sesi baru."
        exit 1
    fi
    echo "[INFO] Google Drive belum ter-mount. Memulai proses mount..."
    run_visible colab drivemount -s "$SESSION_NAME" || { echo "[ERROR] Mount Drive gagal."; exit 1; }
    if ! check_drive_mount "Memverifikasi ulang Google Drive..."; then
        echo "[ERROR] Drive belum terverifikasi setelah mount."
        exit 1
    fi
fi
echo "[OK] Google Drive siap."

# Create the standard persistent workspace on Drive before asking for paths.
python - "$TMP_DIR/prepare_drive.py" "$DRIVE_SOURCE" "$DRIVE_OUTPUT" "$DRIVE_LOG_DIR" "$DRIVE_PROFILE_DIR" "$DRIVE_MODEL_DIR" <<'PY'
import sys
from pathlib import Path
script, *folders = sys.argv[1:]
Path(script).write_text(
    "from pathlib import Path\n"
    "for value in " + repr(folders) + ":\n"
    "    Path(value).expanduser().mkdir(parents=True, exist_ok=True)\n"
    "    print('[OK] Folder siap: ' + value, flush=True)\n",
    encoding="utf-8"
)
PY
timeout 120s colab exec -s "$SESSION_NAME" -f "$TMP_DIR/prepare_drive.py" --timeout 90

read -r -p "Video/folder sumber [$DRIVE_SOURCE]: " INPUT_PATH
INPUT_PATH="${INPUT_PATH:-$DRIVE_SOURCE}"
read -r -p "Folder output [$DRIVE_OUTPUT]: " OUTPUT_PATH
OUTPUT_PATH="${OUTPUT_PATH:-$DRIVE_OUTPUT}"
read -r -p "Config JSON lokal (kosong = default): " CONFIG_OVERRIDE
CONFIG_PATH="${CONFIG_OVERRIDE:-$SCRIPT_DIR/$DEFAULT_CONFIG}"
[[ -f "$CONFIG_PATH" ]] || { echo "[ERROR] Config tidak ditemukan: $CONFIG_PATH"; exit 1; }
read -r -p "Nama profil Drive (kosong = tanpa profil): " PROFILE_NAME

python - "$CONFIG_FILE" "$CONFIG_PATH" "$INPUT_PATH" "$OUTPUT_PATH" "$DRIVE_LOG_DIR" "$DRIVE_PROFILE_DIR" "$DRIVE_MODEL_DIR" "$PROFILE_NAME" <<'PY'
import json, re, sys
# This Python block is supplied through a heredoc, so stdin is the script itself.
# Read interactive answers from the controlling Termux terminal instead.
try:
    sys.stdin = open("/dev/tty", "r", encoding="utf-8")
except OSError as exc:
    raise SystemExit("Terminal interaktif tidak tersedia (/dev/tty); jalankan bash anime_enhance.sh langsung dari Termux, tanpa pipe atau background.") from exc

out, cfg, source, dest, log_dir, profile_dir, model_dir, profile = sys.argv[1:]
with open(cfg, encoding="utf-8") as f: data = json.load(f)

def choose(label, options, default):
    print("\\n" + label)
    for key, description in options:
        print(f"  {key}) {description}")
    while True:
        value = input(f"Pilih [{default}]: ").strip() or default
        if value in dict(options):
            return value
        print("Pilihan tidak valid.")

def number(label, default, allowed):
    while True:
        value = input(f"{label} [{default}]: ").strip() or str(default)
        if value in allowed:
            return value
        print("Pilihan tidak valid: " + ", ".join(allowed))

print("\\n========== KONFIGURASI ENHANCEMENT ==========")
mode = choose("Mode kualitas:", [
    ("1", "Cepat - Real-ESRGAN CUDA, tanpa interpolasi, NVENC"),
    ("2", "Seimbang - CUDA + RIFE + NVENC (rekomendasi)"),
    ("3", "Kualitas tinggi - CUDA + RIFE + NVENC"),
    ("4", "Kustom - atur parameter utama sendiri"),
], "2")
if mode == "1":
    data["upscale"].update(enabled=True, backend="realesrgan", model="RealESRGAN_x4plus_anime_6B", scale=2, tile=256, half_precision=True)
    data["target"].update(width=1280, height=720, fps=30)
    data["temporal"]["interpolation_enabled"] = False
    data["output"].update(video_codec="h264_nvenc", crf=20, preset="veryfast")
elif mode == "2":
    data["upscale"].update(enabled=True, backend="realesrgan", model="RealESRGAN_x4plus_anime_6B", scale=4, tile=256, half_precision=True)
    data["target"].update(width=1920, height=1080, fps=60)
    data["temporal"]["interpolation_enabled"] = True
    data["temporal"].update(interpolation_backend="rife", target_fps=60)
    data["output"].update(video_codec="h264_nvenc", crf=18, preset="medium")
elif mode == "3":
    data["upscale"].update(enabled=True, backend="realesrgan", model="RealESRGAN_x4plus_anime_6B", scale=4, tile=256, half_precision=True)
    data["target"].update(width=3840, height=2160, fps=60)
    data["temporal"]["interpolation_enabled"] = True
    data["temporal"].update(interpolation_backend="ffmpeg_minterpolate", target_fps=60)
    data["output"].update(video_codec="hevc_nvenc", crf=16, preset="medium")
else:
    data["target"]["width"] = int(number("Lebar output", data["target"]["width"], ["1280", "1920", "2560", "3840"]))
    data["target"]["height"] = int(number("Tinggi output", data["target"]["height"], ["720", "1080", "1440", "2160"]))
    data["upscale"]["scale"] = int(number("Faktor upscale", data["upscale"]["scale"], ["2", "3", "4"]))
    fps = int(number("FPS output", data["target"]["fps"], ["24", "30", "48", "60", "90", "120"]))
    data["target"]["fps"] = fps
    data["temporal"]["target_fps"] = fps
    data["temporal"]["interpolation_enabled"] = choose("Interpolasi frame:", [("1", "Aktif"), ("2", "Nonaktif")], "1") == "1"
    data["output"]["video_codec"] = choose("Codec video:", [("1", "H.264 NVIDIA NVENC - GPU"), ("2", "H.265 NVIDIA NVENC - GPU")], "1")
    data["output"]["video_codec"] = "h264_nvenc" if data["output"]["video_codec"] == "1" else "hevc_nvenc"
    data["output"]["crf"] = int(number("CRF (lebih kecil = kualitas lebih tinggi)", data["output"]["crf"], ["16", "18", "20", "22", "24"]))
    data["output"]["preset"] = choose("Kecepatan encoding:", [("1", "veryfast"), ("2", "medium"), ("3", "slow")], "2")
    data["output"]["preset"] = {"1": "veryfast", "2": "medium", "3": "slow"}[data["output"]["preset"]]

# Select the AI upscaling engine independently from the quality preset.
engine = choose("Pilih engine AI upscaling:", [
    ("1", "Real-ESRGAN - CUDA (NVIDIA GPU), model khusus anime"),
    ("2", "Real-CUGAN - Vulkan GPU (NVIDIA), bukan CUDA"),
    ("3", "Anime4KCPP - CPU (tidak disarankan untuk mode GPU)"),
    ("4", "Nonaktif - tanpa AI upscaling"),
], "1")
if engine == "1":
    # Preserve the scale and tile chosen by the quality preset/custom settings.
    data["upscale"].update(enabled=True, backend="realesrgan",
        model="RealESRGAN_x4plus_anime_6B", half_precision=True)
elif engine == "2":
    data["upscale"].update(enabled=True, backend="realcugan",
        scale=2, noise_level=0, tile=0, gpu_id=0)
elif engine == "3":
    data["upscale"].update(enabled=True, backend="anime4kcpp",
        model="acnet-legacy-gan", processor="cpu", device_id=0, scale=2, threads=2)
else:
    data["upscale"]["enabled"] = False

# CUDA is mandatory for Real-ESRGAN and neural RIFE; never silently fall back to CPU.
if ((data["upscale"].get("enabled", True) and data["upscale"].get("backend") == "realesrgan")
        or (data["temporal"].get("interpolation_enabled")
            and data["temporal"].get("interpolation_backend") == "rife")):
    data.setdefault("processing", {})["device"] = "cuda"

data.setdefault("input", {})["path"] = source
data.setdefault("output", {})["directory"] = dest
runtime = data.setdefault("runtime", {})
runtime.update(log_dir=log_dir, profile_dir=profile_dir, model_dir=model_dir)
if profile.strip():
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", profile.strip()) or profile.strip() in (".", ".."):
        raise SystemExit("Nama profil hanya boleh berisi huruf, angka, titik, garis bawah, dan tanda hubung.")
    runtime["profile"] = profile.strip()

print("\\n========== RINGKASAN ==========")
print(f"Mode: {['', 'Cepat', 'Seimbang', 'Kualitas tinggi', 'Kustom'][int(mode)]}")
print(f"Output: {data['target']['width']}x{data['target']['height']} @ {data['target']['fps']} FPS")
if data["upscale"].get("enabled", True):
    print(f"Engine AI: {data['upscale']['backend']} | Skala x{data['upscale']['scale']} | Model: {data['upscale'].get('model', 'default')}")
    if data["upscale"]["backend"] == "realesrgan":
        print("Perangkat inference: CUDA (wajib; job dibatalkan jika GPU Colab tidak terdeteksi)")
    if data["upscale"]["backend"] == "realcugan":
        print(f"Real-CUGAN: noise level {data['upscale'].get('noise_level', 0)} | GPU id {data['upscale'].get('gpu_id', 0)}")
    elif data["upscale"]["backend"] == "anime4kcpp":
        print(f"Anime4KCPP: {data['upscale'].get('model')} | processor {data['upscale'].get('processor', 'cpu')}")
else:
    print("AI upscaling: Nonaktif")
print(f"Interpolasi: {'Aktif' if data['temporal']['interpolation_enabled'] else 'Nonaktif'}")
print(f"Encoding: {data['output']['video_codec']} | CRF {data['output']['crf']} | preset {data['output']['preset']}")
if input("Mulai enhancement dengan konfigurasi ini? [y/N]: ").strip().lower() not in ("y", "ya"):
    raise SystemExit("Dibatalkan pengguna; tidak ada proses enhancement yang dimulai.")
with open(out, "w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False, indent=2)
print("[OK] Konfigurasi disimpan untuk proses ini.")
PY

# Token is converted to a temporary HTTP Authorization header locally.
# The token is never placed in a remote URL, .git/config, or console output.
python - "$WRAPPER_FILE" "$CONFIG_FILE" "$GITHUB_REPO" "$GITHUB_BRANCH" "$COLAB_REPO_DIR" <<'PY'
import base64, json, os, sys
wrapper, config_path, repo, branch, repo_dir = sys.argv[1:]
token = os.environ.get("GITHUB_TOKEN", "")
with open(config_path, encoding="utf-8") as f: config = json.load(f)
header = ""
if token:
    raw = base64.b64encode(("x-access-token:" + token).encode()).decode()
    header = "AUTHORIZATION: basic " + raw
payload = {"repo": repo, "branch": branch, "repo_dir": repo_dir, "header": header, "config": config}
bootstrap = r'''
import json, os, subprocess, sys
# Colab executes uploaded scripts as notebook cells, where __file__ is undefined.
# The local wrapper is removed by the Termux controller's EXIT cleanup trap.
P = json.loads(__PAYLOAD__)
repo, branch, dest, header = P["repo"], P["branch"], P["repo_dir"], P["header"]
def git(args):
    env = os.environ.copy()
    if header:
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.extraheader"
        env["GIT_CONFIG_VALUE_0"] = header
    proc = subprocess.run(["git"] + args, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        detail = "\n".join(proc.stdout.splitlines()[-25:])
        raise RuntimeError("Git operation failed (credentials redacted).\n" + detail)
os.makedirs(os.path.dirname(dest), exist_ok=True)
if os.path.isdir(os.path.join(dest, ".git")):
    remote = subprocess.check_output(["git", "-C", dest, "remote", "get-url", "origin"], text=True).strip()
    if remote.rstrip("/") != repo.rstrip("/"):
        raise RuntimeError("Direktori Colab sudah berisi repository berbeda: " + dest)
    dirty = subprocess.check_output(["git", "-C", dest, "status", "--porcelain"], text=True).strip()
    if dirty:
        raise RuntimeError("Repository Colab memiliki perubahan lokal; hentikan agar tidak menimpa perubahan.")
    git(["-C", dest, "fetch", "--prune", "origin", branch])
    subprocess.run(["git", "-C", dest, "checkout", branch], check=True)
    subprocess.run(["git", "-C", dest, "merge", "--ff-only", "FETCH_HEAD"], check=True)
else:
    if os.path.exists(dest) and os.listdir(dest):
        raise RuntimeError("Folder tujuan clone sudah ada dan tidak kosong: " + dest)
    git(["clone", "--branch", branch, "--single-branch", repo, dest])
print("[OK] Source repository siap.", flush=True)
# Ensure no credential header is inherited by the actual worker.
P["config"].setdefault("runtime", {})["repo_dir"] = dest
os.environ.pop("GITHUB_TOKEN", None)
worker = os.path.join(dest, "anime_enhance.py")
subprocess.run([sys.executable, "-m", "py_compile", worker], check=True)
print("[OK] Pemeriksaan sintaks worker lulus.", flush=True)
tests = os.path.join(dest, "tests")
if os.path.isdir(tests):
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=dest, check=True)
    print("[OK] Unit tests worker lulus.", flush=True)
else:
    raise RuntimeError("Folder tests tidak ditemukan; preflight dibatalkan.")
worker_cmd = [sys.executable, worker, "--config-json", json.dumps(P["config"])]
worker_proc = subprocess.Popen(
    worker_cmd, cwd=dest, stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT, text=True, bufsize=1
)
worker_tail = []
assert worker_proc.stdout is not None
for worker_line in worker_proc.stdout:
    print(worker_line, end="", flush=True)
    worker_tail.append(worker_line.rstrip())
    if len(worker_tail) > 100:
        worker_tail.pop(0)
worker_code = worker_proc.wait()
if worker_code:
    detail = "\n".join(worker_tail)
    raise RuntimeError(
        "Enhancement worker gagal (exit " + str(worker_code) + "). "
        "Pesan error worker ada di output di atas.\n" + detail
    )
'''
bootstrap = bootstrap.replace("__PAYLOAD__", repr(json.dumps(payload)))
with open(wrapper, "w", encoding="utf-8") as f: f.write(bootstrap)
print("[OK] Colab bootstrap wrapper dibuat.")
PY

echo "[INFO] Menjalankan enhancement di Colab (timeout unlimited)..."
if run_visible colab exec -s "$SESSION_NAME" -f "$WRAPPER_FILE" --timeout 0; then
    echo "[OK] Proses Colab selesai."
else
    status=$?
    echo "[ERROR] Proses Colab gagal (exit $status)."
    exit "$status"
fi
