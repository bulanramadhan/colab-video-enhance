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

if ! colab status -s "$SESSION_NAME"; then
    echo "[INFO] Membuat Colab session..."
    run_visible colab new -s "$SESSION_NAME" --gpu T4 || { echo "[ERROR] Gagal membuat session."; exit 1; }
fi

cat > "$TMP_DIR/check_drive.py" <<'PY'
import os
print("DRIVE_MOUNTED=" + ("1" if os.path.ismount("/content/drive") else "0"), flush=True)
PY

if ! colab exec -s "$SESSION_NAME" -f "$TMP_DIR/check_drive.py" >"$OUTPUT_FILE" 2>&1; then
    cat "$OUTPUT_FILE"; echo "[ERROR] Tidak dapat memeriksa Colab Drive."; exit 1
fi

if ! grep -q "DRIVE_MOUNTED=1" "$OUTPUT_FILE"; then
    echo "[INFO] Google Drive belum ter-mount. Ikuti autentikasi yang ditampilkan."
    run_visible colab drivemount -s "$SESSION_NAME" || { echo "[ERROR] Mount Drive gagal."; exit 1; }
    if ! colab exec -s "$SESSION_NAME" -f "$TMP_DIR/check_drive.py" >"$OUTPUT_FILE" 2>&1 || ! grep -q "DRIVE_MOUNTED=1" "$OUTPUT_FILE"; then
        cat "$OUTPUT_FILE"; echo "[ERROR] Verifikasi mount Drive gagal."; exit 1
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
colab exec -s "$SESSION_NAME" -f "$TMP_DIR/prepare_drive.py" --timeout 0

read -r -p "Video/folder sumber [$DRIVE_SOURCE]: " INPUT_PATH
INPUT_PATH="${INPUT_PATH:-$DRIVE_SOURCE}"
read -r -p "Folder output [$DRIVE_OUTPUT]: " OUTPUT_PATH
OUTPUT_PATH="${OUTPUT_PATH:-$DRIVE_OUTPUT}"
read -r -p "Config JSON lokal (kosong = default): " CONFIG_OVERRIDE
CONFIG_PATH="${CONFIG_OVERRIDE:-$SCRIPT_DIR/$DEFAULT_CONFIG}"
[[ -f "$CONFIG_PATH" ]] || { echo "[ERROR] Config tidak ditemukan: $CONFIG_PATH"; exit 1; }
read -r -p "Nama profil Drive (kosong = tanpa profil): " PROFILE_NAME

python - "$CONFIG_FILE" "$CONFIG_PATH" "$INPUT_PATH" "$OUTPUT_PATH" "$DRIVE_LOG_DIR" "$DRIVE_PROFILE_DIR" "$DRIVE_MODEL_DIR" "$PROFILE_NAME" <<'PY'
import json, sys
out, cfg, source, dest, log_dir, profile_dir, model_dir, profile = sys.argv[1:]
with open(cfg, encoding="utf-8") as f: data = json.load(f)
data.setdefault("input", {})["path"] = source
data.setdefault("output", {})["directory"] = dest
runtime = data.setdefault("runtime", {})
runtime["log_dir"] = log_dir
runtime["profile_dir"] = profile_dir
runtime["model_dir"] = model_dir
if profile.strip():
    import re
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", profile.strip()) or profile.strip() in (".", ".."):
        raise SystemExit("Nama profil hanya boleh berisi huruf, angka, titik, garis bawah, dan tanda hubung.")
    runtime["profile"] = profile.strip()
with open(out, "w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False)
print("[OK] Konfigurasi proses disiapkan.")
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
