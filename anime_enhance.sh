#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail
readonly SESSION_NAME="anime-enhance-gradio"
readonly REPO_URL="https://github.com/bulanramadhan/colab-video-enhance.git"
readonly BRANCH="gradio-ui"
readonly REPO_DIR="/content/colab-video-enhance-gradio"
readonly DRIVE_BASE="/content/drive/MyDrive/colab-projects/video-enhance"
readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly ENV_FILE="$SCRIPT_DIR/.env"
readonly TMP_DIR="$(mktemp -d "${TMPDIR:-$PREFIX/tmp}/anime-gradio.XXXXXX")"
readonly BOOTSTRAP="$TMP_DIR/launch_gradio.py"
readonly STATUS_FILE="$TMP_DIR/colab-status.txt"
cleanup() { [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]] && rm -rf "$TMP_DIR"; }
trap cleanup EXIT INT TERM
for command_name in colab python; do
    command -v "$command_name" >/dev/null 2>&1 || { echo "[ERROR] Perintah $command_name tidak ditemukan." >&2; exit 1; }
done
command -v timeout >/dev/null 2>&1 || { echo "[ERROR] timeout tidak tersedia. Install: pkg install coreutils"; exit 1; }
[[ -f "$ENV_FILE" ]] || { echo "[ERROR] File .env tidak ditemukan. Buat .env dari .env.example."; exit 1; }
chmod 600 "$ENV_FILE" 2>/dev/null || true
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a
echo "============================================================"
echo "       ANIME VIDEO ENHANCEMENT - GRADIO / COLAB"
echo "============================================================"
echo "[INFO] Branch  : $BRANCH"
echo "[INFO] Session : $SESSION_NAME"
echo "[INFO] Drive   : $DRIVE_BASE"
echo "[INFO] Memeriksa sesi Colab..."
if ! timeout 35s colab status -s "$SESSION_NAME" >"$STATUS_FILE" 2>&1; then
    if grep -Fq "[colab] Session '$SESSION_NAME' not found." "$STATUS_FILE"; then
        cat "$STATUS_FILE"
        SESSION_MARKER="$HOME/.cache/colab-video-enhance/anime-enhance-gradio.created"
        if [[ -f "$SESSION_MARKER" ]]; then
            echo "[ERROR] Sesi pernah dibuat tetapi sekarang tidak terdaftar di CLI lokal."
            echo "[SAFEGUARD] Tidak membuat runtime baru otomatis karena runtime lama mungkin masih hidup."
            echo "[ACTION] Periksa daftar runtime di Google Colab. Hanya jika runtime lama benar-benar sudah dihentikan:"
            echo "         rm -f '$SESSION_MARKER'"
            exit 1
        fi
        echo "[INFO] Membuat sesi Colab GPU T4 pertama kali..."
        colab new -s "$SESSION_NAME" --gpu T4
        mkdir -p "$(dirname "$SESSION_MARKER")"
        : > "$SESSION_MARKER"
        ready=0
        for attempt in 1 2 3 4 5 6 7 8; do
            : >"$STATUS_FILE"
            if timeout 35s colab status -s "$SESSION_NAME" >"$STATUS_FILE" 2>&1; then ready=1; break; fi
            echo "[INFO] Menunggu sesi T4 siap ($attempt/8)..."
            sleep 6
        done
        if [[ "$ready" != "1" ]]; then cat "$STATUS_FILE"; echo "[ERROR] Sesi baru belum dapat diverifikasi."; exit 1; fi
    else
        cat "$STATUS_FILE"
        echo "[ERROR] Status sesi tidak dapat dipastikan; tidak membuat sesi duplikat."
        exit 1
    fi
fi
if grep -Fq "[colab] Session '$SESSION_NAME' not found." "$STATUS_FILE"; then
    echo "[ERROR] Session tidak tersedia; bootstrap dihentikan agar tidak memakai runtime yang salah."
    exit 1
fi
mkdir -p "$HOME/.cache/colab-video-enhance"
: > "$HOME/.cache/colab-video-enhance/anime-enhance-gradio.created"
cat "$STATUS_FILE"
cat >"$TMP_DIR/check_drive.py" <<'PY'
import os
print("DRIVE_MOUNTED=" + ("1" if os.path.ismount("/content/drive") else "0"), flush=True)
PY
if ! timeout 120s colab exec -s "$SESSION_NAME" -f "$TMP_DIR/check_drive.py" --timeout 90 >"$TMP_DIR/drive-check.txt" 2>&1; then
    cat "$TMP_DIR/drive-check.txt"; echo "[ERROR] Tidak dapat memeriksa mount Google Drive."; exit 1
fi
cat "$TMP_DIR/drive-check.txt"
if ! grep -q "DRIVE_MOUNTED=1" "$TMP_DIR/drive-check.txt"; then
    if ! grep -q "DRIVE_MOUNTED=0" "$TMP_DIR/drive-check.txt"; then echo "[ERROR] Status mount Drive tidak diketahui."; exit 1; fi
    echo "[INFO] Memasang Google Drive..."
    colab drivemount -s "$SESSION_NAME"
    if ! timeout 120s colab exec -s "$SESSION_NAME" -f "$TMP_DIR/check_drive.py" --timeout 90 >"$TMP_DIR/drive-check.txt" 2>&1; then
        cat "$TMP_DIR/drive-check.txt"; echo "[ERROR] Verifikasi ulang Drive gagal."; exit 1
    fi
    cat "$TMP_DIR/drive-check.txt"
    grep -q "DRIVE_MOUNTED=1" "$TMP_DIR/drive-check.txt" || { echo "[ERROR] Google Drive belum ter-mount."; exit 1; }
fi
echo "[OK] Google Drive siap."
python - "$BOOTSTRAP" "$REPO_URL" "$BRANCH" "$REPO_DIR" "$DRIVE_BASE" <<'PY'
import base64, json, os, sys
output, repo, branch, repo_dir, drive_base = sys.argv[1:]
token = os.environ.get("GITHUB_TOKEN", "")
header = ""
if token:
    raw = base64.b64encode(("x-access-token:" + token).encode()).decode()
    header = "AUTHORIZATION: basic " + raw
payload = {"repo": repo, "branch": branch, "repo_dir": repo_dir,
           "drive_base": drive_base, "header": header,
           "output_dir": os.path.join(drive_base, "output-gradio-ui"),
           "log_dir": os.path.join(drive_base, "log-gradio-ui")}
source = r'''
import json, os, subprocess, sys
P = json.loads(__PAYLOAD__)
repo, branch, dest, header = P["repo"], P["branch"], P["repo_dir"], P["header"]
def git(args):
    env = os.environ.copy()
    if header:
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.extraheader"
        env["GIT_CONFIG_VALUE_0"] = header
    result = subprocess.run(["git", *args], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        lines = [line for line in result.stdout.splitlines() if "AUTHORIZATION" not in line.upper()]
        raise RuntimeError("Git gagal:\n" + "\n".join(lines[-30:]))
os.makedirs(os.path.dirname(dest), exist_ok=True)
if os.path.isdir(os.path.join(dest, ".git")):
    remote = subprocess.check_output(["git", "-C", dest, "remote", "get-url", "origin"], text=True).strip()
    if remote.rstrip("/") != repo.rstrip("/"):
        raise RuntimeError("Folder repository Colab menunjuk ke remote berbeda.")
    # py_compile and unittest create disposable Python bytecode caches inside
    # the checkout. Remove only those generated cache files before checking
    # for real local edits; never discard modified source or user data.
    import shutil
    for root, dirs, files in os.walk(dest):
        dirs[:] = [name for name in dirs if name != ".git"]
        if "__pycache__" in dirs:
            shutil.rmtree(os.path.join(root, "__pycache__"), ignore_errors=True)
            dirs.remove("__pycache__")
        for name in files:
            if name.endswith(".pyc"):
                try:
                    os.remove(os.path.join(root, name))
                except FileNotFoundError:
                    pass
    # Gradio creates its own TLS certificate/cache under .gradio at runtime.
    # Keep that directory intact and exclude it from the source-dirty check.
    dirty = subprocess.check_output(
        ["git", "-C", dest, "status", "--porcelain", "--untracked-files=all",
         "--", ".", ":(exclude).gradio/**"],
        text=True
    ).strip()
    if dirty:
        raise RuntimeError(
            "Ada perubahan lokal selain cache Python; tidak ada file yang dihapus. "
            "Periksa perubahan berikut sebelum sinkronisasi:\\n" + dirty
        )
    # A --single-branch clone may have only refs/remotes/origin/main.
    # Fetch an explicit refspec so origin/gradio-ui is created locally.
    git(["-C", dest, "fetch", "--prune", "origin",
         "+refs/heads/" + branch + ":refs/remotes/origin/" + branch])
    git(["-C", dest, "checkout", "-B", branch, "origin/" + branch])
    git(["-C", dest, "branch", "--set-upstream-to=origin/" + branch, branch])
    git(["-C", dest, "reset", "--hard", "origin/" + branch])
else:
    if os.path.exists(dest) and os.listdir(dest):
        raise RuntimeError("Folder clone sudah ada dan tidak kosong: " + dest)
    git(["clone", "--branch", branch, "--single-branch", repo, dest])
head = subprocess.check_output(["git", "-C", dest, "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
if head != branch:
    raise RuntimeError("Branch aktif salah: " + head + " (wajib " + branch + ")")
print("[OK] Repository siap pada branch " + branch, flush=True)
print("[INFO] Commit: " + subprocess.check_output(["git", "-C", dest, "rev-parse", "--short", "HEAD"], text=True).strip(), flush=True)
for name in ("source", "output", "profiles", "models", "log"):
    path = os.path.join(P["drive_base"], name)
    os.makedirs(path, exist_ok=True)
    print("[OK] Drive folder: " + path, flush=True)
app = os.path.join(dest, "gradio_app.py")
worker = os.path.join(dest, "anime_enhance.py")
queue_store = os.path.join(dest, "job_store.py")
if not os.path.isfile(app) or not os.path.isfile(worker) or not os.path.isfile(queue_store):
    raise RuntimeError("File aplikasi/worker/SQLite queue tidak ditemukan pada branch " + branch)
subprocess.run([sys.executable, "-m", "py_compile", app, worker, queue_store], check=True)
print("[OK] Sintaks Gradio dan worker valid.", flush=True)
tests = os.path.join(dest, "tests")
if os.path.isdir(tests):
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=dest, check=True
    )
    print("[OK] Unit tests worker lulus.", flush=True)
else:
    raise RuntimeError("Folder tests tidak ditemukan; aplikasi dibatalkan.")

import torch
if not torch.cuda.is_available():
    raise RuntimeError("Sesi Colab tidak memiliki CUDA GPU aktif. Buat ulang sesi dengan --gpu T4.")
gpu_name = torch.cuda.get_device_name(0)
print("[INFO] GPU terdeteksi: " + gpu_name, flush=True)
if "T4" not in gpu_name.upper():
    raise RuntimeError("Sesi ini bukan Tesla T4 (terdeteksi: " + gpu_name + "). Hentikan sesi lalu jalankan ulang agar dibuat T4.")

try:
    import gradio
    print("[OK] Gradio tersedia: " + gradio.__version__, flush=True)
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "gradio>=5,<6"], check=True)
os.environ.pop("GITHUB_TOKEN", None)
os.environ["ANIME_ENHANCE_OUTPUT_DIR"] = P["output_dir"]
os.environ["ANIME_ENHANCE_LOG_DIR"] = P["log_dir"]
os.environ["ANIME_ENHANCE_DB_PATH"] = "/content/anime-enhance-state/jobs.sqlite3"
os.environ["ANIME_ENHANCE_DB_BACKUP"] = os.path.join(P["log_dir"], "jobs.sqlite3")
print("[INFO] Output Gradio: " + P["output_dir"], flush=True)
print("[INFO] Log Gradio: " + P["log_dir"], flush=True)
print("[INFO] Menyiapkan Gradio sebagai proses mandiri agar tidak bergantung pada koneksi colab exec.", flush=True)
os.makedirs(P["output_dir"], exist_ok=True)
os.makedirs(P["log_dir"], exist_ok=True)
server_log = os.path.join(P["log_dir"], "gradio-server.log")
pid_file = os.path.join(P["log_dir"], "gradio-server.pid")
commit_file = os.path.join(P["log_dir"], "gradio-server.commit")
current_commit = subprocess.check_output(
    ["git", "-C", dest, "rev-parse", "--short", "HEAD"], text=True
).strip()
def show_access_info(wait_seconds=120):
    import re, time
    deadline = time.time() + wait_seconds
    shown = set()
    while time.time() < deadline:
        try:
            with open(server_log, encoding="utf-8", errors="replace") as stream:
                lines = stream.readlines()
        except OSError:
            lines = []
        for line in lines:
            clean = line.strip()
            if ("Login Gradio:" in clean or "LINK GRADIO:" in clean or
                    "public URL:" in clean or "Running on public URL:" in clean):
                if clean not in shown:
                    print("[GRADIO] " + clean, flush=True)
                    shown.add(clean)
        if any(re.search(r"https://[a-zA-Z0-9.-]+\.gradio\.live", line) for line in lines):
            return True
        time.sleep(2)
    print("[WARN] Link publik belum ditemukan di log. Cuplikan log terbaru:", flush=True)
    try:
        with open(server_log, encoding="utf-8", errors="replace") as stream:
            print("".join(stream.readlines()[-40:]), flush=True)
    except OSError:
        pass
    return False
def follow_server_log(server_pid):
    """Keep colab exec attached and stream new Gradio log lines to Termux."""
    import time
    print("[INFO] Mode standby aktif. Log Gradio ditampilkan langsung; tekan Ctrl+C untuk melepas terminal.", flush=True)
    try:
        with open(server_log, encoding="utf-8", errors="replace") as stream:
            stream.seek(0, os.SEEK_END)
            while True:
                line = stream.readline()
                if line:
                    print(line.rstrip("\n"), flush=True)
                    continue
                try:
                    os.kill(server_pid, 0)
                except OSError:
                    print("[WARN] Proses Gradio sudah berhenti.", flush=True)
                    break
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("[INFO] Terminal dilepas. Proses Gradio tetap berjalan di Colab.", flush=True)
# Reuse an unchanged server. Restart an old UI revision only while no job is active.
try:
    old_pid = int(open(pid_file, encoding="utf-8").read().strip())
    os.kill(old_pid, 0)
    cmdline = open("/proc/" + str(old_pid) + "/cmdline", "rb").read().decode("utf-8", "replace")
    if app in cmdline:
        try:
            running_commit = open(commit_file, encoding="utf-8").read().strip()
        except OSError:
            running_commit = ""
        if running_commit == current_commit:
            print("[OK] Gradio sudah berjalan pada commit " + current_commit + ". PID=" + str(old_pid), flush=True)
            print("[INFO] Log persisten: " + server_log, flush=True)
            show_access_info()
            follow_server_log(old_pid)
            raise SystemExit(0)
        active = False
        try:
            state_path = os.path.join(P["log_dir"], "gradio-job-state.json")
            state = json.load(open(state_path, encoding="utf-8"))
            status = str(state.get("status", "")).lower()
            active = any(marker in status for marker in (
                "memproses", "menyiapkan worker", "interpolasi rife",
                "finalisasi audio/video", "permintaan stop",
            ))
        except (OSError, ValueError, TypeError):
            pass
        try:
            import sqlite3
            db_path = os.environ.get("ANIME_ENHANCE_DB_PATH", "/content/anime-enhance-state/jobs.sqlite3")
            if os.path.isfile(db_path):
                with sqlite3.connect(db_path, timeout=5) as db:
                    active = active or db.execute(
                        "SELECT 1 FROM jobs WHERE status='running' LIMIT 1"
                    ).fetchone() is not None
        except sqlite3.Error:
            active = True
        if active:
            raise RuntimeError(
                "Versi UI baru tersedia (" + current_commit + "), tetapi job masih aktif. "
                "Server lama dipertahankan agar proses tidak terputus. Tunggu job selesai, lalu jalankan ulang controller."
            )
        print("[INFO] Memperbarui server Gradio dari commit " + (running_commit or "lama/tidak diketahui") + " ke " + current_commit, flush=True)
        os.kill(old_pid, 15)
        for attempt in range(20):
            try:
                os.kill(old_pid, 0)
            except OSError:
                break
            time.sleep(0.5)
        else:
            os.kill(old_pid, 9)
            time.sleep(1)
except (OSError, ValueError, ProcessLookupError):
    pass
with open(server_log, "a", encoding="utf-8", buffering=1) as server_stream:
    process = subprocess.Popen(
        [sys.executable, "-u", app], cwd=dest, env=os.environ.copy(),
        stdin=subprocess.DEVNULL, stdout=server_stream, stderr=subprocess.STDOUT,
        start_new_session=True, close_fds=True,
    )
temporary_pid = pid_file + ".tmp"
with open(temporary_pid, "w", encoding="utf-8") as stream:
    stream.write(str(process.pid))
os.replace(temporary_pid, pid_file)
import time
time.sleep(4)
if process.poll() is not None:
    with open(server_log, encoding="utf-8", errors="replace") as stream:
        tail = stream.readlines()[-60:]
    raise RuntimeError("Gradio gagal start (exit " + str(process.returncode) + "):\\n" + "".join(tail))
print("[OK] Gradio berjalan mandiri. PID=" + str(process.pid), flush=True)
with open(commit_file + ".tmp", "w", encoding="utf-8") as stream:
    stream.write(current_commit)
os.replace(commit_file + ".tmp", commit_file)
print("[INFO] Server commit: " + current_commit, flush=True)
print("[INFO] Server log: " + server_log, flush=True)
show_access_info()
follow_server_log(process.pid)
'''
source = source.replace("__PAYLOAD__", repr(json.dumps(payload)))
with open(output, "w", encoding="utf-8") as stream:
    stream.write(source)
PY
echo "[INFO] Menjalankan Gradio pada Colab (foreground, tanpa timeout)..."
echo "[INFO] Link publik dan password acak akan dicetak oleh aplikasi."
colab exec -s "$SESSION_NAME" -f "$BOOTSTRAP" --timeout 0
