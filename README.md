# Anime Video Enhancement (Google Colab)

Configurable anime-video enhancement pipeline controlled from Termux and executed on Google Colab. The `gradio-ui` branch contains the authenticated Gradio workflow; all changes for this interface stay on this branch and do not modify `main`. Google Drive uses `My Drive/colab-projects/video-enhance` with `source`, `output`, `log`, `profiles`, and `models` folders.

## Architecture

- **Termux controller**: `anime_enhance.sh` has no interactive menu. It checks/creates a T4 session, mounts Drive, clones/updates only `gradio-ui`, and launches Gradio as a detached Colab process. A local session marker prevents silently creating a second runtime if the CLI loses its session reference.
- **Gradio UI**: `gradio_app.py` creates a random username/password and a `share=True` link. The interface is organized into separate tabs (Beranda & Upload, Enhancement, Antrean, Profil), supports direct multi-video upload from a device into the persistent Drive `source` folder, Drive source selection, quality presets, advanced controls, profile load/save, five-second preview, a persistent SQLite queue, queue ordering/pause/retry/removal, Stop, progress, ETA, and live logs. When a source video is selected, output width, height, and fractional FPS are read from its metadata and become the defaults; changing a quality preset keeps those native dimensions/FPS. They can still be edited manually. Styling is mobile-first with responsive stacked controls, horizontally scrollable page navigation, and large touch targets for Android phones.
- **Colab worker**: `anime_enhance.py` uses `realesr-animevideov3` batched CUDA FP16 inference. Fast, direct-encode, FFmpeg minterpolate, and RIFE jobs use FFmpeg rawvideo pipes instead of extracting and writing thousands of PNG files.
- **GitHub source**: public clone or private clone with a fine-grained read-only token in local `.env`.
- **Google Drive**: source/output, logs, user profiles, Real-ESRGAN weights and RIFE model checkpoints persist across Colab resets. Pipe-based jobs avoid temporary PNG frame sequences; RIFE uses a temporary NVENC MP4 intermediate under `/content`.

## Browser refresh recovery

The current UI snapshot remains atomically persisted in `log-gradio-ui/gradio-job-state.json`. The authoritative queue database is SQLite at `/content/anime-enhance-state/jobs.sqlite3` on local Colab storage; SQLite's online backup API writes a consistent backup to `log-gradio-ui/jobs.sqlite3` on Google Drive. The live SQLite database is deliberately not opened directly from Drive. The Gradio server is launched as a detached Colab process, so losing the Termux `colab exec` connection does not directly own or terminate the server. The enhancement subprocess is owned by a background server thread rather than the browser's streaming connection, so refreshing the page does not stop the worker or block its output pipe. Server output, PID, job state, and logs are stored in the Gradio log folder on Drive.

When the page is opened again, the latest status, percentage, ETA, recent logs, and completed output are restored. A lightweight timer refreshes the view every three seconds. Refreshing the page does not submit a second enhancement job; Stop continues to control the active worker while the Colab runtime remains alive.

If the Termux CLI reports the remembered session as missing, the controller refuses to create another runtime automatically. Check the Colab runtime list first; only after confirming the old runtime is stopped may the local guard be removed with:
```bash
rm -f "$HOME/.cache/colab-video-enhance/anime-enhance-gradio.created"
``

**Important recovery boundary:** this protects the Gradio server from a lost Termux command connection and restores UI state after browser refresh. It does not keep a worker alive after Colab itself stops/resets. Queued jobs remain in SQLite and are picked up after the server restarts. A job that was actively processing when the runtime stopped is marked `interrupted`; Retry starts that video again from the beginning. The current FFmpeg raw-frame pipe is a single non-checkpointed processing pass; segment-level resume from the last completed segment/frame is not implemented. A partial output may exist, but must be validated before reuse.

## Feature status

Implementation and automated preflight tests are committed. The first full Colab execution and sample-based visual-quality audit still require a real Colab session; code presence is not proof of runtime success or image quality.

| Feature | Implementation | Runtime status |
|---|---|---|
| Termux controller, Colab session lifecycle and Drive mount check | Implemented | Needs first end-to-end run |
| SQLite job database with Drive online backups | Implemented; local DB is authoritative, Drive stores consistent backups | Needs Colab runtime verification |\n| Persistent job queue | Implemented; FIFO, reorder, pause-after-current, resume, remove queued item, retry failed/interrupted item | Needs UI/runtime verification |
| Private GitHub clone and fast-forward update | Implemented; token is not put in remote URL or Git config | Needs private-repo verification |
| Custom JSON config and named Drive profiles | Implemented; profile values override base config while job paths remain protected | Needs run verification |
| 1080p target and aspect-ratio preservation without crop | Implemented; letterbox/pillarbox when aspect ratios differ | Needs visual audit |
| `realesr-animevideov3` anime video upscaler | Compact SRVGG model, CUDA FP16 frame batches, adaptive batch reduction, Drive weight cache | Colab/Torch compatibility and T4 throughput need verification |
| Real-CUGAN ncnn-vulkan backend | Linux release bootstrap, persistent model bundle, batch frame processing, CPU (`gpu_id=-1`) or Vulkan GPU | Execution needs verification on the selected device |
| Anime4KCPP v3.2 image backend | CPU CLI built from source once and cached on Drive | Colab build/model availability needs verification |
| Denoise, edge-aware line enhancement, sharpening/detail and color controls | OpenCV frame filters | Visual tuning needed |
| 120 FPS optical-flow interpolation | FFmpeg `minterpolate` | Implemented; slower than neural interpolation |
| Neural RIFE interpolation | Source/model bootstrap, cached pretrained model, NumPy/PyTorch compatibility shim, audio/subtitle remux | Old upstream stack compatibility needs verification |
| Motion-compensated temporal denoise/consistency | Farneback optical flow with confidence-gated temporal blending | Needs motion/scene-cut quality audit |
| Audio/metadata/chapter preservation, optional subtitle remux, MP4/MKV/MOV output | FFmpeg with partial-file validation and atomic finalization | Codec/container matrix needs verification |
| Legacy Anime4K GLSL shader playback | Not part of this file-based enhancement worker; Anime4KCPP v3 CNN upscaling is implemented | Separate mpv/plugin workflow, not a pending video-worker feature |
| Learned temporal restoration network | Not included; motion-compensated temporal denoise/consistency is implemented | Optional advanced model outside the current feature scope |
| Automated preflight tests | 12 worker tests plus 5 SQLite queue tests, with `py_compile` before Gradio starts | Added; Colab execution pending |
| Full sample-based quality and performance audit | Not run | Pending |

## Quick start (Termux)

1. Install the `colab` CLI used by your existing workflow and Python 3.
2. Copy `.env.example` to `.env`. Fill `GITHUB_TOKEN` only if the repository is private.
3. Source videos can be copied into `My Drive/colab-projects/video-enhance/source` manually, or uploaded directly from the **Beranda & Upload** page. The upload control accepts multiple MP4, MKV, AVI, MOV, WEBM, and M4V files; uploads are copied into Drive so they remain available after a Colab runtime reset. The controller creates the workspace folders automatically.
4. Run `bash anime_enhance.sh`. The controller automatically checks/creates the separate `anime-enhance-gradio` T4 session, mounts Drive, and launches Gradio without stopping an existing `anime-enhance` session.
5. Open the printed share link and sign in with the random username/password printed in the Termux log. Upload one or more videos on **Beranda & Upload** (or choose existing videos in `source`), configure the job on **Enhancement**, and press **Tambahkan ke antrean**. Multiple videos can be queued; use the queue panel to reorder, pause/resume, remove pending jobs, or retry failed/interrupted jobs. Output and logs are saved under the Drive workspace.

For a private repository, use a fine-grained token restricted to this repository with **Contents: Read-only**. Keep `.env` private.

## Profiles

Choose a profile in the Gradio UI. Profiles are loaded from `My Drive/colab-projects/video-enhance/profiles` or the repository's `profiles/custom` folder. The UI can also save the current visible settings as a new Drive profile. A selected profile is merged first; explicit web controls are applied last and therefore cannot be silently overwritten by the profile. For example:

- `balanced` — Real-ESRGAN, restrained image filters, optical-flow interpolation.
- `rife_120fps` — Real-ESRGAN with neural RIFE 120 FPS interpolation.
- `realcugan_cpu` — Real-CUGAN CPU profile.
- `realcugan_vulkan` — Real-CUGAN Vulkan GPU profile.
- `anime4kcpp_rife` — Anime4KCPP v3.2 CNN upscaling with RIFE 120 FPS interpolation.

Profiles are ordinary editable JSON files. Bundled templates are loaded directly from the repository; a same-named JSON file in the Drive profile folder overrides the bundled template. Add or edit files in `DRIVE_PROFILE_DIR` for personal presets. Nested objects merge recursively. The active job's input path, output path, log directory, profile directory and model cache are protected from profile overrides.

## Main configuration

Edit `config/default.json` or create a profile. Key settings:

- `target.width / target.height`: output canvas. In the Gradio UI, initial values automatically match the selected source video's native width and height; edit them only when a different output size is intended.
- `target.preserve_aspect_ratio`: retain the entire source image; no crop.
- `upscale.backend`: `realesrgan`, `realcugan` or `anime4kcpp` (Anime4KCPP v3.2 CNN model, not the original GLSL shader chain).
- `upscale.model`: Gradio offers `realesr-animevideov3` (compact anime-video model, default) and `RealESRGAN_x4plus_anime_6B` (heavier anime image model). The selected value is persisted in saved profiles.
- When the output canvas exactly matches the source dimensions, the Gradio worker still runs `realesr-animevideov3` as a restoration pass and downsamples its internal super-resolved frame back to the native output size. It skips AI only when the source already fits a different, non-enlarging output canvas. The model is designed as a lighter/faster anime-video alternative to larger RRDB networks; actual speed and visual quality depend on source content, GPU, and settings and must be benchmarked on a sample.
- `upscale.scale`, `batch_size`, `half_precision`: AI scale and batched FP16 controls.
- `image.*_strength`: denoise, deblur-like unsharp masking, sharpening, detail recovery and line-art enhancement (0–1).
- `temporal.interpolation_backend`: `ffmpeg_minterpolate` or `rife`.
- `temporal.target_fps`: requested frame rate. Lower FPS is sampled before inference; higher FPS is generated only when interpolation is enabled. RIFE uses power-of-two neural interpolation internally, then resamples to the exact target FPS while preserving clip duration.
- `temporal.half_precision`: use FP16 RIFE inference on supported CUDA GPUs.
- `temporal.temporal_denoise_strength / temporal_consistency_strength`: confidence-gated motion-compensated temporal blending (0–1).
- `output.*`: container, video codec, CRF, preset, audio and subtitle handling.
- `processing.device`: Real-ESRGAN/RIFE `cuda` (default and required for the CUDA path), `auto` or `cpu`. The controller selects `cuda` automatically for Real-ESRGAN and RIFE. The worker prints the detected GPU/VRAM and stops before processing if CUDA was required but is unavailable; it will not silently fall back to slow CPU inference.

Notes: `deblur_strength` is a restrained unsharp-mask approximation, not a learned deblurring model. Temporal stabilization is optical-flow-guided blending, not a neural temporal restoration model; scene-cut and fast-motion behavior still needs quality auditing.

## GPU acceleration

- The Gradio presets use **realesr-animevideov3 CUDA FP16 batches** when AI upscaling is needed, optional **RIFE CUDA** for frame interpolation, and **NVIDIA NVENC** (`h264_nvenc` / `hevc_nvenc`) for video encoding.
- The worker checks that CUDA is available and that the required NVENC encoders exist before starting. It fails instead of silently substituting CPU inference or software video encoding.
- RIFE's intermediate video is also encoded with H.264 NVENC. The final output uses the selected H.264/H.265 NVENC encoder.
- Existing saved profiles can override defaults. Select no profile or update the profile to `interpolation_backend: "rife"` and `video_codec: "h264_nvenc"` / `"hevc_nvenc"` to use the accelerated path.
- **This is not yet a 100% GPU-only pipeline.** AI inference and NVENC encoding use the T4 GPU. Frame resize, optional OpenCV filters, temporal optical-flow stabilization, raw frame transfer, audio/subtitle handling and mux orchestration still include CPU/host work. All supported Gradio processing paths stream raw BGR frames through FFmpeg pipes; RIFE uses an NVENC intermediate pipe rather than PNG frame folders. Real-CUGAN uses Vulkan rather than CUDA, and Anime4KCPP remains CPU-only in this repository.
- Full GPU-only processing would require replacing the remaining OpenCV/NumPy CPU stages with CUDA/PyTorch kernels and validating GPU decode/transfer paths. Those stages are not represented as GPU-accelerated until implemented and tested on a real Colab T4.

`processing.device=cuda` remains mandatory for Real-ESRGAN/RIFE jobs. An existing Colab session is reused, so confirm it is attached to a T4 GPU. Runtime verification is still required; code configuration alone cannot prove that the current session has NVENC or that all kernels run on GPU.
## Model/runtime notes

- Real-ESRGAN installs its inference packages without replacing the Colab-provided Torch/torchvision stack. If the runtime's Torch stack is incompatible, the worker stops with an error rather than silently replacing CUDA packages.
- `realesr-animevideov3.pth` and RIFE checkpoints are cached under `DRIVE_MODEL_DIR`. The anime video model uses batched FP16 inference on CUDA; the batch size is adjustable in the web UI and is reduced automatically after a CUDA out-of-memory event.
- RIFE is based on the upstream ECCV2022-RIFE implementation and its published pretrained model archive. It is an older upstream codebase; compatibility with current Colab Python, NumPy and Torch still needs a real runtime check.
- Real-CUGAN uses its upstream Linux ncnn/Vulkan release. Real-CUGAN ncnn-vulkan requires a working Vulkan device and driver; configure `upscale.gpu_id` to the available Vulkan device index. Use `gpu_id=-1` for CPU or a non-negative Vulkan device index for GPU.
- Anime4KCPP v3.2 is built in CPU mode from source and its CLI directory is cached on Drive. Native upscaler executables are copied to local Colab storage before execution because Drive mounts are not reliable executable locations. Its default model is `acnet-legacy-gan`; model and processor are editable in JSON profiles. This is the CNN-based Anime4KCPP v3 line, not the older Anime4K GLSL shader pipeline.
- RIFE target FPS must be an integer. RIFE receives an intermediate video without audio; the worker remuxes original audio and optional subtitles afterward.
- If the source already meets/exceeds target FPS, interpolation is skipped.

## Security

- `.env` is ignored by Git and should have restrictive local permissions.
- The controller never prints the token value. The private-clone token is passed only as a temporary Git HTTP authorization header in the one-time Colab bootstrap, then the wrapper deletes itself before running the worker. The bootstrap performs `py_compile` and all 12 worker unit tests before launching the Gradio server.
- Use a dedicated read-only fine-grained token and revoke it if exposed.
- The Colab runtime and execution logs remain within the user's Google account.

## Licensing

The pipeline uses third-party model weights and tools. Review each upstream project's license and model terms before redistribution. Do not commit model weights, downloaded executables, generated videos, or private credentials to this repository.


### Parallel legacy and Gradio sessions

- The Gradio controller uses the dedicated Colab session name `anime-enhance-gradio`; it does not stop or reuse the existing `anime-enhance` session.
- Its Colab checkout is isolated at `/content/colab-video-enhance-gradio`.
- Both sessions read the shared Drive `source`, `models`, and `profiles` folders. Gradio writes separately to `output-gradio-ui` and `log-gradio-ui`, preventing output/log filename collisions with the legacy process.
- Run the legacy controller and Gradio controller in separate Termux shells if both need to remain attached in the foreground.
