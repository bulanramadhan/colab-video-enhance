# Anime Video Enhancement (Google Colab)

Customizable anime-video enhancement pipeline controlled from Termux and executed on Google Colab. Google Drive stores source videos, outputs, profiles, and logs.

## Architecture

- **Termux controller**: anime_enhance.sh follows the proven colab status / colab new / colab drivemount / colab exec --timeout 0 workflow.
- **Colab worker**: anime_enhance.py performs validation, GPU inspection, frame extraction, AI upscaling, frame assembly, and audio remuxing.
- **GitHub source**: this repository is cloned or fast-forward updated on the Colab runtime. Public repositories need no token; private repositories use a fine-grained read-only token supplied through local .env.
- **Google Drive**: source and output files remain on Drive; temporary frames are stored under /content to reduce Drive I/O.

## Current implementation status\n\nCode is committed, but no Colab end-to-end run has been performed yet. 'Implemented' means code is present, not runtime-verified.

| Area | Status |
|---|---|
| Termux controller and Colab session lifecycle | Implemented |
| Drive mount detection and verification | Implemented |
| .env configuration and private Git clone | Implemented |
| Safe repository update (clean worktree, fast-forward only) | Implemented |
| Custom JSON settings and profiles | Implemented |
| Input video probing and validation | Implemented |
| FFmpeg frame extraction / audio preservation / output mux | Implemented |\n| Configurable deblur, denoise, sharpening, line-art and color adjustments | Implemented (OpenCV filters) |\n| Motion-compensated interpolation to custom FPS (including 120 FPS) | Implemented via FFmpeg minterpolate (optical flow, not neural AI) |
| AI model backend integration | Scaffolded; backend selection is explicit and must be installed/verified |
| Real-CUGAN and Anime4K backends | Pending integration |\n| Real-ESRGAN runtime dependency installation and Colab compatibility | Pending verification |
| Neural RIFE interpolation and temporal consistency/denoise | Pending |
| End-to-end quality audit on representative anime samples | Pending |

Do not interpret a successful FFmpeg encode as proof that AI enhancement was applied. The worker reports the selected backend and fails when a requested AI backend is unavailable.

## Quick start (Termux)

1. Install the colab CLI used by your existing workflow and Python 3.
2. Copy .env.example to .env and edit the values.
3. Put videos in the configured Drive input folder.
4. Run bash anime_enhance.sh and follow the prompts.

Keep .env private. For a private repository, create a fine-grained GitHub token restricted to this repository with Contents: Read-only permission.

## Custom configuration

Edit config/default.json or create a JSON profile under profiles/custom/. All image, upscale, temporal, output, and processing parameters are explicit. The CLI accepts --config and --profile; profile values override the default config recursively.

The default output target is 1080p, 120 FPS, original aspect ratio (no crop), natural color, strong-but-configurable sharpening, denoise, deblur, and detail recovery. These are defaults only; every value is editable.

## Security notes

- .env is ignored by Git and should have restrictive local permissions.
- The controller never prints token values.
- The private-clone token is passed only to the one-time Colab bootstrap wrapper, used as a temporary Git HTTP authorization header, then removed from the worker process environment. It is not written into the remote URL or Git config.
- Use a dedicated read-only fine-grained token. Revoke it if it is exposed.
- The Colab runtime and its execution logs are still within the user's Google account; do not use a token with write/admin permissions.

## Limitations

The first foundation milestone establishes the repeatable controller, secure source bootstrap, configuration contract, and media pipeline. Runtime compatibility, dependency installation, VRAM behavior, and output quality still require a Colab run. AI model weights/backends are separate dependencies and are not silently substituted. The current 120 FPS path uses FFmpeg motion-compensated optical-flow interpolation, not a neural RIFE model. Neural interpolation and temporal consistency remain a later milestone. Real-ESRGAN inference requires its Python dependencies and compatible Colab runtime; this integration still needs a full runtime test.
