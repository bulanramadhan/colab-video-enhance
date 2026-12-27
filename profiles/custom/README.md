# Custom profiles

The Termux controller asks for a profile name. Profiles are loaded from the Google Drive path configured by `DRIVE_PROFILE_DIR`.

Included editable examples:

- `balanced`: Real-ESRGAN with restrained image processing and FFmpeg optical-flow interpolation.
- `rife_120fps`: Real-ESRGAN plus neural RIFE interpolation to 120 FPS.
- `realcugan_cpu`: Real-CUGAN CPU mode (`gpu_id=-1`).\n- `realcugan_vulkan`: Real-CUGAN Vulkan GPU mode.
- `anime4kcpp_rife`: Anime4KCPP v3.2 CNN upscaling plus RIFE interpolation.

Enter the name without the `.json` extension. Leave the prompt empty to use `config/default.json` only. Copy or edit JSON files in the Drive profile directory; nested objects merge recursively over the base configuration.

The active job's input/output paths and Drive service paths are restored after profile merging, so a profile cannot accidentally redirect the current job's source, destination, logs, or persistent model cache. Every model, processor, scale, filter, FPS, and output setting remains editable.
