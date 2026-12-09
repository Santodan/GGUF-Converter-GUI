# Archived scripts

These files are retained for reference, **not used by Model Workshop**. They have
not been updated or validated for the current browser workflow. Moving them here
does not make their assumptions safe or current; do not run them as setup steps.

| Archived file | Why archived / current alternative |
|---|---|
| `Utils/RunPod_StartUp.sh` | Old root-level apt/pip + XFCE/VNC setup, process killing, fixed VNC password and single-file downloads. Use [`docs/RunPod.md`](../docs/RunPod.md): the current browser UI needs no desktop. |
| `Utils/RunPod-Guideline.md` | Historical instructions for the VNC script above, including old paths/URLs. Replaced by the current RunPod guide. |
| `Utils/extract_models.py` | Interactive SD1/SDXL-only extraction workflow. The app uses root-level `extract_components.py`. |
| `Utils/upload_to_hf.py` | Older uploader using `hf-transfer`, `psutil` and interactive prompts. The app uses root-level `upload_to_hf.py`; do not swap them. |
| `Utils/prepare_model.py` | Manual UNet prefix/5D flattening experiment with model-specific assumptions. sd.cpp converts original inputs directly; City96 has its own managed 5D helpers. |
| `Utils/remove_scalars.py` | Brute-force GGUF rewrite that intentionally discards most metadata. Not a general-purpose repair step. |
| `Utils/fix_lines_ending.py` | One-off patch line-ending fixer referencing historical patch files in the current directory. Not part of installation or conversion. |
| `start_gui.bat` | Historical launcher with an owner-specific `E:\...` ComfyUI environment path. The root-level compatibility launcher now uses `start_web.bat`; prefer `start.py`. |

Archive contents are preserved rather than rewritten. Their relative paths and
network download URLs may no longer work from this directory. Nothing in the
active app imports or invokes this archive. There is intentionally no shared
dependency installation for these scripts.

The root `gui_run_conversion.py` is **not deprecated**: it remains the browser's
shared conversion engine and optional Tk desktop / City96 build entry point.
Root conversion, extraction, updater, publishing and test files also remain active.
