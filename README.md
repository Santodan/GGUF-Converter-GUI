# GGUF-Converter-GUI

I went ahead and created this user-friendly graphical interface designed to simplify the process of converting and quantizing AI models into the GGUF format.

This tool eliminates the need for manual command-line execution, providing a visual way to handle model paths, output settings, quantization levels and direct upload to hugginface.

This tool was designed to work in both Windows and Linux environments.

## Model Workshop: lightweight browser UI

**Start performs a mandatory dependency preflight** for the selected operations.
Missing or broken imports block processing with instructions. In Tools, use
**Check dependencies**, then **Install missing dependencies** to install/upgrade
only the required failing packages via the active Python's pip. Select your
formats/upload options before checking. Restart afterward so the app reloads
optional packages. CPU sd.cpp conversion requires no Python packages; FP8,
ConvRot and extraction need PyTorch/safetensors; City96 requires its conversion
packages; publishing requires huggingface_hub/tqdm. No GPU stack is configured
automatically. External sd-cli/City96 binaries and build prerequisites remain
separate checks. Package installation can be large and requires network access.

Tools also provides **Check huggingface_hub** (installed version versus PyPI)
and **Install update**. Installation uses the active Python's `-m pip`, may
upgrade required dependencies, and is blocked during other jobs. Apply a changed
Python interpreter first. Restart after installation to reload imports.
pip enforces release compatibility; failures appear in Activity. No package is
updated automatically by checking.

Hugging Face authentication uses an explicitly entered token first, then the
server's `HUGGING_FACE_HUB_TOKEN` environment variable, then `HF_TOKEN`.
Leave the token field blank to use the environment for uploads and repository/folder
discovery. Environment tokens are not sent to the browser. Restart the server after
changing its environment variables. Starting a job no longer asks for experimental
ConvRot or upload confirmation; the unchecked-Keep cleanup warning remains.

**Tools & updates → Python environment** displays the running Python and lets
you browse/select a Windows `python.exe` or Linux/RunPod Python executable
(including virtual-environment `bin/python`). **Check Python** verifies that it
runs; it does not install dependencies. **Restart app / apply Python** reloads
the app and all helpers under that interpreter after updates or environment
changes. Restarts are blocked during conversions/updates. The same port, bind
address and access token are retained, and the browser reconnects automatically.
Logs/task history are cleared; browser-saved selections remain. Install optional
conversion packages in the chosen environment beforehand. If the new process
cannot start, check the server terminal and relaunch manually.

The default launcher now opens **Model Workshop**: a responsive, dark/light
browser interface with source browsing, precision presets, per-model routing,
Hugging Face publishing, selected-tool updates and live task/log views.
All CSS and JavaScript ship locally; no CDN, Node.js, web framework, desktop
display or Tkinter is needed for browser mode. The server uses Python's standard
library and reuses the existing conversion engine.

### Favorite selections and progress

#### FP8 containers and experimental INT8 / INT4 ConvRot

Format rows explicitly label **GGUF** versus **safetensors**. F8_E4M3 GGUF and
the existing FP8_E4M3FN safetensors share a floating-point precision family,
but use different containers and tensor-selection policies—not interchangeable files.

**INT8_CONVROT** and **INT4_CONVROT** are separate, experimental safetensors
exporters. They run on **CPU** with `torch` and `safetensors`; no ROCm, CUDA,
ComfyUI, Triton or SciPy installation is needed for export. The UI itself
still has no additional dependencies. They work independently of the selected
GGUF backend and upload to the **Safetensors repository** with the existing
per-model routing and Keep controls.

Use original BF16/F16/F32 safetensors, not GGUF, FP8, or already-scaled/quantized
checkpoints. The exporter preserves tensor names and source metadata, applies
regular H256 rotation to recognized common linear weights with compatible input
widths, and stores F32 per-output-row scales plus U8 `comfy_quant` JSON.
INT8 uses `int8_tensorwise`; INT4 uses `convrot_w4a4` with two signed nibbles per
byte (even input column in the low nibble). Biases, embeddings, conditioning,
known text/VAE components and unrecognized/incompatible matrices stay unchanged.
This conservative policy is **not identical** to the custom node's model-aware
module selection, and does not guarantee every model is supported.

Outputs are `<model>-INT8_CONVROT.safetensors` and
`<model>-INT4_CONVROT.safetensors`. Existing files are not overwritten.
RAM must accommodate the output checkpoint plus tensor conversion temporaries;
no GPU VRAM is used. Cancelling via the UI removes a partial new output.

Load using a matching ConvRot-aware loader. Native ComfyUI INT8 support and
custom-node INT4 support are not interchangeable promises: verify your installed
loader version. sd.cpp documents both schemas, but upstream-GGML builds reject
them. No full-model inference or image-quality validation has been performed for
this new exporter; use it experimentally and compare against your original model.

For large matrices, INT8 weights plus one F32 scale per output row approach
8 bits/weight, versus Q8_0's 8.5 bits/weight. This can save roughly 6% on the
quantized matrices, not necessarily on the entire model. Speed depends on runtime,
GPU/kernel support, activation quantization and rotation overhead; neither equal
quality nor equal/faster inference is guaranteed. INT4 can lose substantially more quality.

References: [sd.cpp checkpoint contract](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/int8_convrot.md),
[patientx node](https://github.com/patientx/ComfyUI-INT8-Fast-ROCM)
(format investigation pinned to `6b28bf637782d25225a88e316d864a8f551be000`).

The stable-diffusion.cpp backend offers these GGUF export types (checked against
CPU build `da1c031`):

- Floating point: F32, F16, BF16.
- Standard/K quants: Q1_0, Q2_0, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K,
  Q5_0, Q5_1, Q5_K, Q6_K, Q8_0.
- IQ: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS.
- Additional formats: TQ1_0, TQ2_0, MXFP4, NVFP4, F8_E4M3.

These are real GGUF output choices, including the native F8_E4M3 format; the
separate FP8 safetensors tools remain unchanged and require PyTorch.
Internal Q8_1/Q8_K, integer/F64 types and F8_E5M2 failed conversion in this
build, so they are not offered as working exports. City96 mixed K presets remain
exclusive to City96; IQ names ending in `_S` or `_M` are not mixed K presets.
Newer/older binaries and downstream model loaders may support different formats.
Low-bit IQ/ternary formats can severely affect quality; a successful export is
not an inference-quality guarantee. Small/sensitive or block-incompatible tensors
can retain floating-point precision according to sd.cpp's own conversion rules.

Under **Formats & precision**, name the current selection and click **Save selection**.
Favorites remember the backend and every Create / Upload / Keep checkbox, and are saved
in this browser. Click a favorite to restore it; **×** removes it.

**Activity** shows all selected tasks for every model from the start: waiting/skipped
in grey, running in blue, completed/uploaded in green, errors in red, and cancellation
in amber. Progress survives browser refreshes while the server is running.
Console-style carriage returns and common ANSI cursor/erase controls update output
in place rather than adding a line per progress refresh. This is a lightweight
plain-text console view, not a full terminal emulator.

When processing ends, a prominent dialog and persistent Activity banner distinguish
completion, completion with task errors, and cancellation.

### Windows

The same launcher works on Windows and Linux: `python start.py` (or
`python3 start.py` where Python is named `python3`). It automatically uses a local
`.venv`, `venv` or `env`, otherwise the Python interpreter used to start it.
All server options pass through unchanged, for example on RunPod:

```bash
python3 start.py --host 0.0.0.0 --port 7860 --no-browser
```

Run `start_web.bat`, or activate your preferred environment and run:

```powershell
python web_ui.py
```

The browser opens automatically. `start_gui.bat` keeps its Python-environment
selection and now launches the browser UI too. Leave the terminal running.

### Linux / RunPod

```bash
python3 web_ui.py --host 0.0.0.0 --port 7860 --no-browser
# Or: sh start_web.sh --host 0.0.0.0 --port 7860 --no-browser
```

Expose **HTTP port 7860** in your RunPod configuration. Open the pod's HTTPS proxy
URL and append `/#token=YOUR_TOKEN`, using the token printed by the server.
For example: `https://YOUR-POD-7860.proxy.runpod.net/#token=YOUR_TOKEN`.
For an SSH tunnel, keep the default localhost binding and forward port 7860.

**Keep this link private.** It grants access to the server's model paths,
executables and tool installation. Localhost is the default; do not expose this
single-user server directly on the public internet over unencrypted HTTP.
Use HTTPS proxying or SSH forwarding. Set `GGUF_UI_TOKEN` to choose a persistent
access token; otherwise a new random token is generated at each startup.
This is a trusted single-user interface, not a multi-user hosted service.

Browse and output paths refer to the **server filesystem** (`/workspace/...` on a
pod), not the browser computer. The UI does not upload multi-gigabyte source
models through the browser. Download/place them on the pod first.
The file picker provides Windows drive shortcuts (Linux root/mount shortcuts)
and favorite folders saved in your browser. Global and per-model output paths
both have Browse controls. Custom per-model repositories live in **Publish &
cleanup**, not in model output settings.

Entering a Hugging Face token triggers a read-only lookup of your identity and
owned model repositories, including private repositories accessible to that
token. **Load my repositories** retries the lookup or uses the server's
`HF_TOKEN`. Repository fields offer the results as suggestions and still accept
manually typed names (including organization repositories). The lookup is
limited to 1000 model repositories and never creates repositories or uploads
files. Unsupported backend presets are hidden; **Clear all** resets Create,
Upload and Keep together.

### Dependencies and workflow

- **sd.cpp GGUF conversion:** no additional Python packages are required by the
  UI or this conversion path. Select its existing executable in **Tools**, or
  check/install the latest CPU release there. Supported architectures still
  depend on the chosen converter and inference loader.
- **Extraction / FP8:** install `torch` and `safetensors` in the server's Python
  environment. Use the appropriate PyTorch build for your machine.
- **Publishing:** install `huggingface_hub` and `tqdm`. Enter a token for the
  session, or set `HF_TOKEN` on the server. Tokens are not saved in browser
  preferences. Confirm publishing before each job.
- **City96:** retains the existing helpers, Python dependencies and separately
  built `llama-quantize`. Its legacy desktop setup remains available through
  `python gui_run_conversion.py` (requires Tk/display).

Choose **Models & output → Formats & precision → Publish & cleanup**, then start.
The browser can be closed and reopened while a job runs; the server must remain
running. One operation runs at a time. Stop requests are best-effort while native
or in-process tensor work completes. Status/log history is bounded in memory;
subprocess output also goes to `web-conversion.log`.

Non-secret preferences are saved in that browser only. Select an executable path
appropriate to each server; a saved Windows path cannot be used on Linux.
Keep is enabled by default for all formats; disabling it permits cleanup of
matching outputs used by the job, including pre-existing outputs. Original
source files are protected from cleanup. Files are saved directly as
`<selected-output-folder>/<model-name>-<precision>.gguf`; existing sd.cpp outputs
are not silently overwritten.

The screenshot and desktop setup instructions below describe the legacy UI.

All the scripts were based, or are coming from, https://github.com/city96/ComfyUI-GGUF/tree/main/tools and https://github.com/Kickbub/Dequant-FP8-ComfyUI/blob/main/dequantize_fp8v2.py

## 🚀 Features
- **No CLI Required**: Fully graphical interface for all conversion steps.
- **HuggingFace Integration**: Easily select downloaded models from your local storage.
- **Custom Quantization**: Support for all standard GGUF quantization types (e.g., Q4_K_M, Q8_0, Q5_K_S, etc.).
- **Output Management**: Custom output naming and directory selection.
- **Progress Tracking**: Real-time console/status output within the GUI to monitor the conversion process.[1]

<img width="1602" height="982" alt="image" src="https://github.com/user-attachments/assets/cd85d97d-f2f8-462f-8d31-f40ff2bdeb59" />


## 🛠️ Prerequisites
- **Python 3.10+**
- **Libraries**:
  - safetensors
  - huggingface_hub
  - tqdm
  - sentencepiece
  - numpy
  - gguf
  - prompt_toolkit
  - requests
 
## 📦 Installation
  1. Download `gui_run_conversion.py` from the main folder
  3. Open a command line console
      - For Windows, you will need to run the following commands first:
      ```
      set PYTHONUTF8=1
      chcp 65001
      ```
  2. Run `gui_run_conversion.py`

The script should download all the dependencies and compile `llama-quantize` in both Windows and Linux
   
### Optional
- **Hugginface Token**
  In case you want to autmatically gather the Hugginface token from the OS, you can set the variable `HUGGING_FACE_HUB_TOKEN` that the code will automatically gather it
- If you want to use an existing python environmnet, you will need to activate that environmnet before running the `gui_run_conversion.py`

# Utils

## GGUF conversion backends

Choose **stable-diffusion.cpp** (default) or **City96** in the GUI.
For sd.cpp, extract its Windows/Linux release with its accompanying libraries,
then browse to `sd-cli.exe` / `sd-cli`. A sibling `stable-diffusion.cpp` folder is
detected by default. No llama.cpp quantizer build is needed for this backend.

sd.cpp converts directly from the source, without the City96 dequantization or
5D repair steps. Select `Q3_K`, `Q4_K`, or `Q5_K` for its base K-quants;
the `_S`/`_M`/`_L` mixed presets remain City96-only. Both backends offer
`Q2_K`, `Q4_0`, `Q5_0`, `Q6_K`, `Q8_0`, `F16`, and `BF16` selections.
sd.cpp performs actual F16/BF16 conversion; the legacy City96 floating-point
path retains its existing intermediate-copy behavior.

Backend and executable path are saved with settings. Component extraction,
FP8 generation, Hugging Face destinations and upload/cleanup selections are
unchanged. Extraction still depends on the checkpoint containing the components
and on the extraction script supporting their names. Model/loader compatibility
must be checked separately; no backend supports every architecture.

Use **Download / install sd.cpp** to install the latest official CPU release,
including its libraries. The updater verifies GitHub's SHA256 asset digest and
installs into a new `tools/stable-diffusion.cpp/cpu-*` directory, leaving existing
installations untouched. The selected executable path is then saved.
Automatic binary selection supports Windows x64 and Linux x64; Linux users must
check the release's distribution/runtime requirements. Other platforms can use Browse.

**Check for updates** checks only the selected GGUF backend (sd.cpp releases or
City96 conversion helpers), plus extraction when MODEL/VAE/CLIP generation is
selected and the uploader when uploading is enabled. **Download / install sd.cpp**
checks only the sd.cpp release. Installation always
requires confirmation. Different helper contents may indicate local edits rather
than a newer upstream version; replaced helpers are backed up in a unique
`helpers-backup-*` folder. Restart after helper updates. Updating `lcpp.patch`
does not rebuild the City96 quantizer; that remains a separate operation.
Manually extracted sd.cpp installations have an unknown version until installed
through this manager. Release checks require GitHub access and may be rate-limited.

In the `Utils` folder there are some scripts that I used to help me in my curse to this point, they aren't needed, but they are there in case it is useful.
If you want to run the tool in RunPod, you can follow the steps in the [RunPod-Guideline](Utils/RunPod-Guideline.md)

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.
