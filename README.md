# GGUF-Converter-GUI

I went ahead and created this user-friendly graphical interface designed to simplify the process of converting and quantizing AI models into the GGUF format.

This tool eliminates the need for manual command-line execution, providing a visual way to handle model paths, output settings, quantization levels and direct upload to hugginface.

This tool was designed to work in both Windows and Linux environments.

## Model Workshop: lightweight browser UI

The default launcher now opens **Model Workshop**: a responsive, dark/light
browser interface with source browsing, precision presets, per-model routing,
Hugging Face publishing, selected-tool updates and live task/log views.
All CSS and JavaScript ship locally; no CDN, Node.js, web framework, desktop
display or Tkinter is needed for browser mode. The server uses Python's standard
library and reuses the existing conversion engine.

### Favorite selections and progress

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
