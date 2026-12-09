# GGUF-Converter-GUI · Model Workshop

A lightweight browser workspace for converting image/video model weights,
extracting checkpoint components and publishing results to Hugging Face.
Runs on **Windows, Linux and headless RunPod pods**.

The UI uses Python's standard library and local HTML/CSS/JavaScript: **no web
framework, Node.js, CDN, Tk or desktop session is required**. Conversion packages
are installed only for the operations you choose.

## Screenshots

Screenshots of the current UI with illustrative paths, repositories and task
results—not a record of a real conversion or upload. No credentials are shown.

### Models and output
![Models and output: source queue, output folder and browsing controls](docs/screenshots/models.png)

### Formats and favorite selections
![Formats: backend selection, saved presets and Create/Upload/Keep controls](docs/screenshots/formats.png)

<details>
<summary>Publishing, environment management and live progress</summary>

**Publish & cleanup** — shared/per-model destinations, repository and folder pickers.
![Publishing settings and cleanup options](docs/screenshots/publish.png)

**Tools & updates** — Python selection, dependency installation and converter updates.
![Python environment, dependencies and tool updates](docs/screenshots/tools.png)

**Activity** — task grid, distinct completed/uploaded colors and console-style output.
![Illustrative task statuses and process output](docs/screenshots/activity.png)

</details>

## Quick start

Install **Python 3.10+**, then clone or download/extract the **complete repository**.
Downloading only `gui_run_conversion.py` is no longer sufficient for browser mode.

```bash
git clone https://github.com/Santodan/GGUF-Converter-GUI.git
cd GGUF-Converter-GUI
python start.py
```

On Linux, use `python3` if that is your Python command. The same `start.py`
works on both systems and prefers a local `.venv`, `venv` or `env` when present.
The browser opens automatically; leave the server terminal running.

Alternative launchers: `start_web.bat` on Windows or `sh start_web.sh` on Linux.
`start_gui.bat` is a compatibility shortcut to the Windows browser launcher.
To explicitly choose an interpreter, run `/path/to/python web_ui.py`.

### Linux / RunPod without a desktop

```bash
python3 start.py --host 0.0.0.0 --port 7860 --no-browser
```

Expose **HTTP port 7860** and open the pod's HTTPS proxy URL with the private token
printed in the terminal:

```text
https://YOUR-POD-7860.proxy.runpod.net/#token=YOUR_TOKEN
```

See the [RunPod setup guide](docs/RunPod.md). **No VNC/noVNC setup is needed.**
Paths and executables always refer to the **server**, not the browser computer.

> **Security:** keep the access link private. It grants access to server files
> and tool installation. This is a trusted single-user app, not a multi-user
> hosted service. Localhost is the default; use an HTTPS proxy or SSH tunnel for
> remote access, not public unencrypted HTTP. Set `GGUF_UI_TOKEN` before launch
> for a persistent token, otherwise one is generated at startup.

## Your first conversion

1. **Models & output:** browse/add local models and choose an output folder.
   The picker has Windows drives/Linux mount shortcuts and browser-local favorite
   folders. Use one output folder, a folder per model, or custom per-model paths.
2. **Formats & precision:** choose a backend and the formats to create.
   `Q6_K` and `Q8_0` are available as quick selections. **Create** also selects
   **Upload** and **Keep**, but nothing uploads unless publishing is enabled.
3. **Tools & updates:** select or check/install the converter. Check dependencies
   for your selected workflow, install missing packages, and restart if needed.
4. Optionally configure **Publish & cleanup**, then **Start processing**.
5. **Activity:** follow the task grid and output; a completion dialog/banner
   reports success, task errors or cancellation.

Files use the model name plus precision, for example
`<output-folder>/<model>-Q6_K.gguf`. sd.cpp and ConvRot exports do not silently
overwrite existing output files. Extraction can only save components actually
present in the source checkpoint and recognized by its helper.

### Favorites, progress and cleanup

- **Save selection** stores a named backend + all Create/Upload/Keep choices in
  this browser. Click to restore; **×** removes it. **Clear all** resets all three
  columns. Unsupported backend formats are hidden.
- The task grid is populated from the start: grey waiting/skipped, blue running,
  **dark green completed**, **lime green uploaded**, red errors, amber cancelled.
  Task state survives browser refreshes while the server is alive.
- Process output handles carriage returns and common ANSI cursor/erase controls,
  updating progress lines in place. It is not a full terminal emulator.
- Keep is enabled by default. Unchecking it permits cleanup of matching outputs
  used by the job, **including pre-existing matching files**. Start warns about
  selected formats missing Keep. Original inputs are protected from cleanup.
- Close/reopen the browser without stopping a job; the server must stay running.
  Stop is best-effort. History is bounded in memory, and subprocess output is
  also written to `web-conversion.log`. Restart clears transient task/log history.
- Nonsecret selections and favorites stay in browser storage, not a shared
  project settings file. A saved Windows executable path will not work on Linux.

## Conversion backends and formats

### stable-diffusion.cpp — default

Uses [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
directly on the original input. No City96 dequantization/5D repair pass or
`llama-quantize` build is needed. For conversion-only work, use the **CPU build**:
CUDA, ROCm and Vulkan are not required.

Select an existing `sd-cli.exe` / `sd-cli` with its accompanying libraries, or
check/install the official CPU release in Tools. Automatic downloads support
Windows x64 and Linux x64; Linux runtime/distribution requirements still apply.
Other platforms/architectures require a suitable manual build.

Available GGUF types, checked with CPU build `da1c031`:

| Family | Choices |
|---|---|
| Floating point | F32, F16, BF16 |
| Standard / K | Q1_0, Q2_0, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0 |
| IQ | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| Additional | TQ1_0, TQ2_0, MXFP4, NVFP4, F8_E4M3 |

Internal Q8_1/Q8_K, integer/F64 types and F8_E5M2 failed actual small-tensor export
in that build, so are not offered as working exports. Newer binaries may differ.
Small/sensitive or block-incompatible tensors may remain floating point.
Low-bit formats can substantially affect quality.

### City96 — retained alternative

Uses the City96-derived Python converter, patched llama.cpp quantizer and optional
5D repair helpers. Mixed K presets such as `Q4_K_M` remain **City96-only**;
native IQ names ending `_S`/`_M` are not mixed K presets. sd.cpp performs actual
F16/BF16 conversion; the legacy City96 floating-point path retains its existing
intermediate-copy behavior.

City96 needs its Python packages, downloaded helpers and separate native
quantizer build. The optional desktop setup/build entry point remains
`python gui_run_conversion.py` and requires Tk/display plus native build tools
(Git, CMake and a suitable C++ toolchain). Updating `lcpp.patch` does **not** rebuild
the binary. Do not select City96 as a workaround for an unsupported architecture.

**Neither backend supports every model.** Successful export is not proof of
inference compatibility or quality; check the target loader, model architecture,
tensor naming and chosen quantization separately.

### FP8 safetensors versus F8 GGUF

The existing Python FP8 exporters offer E4M3FN/E5M2 variants, including “All”
variants. Their `.safetensors` outputs and sd.cpp's **F8_E4M3 `.gguf`** share a
precision family but have different containers and tensor-selection policies.
They are not interchangeable. Choose the file type supported by your loader.

### Experimental INT8 / INT4 ConvRot safetensors

**INT8_CONVROT** and **INT4_CONVROT** are backend-independent, CPU exporters using
`torch` and `safetensors`—no ROCm, CUDA, ComfyUI, Triton or SciPy required for
export. They upload to the safetensors destination.

- Use original BF16/F16/F32 safetensors, not GGUF/FP8/already-scaled checkpoints.
- Recognized compatible linear weights use regular H256 rotation, F32 row scales
  and U8 `comfy_quant` JSON. INT8 uses `int8_tensorwise`; INT4 uses
  `convrot_w4a4`, packing two signed nibbles per byte (even column in low nibble).
- Tensor names/source metadata are preserved. Sensitive, embedding, known
  text/VAE and unrecognized/incompatible weights stay unchanged. This policy
  is **not identical** to a custom node's model-specific module selection.
- Outputs: `<model>-INT8_CONVROT.safetensors` / `INT4_CONVROT.safetensors`.
  Existing files are refused; UI cancellation removes partial new output.
  RAM must accommodate the output checkpoint plus conversion temporaries.
- Use a matching ConvRot-aware runtime. ComfyUI INT8/custom-node INT4 support
  depends on installed versions; sd.cpp upstream-GGML builds reject these schemas.
  **Full-model inference/image quality has not been validated for this exporter.**
- INT8 matrix storage approaches 8 bits/weight versus Q8_0's 8.5, roughly 6%
  savings on quantized matrices—not necessarily the whole file. Speed depends on
  kernels, hardware and rotation overhead. INT4 can lose substantially more quality.

References: [sd.cpp ConvRot contract](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/int8_convrot.md),
[patientx custom node](https://github.com/patientx/ComfyUI-INT8-Fast-ROCM)
(format investigation pinned to `6b28bf637782d25225a88e316d864a8f551be000`).

## Hugging Face publishing

Authentication precedence: session token → server `HUGGING_FACE_HUB_TOKEN` →
`HF_TOKEN`. Leave the field blank for environment authentication. Tokens are not
saved in browser preferences; environment token values are never sent to the
browser. Restart the server after changing environment variables.

**Load my repositories** performs a read-only identity/owned model-repository
lookup (up to 1000). Choose a destination from the dropdown or type an
`owner/repo-name`, including organization repositories. Folder dropdowns load
existing folders; type a new path when needed. Shared destinations can be
overridden per model under **Publish & cleanup**.

GGUF files use the GGUF repository; FP8/ConvRot safetensors use the safetensors
repository. Select Upload on the desired formats and enable publishing.
There is no extra upload confirmation when starting.

The current uploader delegates to **`hf upload`**, which can create a missing
repository when your token has permission. Repository discovery does not create
anything. **Create private repositories beforehand**: the GUI does not request
private creation explicitly. Review your destinations and permissions before
starting.

## Python, dependencies and updates

**Tools & updates → Python environment** displays the running Python path/version.
Browse to Windows `python.exe` or a Linux/venv `bin/python`, use **Check Python**,
then **Restart app / apply Python**. All helpers use the applied environment.
Restart preserves bind address, port and access token; the browser reconnects.
If the interpreter cannot launch, check the terminal and relaunch manually.

Start **always preflights selected-operation imports** and blocks missing/broken
dependencies. Use **Check dependencies → Install missing dependencies**, then
restart to reload optional modules:

| Selected operation | Required Python packages |
|---|---|
| Browser + CPU sd.cpp GGUF conversion | None beyond Python's standard library |
| Extraction / Python FP8 / ConvRot | `torch`, `safetensors` |
| City96 GGUF generation | `torch`, `safetensors`, `numpy`, `gguf`, `tqdm`, `sentencepiece` |
| Publishing | `huggingface_hub`, `tqdm` |

Installation runs pip in the **active Python**, only for missing/broken required
packages. Large PyTorch downloads/RAM requirements and network access may apply.
It does not configure a GPU stack or install external C++ tools. If you need a
specific PyTorch GPU build, follow its platform installation instructions.
`requirements.txt` is an optional broad conversion environment, **not** a
mandatory browser installation step.

- **Check huggingface_hub / Install update:** compares the active environment's
  installed version with PyPI and installs the checked version after confirmation.
  pip enforces compatibility and may update dependencies.
- **Check for updates:** checks the selected backend plus extraction when selected
  and the uploader when publishing is enabled. sd.cpp release downloads include
  supporting libraries, verify GitHub SHA256 and install to a new
  `tools/stable-diffusion.cpp/cpu-*` directory.
- Helper replacements are backed up in `helpers-backup-*`; local differences may
  be local edits rather than newer upstream changes. Restart afterward.
  GitHub release checks can be rate-limited; unmanaged binaries may show an
  unknown version.
- Checking never silently installs updates. Updates/restart are blocked during
  active processing. The selected-tool updater does **not** update this entire
  app checkout; update application code separately after stopping jobs.

## Repository layout and legacy files

| Location | Role |
|---|---|
| `start.py`, `start_web.*`, `start_gui.bat` | Current cross-platform/browser launch entry points |
| `web_ui.py`, `web/` | Standard-library server and local frontend |
| `gui_run_conversion.py` | **Active shared engine** plus optional Tk desktop / City96 build setup |
| `convrot_export.py`, `tool_updates.py` | Active exporter and selected-tool installer |
| Root `extract_components.py`, `dequantize_fp8v2.py`, `upload_to_hf.py` | Active workflow helpers; not archive duplicates |
| `Utils/` | [Optional inspection tools](Utils/README.md), not required by the app |
| `Deprecated/` | [Archived VNC setup, duplicate scripts and repair experiments](Deprecated/README.md); not used by the app |
| `docs/` | Current RunPod guide and UI screenshots |
| `test_*.py`, `web/test_*.cjs` | Regression tests |

City96's `convert.py`, `fix_5d_tensors.py`, `lcpp.patch` and native binaries may be
downloaded locally and are not all tracked here. Keep them if using that backend.
Do not delete local `tools/`, models, logs, settings or helper backups just because
they are absent from this table.

### Developer checks

```bash
python -m unittest test_web_ui test_tool_updates test_convrot_export
node web/test_start.cjs
node web/test_terminal.cjs
node --check web/app.js
```

Node is only needed for these JavaScript developer checks, **not for running the
application**. Windows/browser checks have been performed; Linux/RunPod release
runtime compatibility and full-model inference remain environment-specific.

## Credits and contributions

Conversion tooling builds on
[City96's ComfyUI-GGUF tools](https://github.com/city96/ComfyUI-GGUF/tree/auto_convert/tools),
[Kickbub's FP8 dequantizer](https://github.com/Kickbub/Dequant-FP8-ComfyUI)
and [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).
Issues, feature requests and contributions are welcome.
