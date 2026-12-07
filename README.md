# GGUF-Converter-GUI

I went ahead and created this user-friendly graphical interface designed to simplify the process of converting and quantizing AI models into the GGUF format.

This tool eliminates the need for manual command-line execution, providing a visual way to handle model paths, output settings, quantization levels and direct upload to hugginface.

This tool was designed to work in both Windows and Linux environments.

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
