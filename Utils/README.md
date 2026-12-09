# Optional inspection tools

These standalone diagnostics are not required or invoked by Model Workshop.
Install their optional dependencies in your own environment before using them.
They inspect files; they are not a list of supported converter export formats.

Run from the repository root:

| Tool | Purpose | Dependencies / example |
|---|---|---|
| `check_qtypes.py` | Lists the installed `gguf` library's quantization enum. Enum membership does **not** prove sd.cpp can export it. | `gguf`; `python Utils/check_qtypes.py` |
| `find_fp8_scaled.py` | Finds tensor names ending in `scaled_fp8`; does not detect every FP8/scaling layout. | `torch`, `safetensors`, `tqdm`; `python Utils/find_fp8_scaled.py --help` |
| `list_weights.py` | Lists safetensors keys and shapes. Uses `get_tensor`, so large tensors can consume memory. | `torch`, `safetensors`; `python Utils/list_weights.py path/to/model.safetensors` |
| `read_tensors.py` | Prints non-F32 GGUF tensor types; waits for Enter before exiting. | `gguf`; `python Utils/read_tensors.py path/to/model.gguf` |

Superseded setup, extraction/upload duplicates and manual repair experiments were
moved to [`Deprecated/`](../Deprecated/README.md). For current Linux/RunPod setup,
use [`docs/RunPod.md`](../docs/RunPod.md).
