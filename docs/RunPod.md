# Run Model Workshop on RunPod

The browser UI requires **no Tk, X11, desktop, VNC or noVNC**. Keep the application
and your model/output files on persistent storage, such as `/workspace`.

## 1. Get the complete application

Use a pod with Python 3.10+ and Git:

```bash
cd /workspace
git clone https://github.com/Santodan/GGUF-Converter-GUI.git
cd GGUF-Converter-GUI
python3 start.py --host 0.0.0.0 --port 7860 --no-browser
```

If Git is unavailable, download/extract the **whole repository ZIP**, not just
`gui_run_conversion.py`. The server needs `web_ui.py`, shared helpers and `web/`.
If you already cloned the repo, reuse it rather than running clone over it.

`start.py` prefers a repository-local `.venv`, `venv` or `env`. To use another
environment explicitly, run `/path/to/bin/python web_ui.py` with the same options.
No extra Python packages are needed just to open the UI or use sd.cpp CPU conversion.

## 2. Open the private UI

Expose **HTTP port 7860** in the pod settings. Use the pod's HTTPS proxy URL and
the private token printed in the terminal:

```text
https://YOUR-POD-7860.proxy.runpod.net/#token=YOUR_TOKEN
```

The token grants access to server files and tool installation. Never share it or
expose this trusted single-user app over public unencrypted HTTP. Alternatively,
keep the default localhost binding and use an SSH tunnel. Do not expose a VNC port.

You can set `GGUF_UI_TOKEN` before launch to reuse a token across manual restarts.
Do not put real access tokens in screenshots, Git commits or shared shell scripts.

## 3. Configure the environment and converter

1. **Tools & updates:** check the running Python path/version. Browse to the
   desired Linux executable if needed, then **Restart app / apply Python**.
2. Select **stable-diffusion.cpp** in Formats. In Tools, check/install its CPU
   release or browse to your own `sd-cli` with accompanying libraries. Automatic
   downloads support Linux x64; check release runtime/distribution compatibility.
   Other architectures require a manual build.
3. Add model paths such as `/workspace/models/model.safetensors`, choose an output
   folder and formats. Browser paths refer to the **pod**, not your local PC.
4. Use **Check dependencies → Install missing dependencies** for selected optional
   operations, then restart. Start always checks dependencies again.

CPU conversion does not need a ROCm/CUDA/Vulkan build. Optional PyTorch operations
can require substantial RAM/package downloads; the installer does not configure a
GPU stack. City96 still needs its separate helpers and native quantizer build; the
headless browser does not replace its legacy desktop build setup.

## 4. Publishing and keeping jobs running

Optionally set `HUGGING_FACE_HUB_TOKEN` (or fallback `HF_TOKEN`) **before starting
the server**, or enter a session token in Publish. Load your repositories, select
destinations and enable publishing. This does not upload source weights through
the browser.

Keep the server process alive (for example in a terminal multiplexer available on
your pod). Closing the browser does not cancel a running job; stopping the pod or
server does. Restarting the app clears task/log history but retains browser-local
selections. Output files remain on disk; ensure the storage persists across pod
shutdowns.

For code updates, finish jobs, stop the server, review your local changes, update
the checkout, and relaunch. The UI's selected-tool updater updates converter
assets/helpers—not the entire application checkout.
