"""Dependency-free browser frontend. Run `python web_ui.py --help`."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import urllib.request
from urllib.parse import parse_qs, urlsplit
import webbrowser

BASE = Path(__file__).resolve().parent


def python_info(executable):
    executable = str(Path(executable or sys.executable).expanduser().absolute())
    if not Path(executable).is_file():
        raise ValueError("Select a Python executable file on the server.")
    try:
        result = subprocess.run(
            [executable, "-c", "import sys,json; print(json.dumps({'version':sys.version.split()[0], 'major':sys.version_info.major}))"],
            capture_output=True, text=True, timeout=15, cwd=BASE)
        info = json.loads(result.stdout)
        if result.returncode or info["major"] != 3:
            raise ValueError("Python 3 is required.")
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Could not run this Python 3 executable. Check its path and permissions.") from exc
    return {"executable": executable, "version": info["version"]}


def filesystem_roots():
    if os.name == "nt":
        import ctypes
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        return [f"{chr(65 + i)}:\\" for i in range(26) if mask & (1 << i)]
    return [p for p in ("/", "/workspace", "/mnt", "/media") if Path(p).is_dir()]


def resolve_hf_token(token=""):
    return (token or "").strip() or os.getenv("HUGGING_FACE_HUB_TOKEN", "").strip() or os.getenv("HF_TOKEN", "").strip()


def required_packages(config):
    create = config.get("create", [])
    packages = {}
    if any(q.startswith("FP8") or q in ("INT8_CONVROT", "INT4_CONVROT", "MODEL", "VAE", "CLIP") for q in create):
        packages.update(torch="torch", safetensors="safetensors")
    if config.get("gguf_backend") == "City96" and any(
            not q.startswith("FP8") and q not in ("INT8_CONVROT", "INT4_CONVROT", "MODEL", "VAE", "CLIP") for q in create):
        packages.update(torch="torch", safetensors="safetensors", numpy="numpy",
                        gguf="gguf", tqdm="tqdm", sentencepiece="sentencepiece")
    if config.get("do_upload") and config.get("upload"):
        packages.update(huggingface_hub="huggingface_hub", tqdm="tqdm")
    return packages


def dependency_report(config):
    selected = config.get("python_path_var") or sys.executable
    if os.path.normcase(os.path.abspath(selected)) != os.path.normcase(os.path.abspath(sys.executable)):
        raise ValueError("Apply the selected Python with Restart app before checking dependencies.")
    packages = required_packages(config)
    if not packages:
        return {"required": [], "missing": [], "errors": {}}
    code = """import importlib,json,sys
errors={}
for name in json.loads(sys.argv[1]):
 try: importlib.import_module(name)
 except Exception as error: errors[name]=str(error)
print(json.dumps(errors))
"""
    result = subprocess.run([sys.executable, "-c", code, json.dumps(list(packages))],
                            capture_output=True, text=True, errors="replace", timeout=120, cwd=BASE)
    if result.returncode:
        raise ValueError("Dependency probe failed: " + result.stderr[-1500:])
    errors = json.loads(result.stdout.strip().splitlines()[-1])
    return {"required": list(packages.values()),
            "missing": [packages[name] for name in errors], "errors": errors}


def huggingface_repositories(token):
    """Read identity and owned model repos; never persist or log the token."""
    token = resolve_hf_token(token)
    if not token:
        raise ValueError("Enter a Hugging Face token or set HUGGING_FACE_HUB_TOKEN (or HF_TOKEN).")
    def get(path):
        request = urllib.request.Request("https://huggingface.co" + path,
            headers={"Authorization": "Bearer " + token, "User-Agent": "Model-Workshop"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    from urllib.parse import quote
    identity = get("/api/whoami-v2")
    username = identity["name"]
    repos = get("/api/models?author=" + quote(username, safe="") + "&limit=1000")
    return {"username": username, "repos": sorted({r["id"] for r in repos}),
            "note": "Your owned model repositories (up to 1000). You can also type another repository manually."}


def huggingface_folders(token, repo):
    """List existing directories, following only same-repository HF pagination."""
    from urllib.parse import quote
    import re
    if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Select a repository in username/name format.")
    token = resolve_hf_token(token)
    prefix = "https://huggingface.co/api/models/" + quote(repo, safe="/") + "/tree/"
    url = prefix + "main?recursive=true&limit=1000"
    folders = set()
    for _ in range(100):
        headers = {"User-Agent": "Model-Workshop"}
        if token:
            headers["Authorization"] = "Bearer " + token
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
            entries = json.load(response)
            link = response.headers.get("Link", "")
        folders.update(item["path"] for item in entries if item.get("type") == "directory")
        next_url = next((match[0] for match in re.findall(r'<([^>]+)>;\s*rel="([^"]+)"', link)
                         if match[1] == "next"), None)
        if not next_url:
            return {"folders": sorted(folders)}
        if not next_url.startswith(prefix):
            raise ValueError("Unexpected repository pagination URL.")
        url = next_url
    raise ValueError("Repository is too large to list completely.")


class Value:
    """Small get/set value compatible with the shared conversion engine."""
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class EventBuffer:
    def __init__(self):
        self.events = deque(maxlen=1500)
        self.sequence = 0
        self.lock = threading.Lock()
        self.progress = None
        self.result = None
        self.errors = set()

    def put(self, event):
        with self.lock:
            self.sequence += 1
            self.events.append((self.sequence, event))
            if event[0] == "INIT_GRID":
                self.progress = {"models": event[1], "steps": event[2], "cells": {}}
                self.result = None
                self.errors.clear()
            elif event[0] == "UPDATE_GRID" and self.progress:
                self.progress["cells"].setdefault(event[1], {})[event[2]] = event[3]
                if event[3] == "ERROR":
                    self.errors.add((event[1], event[2]))
            elif event[0] == "NOTICE" and event[1] == "Error":
                self.errors.add(("Job", event[2]))
            elif event[0] == "FINISHED":
                if self.progress:
                    for model in self.progress["models"]:
                        cells = self.progress["cells"].setdefault(model, {})
                        for step in self.progress["steps"]:
                            state = cells.get(step, "WAITING")
                            if state in ("WAITING", "RUNNING"):
                                cells[step] = ("CANCEL" if event[1] == "Stopped" else
                                               "ERROR" if state == "RUNNING" else "SKIP")
                                if cells[step] == "ERROR":
                                    self.errors.add((model, step))
                self.result = {"sequence": self.sequence, "status": event[1],
                               "errors": len(self.errors)}

    def since(self, cursor):
        with self.lock:
            return [(seq, event) for seq, event in self.events if seq > cursor]

    def state(self, cursor):
        with self.lock:
            return {"events": [(seq, event) for seq, event in self.events if seq > cursor],
                    "progress": json.loads(json.dumps(self.progress)), "result": self.result}


class BrowserJob:
    """Reuse the existing engine without constructing any Tk widgets."""
    def __init__(self, engine, config, events):
        self.engine = engine
        self.msg_queue = events
        self.is_running = True
        self.stop_requested = False
        self.current_process = None
        self.current_log_path = str(BASE / "web-conversion.log")
        self.btn_run = type("Button", (), {"config": lambda *a, **k: None})()
        self.source_files = config["files"]
        self.custom_file_data = {
            path: {key: Value(value) for key, value in data.items()}
            for path, data in config.get("routing", {}).items()
        }
        defaults = {
            "gguf_backend": "stable-diffusion.cpp", "sd_cli_path": "",
            "python_path_var": sys.executable, "out_mode_var": "flat",
            "out_dir_var": "", "upload_mode_var": "global", "hf_token": "",
            "hf_repo_gguf": "", "hf_dest_gguf": "", "hf_repo_fp8": "",
            "hf_dest_fp8": "", "do_upload": False, "cleanup_mode": "per_model",
            "keep_dequant_var": True, "keep_convert_var": True, "shutdown_var": False,
        }
        for key, default in defaults.items():
            setattr(self, key, Value(config.get(key, default)))
        # Host shutdown is intentionally unavailable over HTTP.
        self.shutdown_var.set(False)
        self.python_path_var.set(sys.executable)
        self.quant_cmd = str(BASE / ("llama-quantize.exe" if os.name == "nt" else "llama-quantize"))
        for name, key in [("gen", "create"), ("up", "upload"), ("keep", "keep")]:
            setattr(self, "quant_vars_" + name, {
                q: Value(q in config.get(key, []))
                for group in engine.QUANT_GROUPS for q in group
            })

    def __getattr__(self, name):
        method = getattr(self.engine.ConverterApp, name)
        return method.__get__(self, type(self))

    def notify_result(self, title, message):
        self.msg_queue.put(("NOTICE", title, message))


class Application:
    def __init__(self, engine):
        self.engine = engine
        self.events = EventBuffer()
        self.lock = threading.Lock()
        self.job = None
        self.tool_busy = False
        self.update_plan = None
        self.installed_cli = ""
        self.restart_requested = None
        self.instance_id = secrets.token_hex(12)
        self.hub_update = None

    def busy(self):
        return self.tool_busy or bool(self.job and self.job.is_running)

    def metadata(self):
        sibling = BASE.parent / "stable-diffusion.cpp" / ("sd-cli.exe" if os.name == "nt" else "sd-cli")
        cli = self.installed_cli or (str(sibling) if sibling.is_file() else "")
        return {"groups": self.engine.QUANT_GROUPS, "group_titles": self.engine.QUANT_GROUP_TITLES,
                "backend_formats": {"stable-diffusion.cpp": list(self.engine.SD_GGUF_TYPES),
                                    "City96": sorted(self.engine.CITY96_GGUF_TYPES)},
                "torch": self.engine.TORCH_AVAILABLE,
                "hf_environment_token": bool(resolve_hf_token()),
                "python_executable": sys.executable, "python_version": sys.version.split()[0],
                "instance_id": self.instance_id,
                "convrot_formats": list(self.engine.CONVROT_TYPES),
                "sd_cli_path": cli, "home": str(Path.home()), "platform": sys.platform}

    def validate(self, config):
        report = dependency_report(config)
        if report["missing"]:
            raise ValueError("Missing or broken dependencies: " + ", ".join(report["missing"]) +
                             ". Open Tools → Check dependencies / Install missing dependencies, then restart.")
        selected = config.get("python_path_var") or sys.executable
        if os.path.normcase(os.path.abspath(selected)) != os.path.normcase(os.path.abspath(sys.executable)):
            raise ValueError("Restart app / apply Python in Tools before using the selected interpreter.")
        files = config.get("files", [])
        if not isinstance(files, list) or not files:
            raise ValueError("Add at least one source model.")
        if any(not isinstance(f, str) or not Path(f).is_file() for f in files):
            raise ValueError("Every source must be a file on the machine running this server.")
        if len(set(files)) != len(files):
            raise ValueError("Remove duplicate source paths.")
        allowed = {q for group in self.engine.QUANT_GROUPS for q in group}
        for key in ("create", "upload", "keep"):
            if not isinstance(config.get(key, []), list) or not set(config.get(key, [])) <= allowed:
                raise ValueError("Invalid format selection.")
        if not config.get("create") and not (config.get("do_upload") and config.get("upload")):
            raise ValueError("Select something to create, or enable upload and select existing formats.")
        backend = config.get("gguf_backend", "stable-diffusion.cpp")
        if backend not in ("stable-diffusion.cpp", "City96"):
            raise ValueError("Unknown backend.")
        create = config.get("create", [])
        gguf = [q for q in create if q in self.engine.GGUF_ORDER]
        convrot = any(q in self.engine.CONVROT_TYPES for q in create)
        if convrot:
            if not self.engine.TORCH_AVAILABLE:
                raise ValueError("ConvRot needs torch and safetensors; no ROCm/CUDA/Triton is required.")
            if any(Path(f).suffix.lower() != ".safetensors" for f in files):
                raise ValueError("ConvRot needs original floating-point safetensors inputs.")
        if backend == "stable-diffusion.cpp" and gguf:
            if any(q not in self.engine.SD_GGUF_TYPES for q in gguf):
                raise ValueError("Selected formats are unavailable in sd.cpp; mixed K presets require City96.")
            if not Path(config.get("sd_cli_path", "")).is_file():
                raise ValueError("Select or install the sd-cli executable in Tools.")
        if backend == "City96" and gguf:
            if any(q not in self.engine.CITY96_GGUF_TYPES for q in gguf):
                raise ValueError("Selected formats require stable-diffusion.cpp rather than City96.")
            needed = ["convert.py", "fix_5d_tensors.py", "dequantize_fp8v2.py",
                      "llama-quantize.exe" if os.name == "nt" else "llama-quantize"]
            if any(not (BASE / n).is_file() for n in needed):
                raise ValueError("City96 helpers/quantizer are missing. Use the desktop setup to build its quantizer.")
        if any(q.startswith("FP8") for q in create) and not self.engine.TORCH_AVAILABLE:
            raise ValueError("FP8 needs torch and safetensors installed in this Python environment.")
        if any(q in create for q in ("MODEL", "VAE", "CLIP")) and not (BASE / "extract_components.py").is_file():
            raise ValueError("Install the extraction helper through Tools first.")
        if config.get("do_upload"):
            if not (BASE / "upload_to_hf.py").is_file():
                raise ValueError("Install the upload helper through Tools first.")
            if not self.engine.try_load_uploader():
                raise ValueError("Upload dependencies are missing; install huggingface_hub and tqdm.")
            config["hf_token"] = resolve_hf_token(config.get("hf_token"))
            if not config["hf_token"]:
                raise ValueError("Enter a Hugging Face token or set HUGGING_FACE_HUB_TOKEN (or HF_TOKEN).")
        for key, values, default in [
            ("out_mode_var", ("flat", "folder", "custom"), "flat"),
            ("upload_mode_var", ("global", "custom"), "global"),
            ("cleanup_mode", ("per_model", "all_end"), "per_model"),
        ]:
            if config.get(key, default) not in values:
                raise ValueError("Invalid setting: " + key)

    def start(self, config):
        with self.lock:
            if self.busy():
                raise ValueError("Another operation is running.")
            self.validate(config)
            job = BrowserJob(self.engine, config, self.events)
            self.job = job
            create = config.get("create", [])
            active = set(create) | (set(config.get("upload", [])) if config.get("do_upload") else set())
            steps = []
            if set(create) & {"MODEL", "VAE", "CLIP"}:
                steps.append("Extracting")
            if any(q in self.engine.GGUF_ORDER for q in create):
                steps.append("GGUF Prep")
            steps += [q for group in self.engine.QUANT_GROUPS for q in group if q in active]
            if config.get("do_upload"):
                steps.append("Upload")
            steps.append("Cleanup")
            self.events.put(("INIT_GRID", [os.path.basename(f) for f in config["files"]], steps))
            self.events.put(("NOTICE", "Started", "Processing model queue"))
            def work():
                try:
                    job.run_main_logic(config.get("create", []), config.get("upload", []))
                except Exception as error:
                    self.events.put(("NOTICE", "Error", str(error)))
                finally:
                    job.hf_token.set("")
                    job.is_running = False
                    self.events.put(("FINISHED", "Stopped" if job.stop_requested else "Finished"))
            threading.Thread(target=work, daemon=True).start()

    def stop(self):
        with self.lock:
            if self.job and self.job.is_running:
                self.job.stop_requested = True
                process = self.job.current_process
                if process and process.poll() is None:
                    try:
                        process.terminate()
                    except OSError:
                        pass
                self.events.put(("NOTICE", "Stopping", "Waiting for the current operation to stop safely."))

    def dependencies(self, config, install=False):
        with self.lock:
            if self.busy():
                raise ValueError("Another operation is running.")
            self.tool_busy = True
        def work():
            try:
                report = dependency_report(config)
                if install and report["missing"]:
                    result = subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", *report["missing"]],
                                            capture_output=True, text=True, errors="replace", timeout=1800, cwd=BASE)
                    self.events.put(("RAW", result.stdout + result.stderr))
                    if result.returncode:
                        raise ValueError("Dependency installation failed. See Activity; verify pip, permissions and Python compatibility.")
                    report = dependency_report(config)
                text = ("Required: " + (", ".join(report["required"]) or "none (sd.cpp CPU conversion needs no Python packages)") +
                        "\n" + ("Missing/broken: " + ", ".join(report["missing"]) if report["missing"] else "All selected Python dependencies import successfully."))
                if install:
                    text += "\nRestart app to reload optional packages before processing."
                self.events.put(("DEPENDENCIES", text, bool(report["missing"])))
            except Exception as error:
                self.events.put(("DEPENDENCIES", str(error), False))
            finally:
                self.tool_busy = False
        threading.Thread(target=work, daemon=True).start()

    def hub_tools(self, config, install=False):
        import importlib.metadata
        import re
        selected = config.get("python_path_var") or sys.executable
        if os.path.normcase(os.path.abspath(selected)) != os.path.normcase(os.path.abspath(sys.executable)):
            raise ValueError("Apply the selected Python with Restart app before managing packages.")
        with self.lock:
            if self.busy():
                raise ValueError("Another operation is running.")
            if install and not self.hub_update:
                raise ValueError("Check huggingface_hub for updates first.")
            self.tool_busy = True
        def work():
            try:
                if install:
                    version = self.hub_update
                    result = subprocess.run(
                        [sys.executable, "-m", "pip", "install", "--upgrade", f"huggingface_hub=={version}"],
                        capture_output=True, text=True, errors="replace", timeout=600, cwd=BASE)
                    self.events.put(("RAW", result.stdout + result.stderr))
                    if result.returncode:
                        raise ValueError("pip failed. See Activity output. Check environment permissions and pip availability.")
                    self.hub_update = None
                    self.events.put(("HUB", f"Installed huggingface_hub {version}. Restart app to reload package imports.", False))
                else:
                    try:
                        installed = importlib.metadata.version("huggingface_hub")
                    except importlib.metadata.PackageNotFoundError:
                        installed = None
                    with urllib.request.urlopen("https://pypi.org/pypi/huggingface-hub/json", timeout=30) as response:
                        data = json.load(response)
                    latest = data["info"]["version"]
                    if not re.fullmatch(r"\d+(?:\.\d+)+", latest):
                        raise ValueError("Unexpected PyPI release version.")
                    # PyPI's latest stable release; let pip enforce Python/dependency compatibility.
                    def parts(version):
                        return tuple(int(p) for p in version.split(".")) if version and re.fullmatch(r"\d+(?:\.\d+)+", version) else None
                    available = installed is None or (parts(installed) is not None and parts(installed) < parts(latest))
                    self.hub_update = latest if available else None
                    self.events.put(("HUB", f"Active Python: {sys.executable}\nInstalled: {installed or 'not installed'}; latest on PyPI: {latest}.\n" +
                                     ("Update available. pip will check Python/dependency compatibility." if available else "No newer stable release detected."),
                                     available))
            except Exception as error:
                self.hub_update = None
                self.events.put(("HUB", str(error), False))
            finally:
                self.tool_busy = False
        threading.Thread(target=work, daemon=True).start()

    def request_restart(self, config):
        with self.lock:
            if self.busy() or self.restart_requested:
                raise ValueError("Wait for conversions and updates to finish before restarting.")
            info = python_info(config.get("python_path_var"))
            self.restart_requested = info["executable"]
            self.tool_busy = True
            return info

    def tools(self, config, install=False):
        import tool_updates
        with self.lock:
            if self.busy():
                raise ValueError("Another operation is running.")
            if install and self.update_plan is None:
                raise ValueError("Check for updates first.")
            self.tool_busy = True
        def work():
            try:
                if install:
                    plan = self.update_plan
                    if plan.get("release"):
                        self.installed_cli = tool_updates.install_release(BASE, *plan["release"])
                    if plan["scripts"]:
                        backup = tool_updates.install_scripts(BASE, plan["scripts"])
                        self.events.put(("NOTICE", "Helper backup", str(backup)))
                    self.update_plan = None
                    self.events.put(("TOOLS", "Installed selected updates. Restart after updating Python helpers. Rebuild City96 if its patch changed.", self.installed_cli))
                else:
                    names = set()
                    release = None
                    notes = []
                    if config.get("gguf_backend", "stable-diffusion.cpp") == "stable-diffusion.cpp":
                        latest, asset = tool_updates.latest_release()
                        if tool_updates.installed_release(config.get("sd_cli_path", "")) != latest["tag_name"]:
                            release = (latest, asset)
                            notes.append("sd.cpp CPU: " + latest["tag_name"])
                    else:
                        names.update(("convert.py", "lcpp.patch", "fix_5d_tensors.py", "dequantize_fp8v2.py"))
                    if any(q in config.get("create", []) for q in ("MODEL", "VAE", "CLIP")):
                        names.add("extract_components.py")
                    if config.get("do_upload"):
                        names.add("upload_to_hf.py")
                    sources = {n: url for n, url in self.engine.DependencyManager.SOURCES.items() if n in names}
                    changed, errors = tool_updates.script_changes(BASE, sources) if sources else ({}, [])
                    notes.extend(changed.keys())
                    self.update_plan = {"release": release, "scripts": changed}
                    self.events.put(("UPDATE_PLAN", notes, errors))
            except Exception as exc:
                self.events.put(("NOTICE", "Tools error", str(exc)))
            finally:
                self.tool_busy = False
        threading.Thread(target=work, daemon=True).start()


def make_handler(app, access_token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, status, value):
            self.send_data(status, json.dumps(value).encode(), "application/json")

        def send_data(self, status, data, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(data)

        def authenticated(self):
            supplied = self.headers.get("Authorization", "")
            return hmac.compare_digest(supplied, "Bearer " + access_token)

        def do_GET(self):
            url = urlsplit(self.path)
            static = {"/": ("web/index.html", "text/html; charset=utf-8"),
                      "/app.js": ("web/app.js", "text/javascript; charset=utf-8"),
                      "/terminal.js": ("web/terminal.js", "text/javascript; charset=utf-8"),
                      "/style.css": ("web/style.css", "text/css; charset=utf-8")}
            if url.path in static:
                filename, kind = static[url.path]
                return self.send_data(200, (BASE / filename).read_bytes(), kind)
            if not self.authenticated():
                return self.send_json(401, {"error": "Access token required. Open the full URL printed by the server."})
            try:
                query = parse_qs(url.query)
                if url.path == "/api/state":
                    return self.send_json(200, {"running": bool(app.job and app.job.is_running),
                        "tool_busy": app.tool_busy, **app.events.state(int(query.get("after", ["0"])[0]))})
                if url.path == "/api/meta":
                    return self.send_json(200, app.metadata())
                if url.path == "/api/roots":
                    return self.send_json(200, {"roots": filesystem_roots()})
                if url.path == "/api/browse":
                    path = Path(query.get("path", [str(Path.home())])[0]).expanduser().resolve()
                    if not path.is_dir():
                        path = path.parent
                    entries = [{"name": p.name, "path": str(p), "directory": p.is_dir()}
                               for p in path.iterdir() if p.is_dir() or p.suffix.lower() in (".gguf", ".safetensors", ".ckpt", ".pt", ".exe") or p.name == "sd-cli" or (p.name.startswith("python") and os.access(p, os.X_OK))]
                    entries.sort(key=lambda p: (not p["directory"], p["name"].lower()))
                    return self.send_json(200, {"path": str(path), "parent": str(path.parent), "entries": entries[:2000]})
                self.send_json(404, {"error": "Not found"})
            except (ValueError, OSError, TypeError) as exc:
                self.send_json(400, {"error": str(exc)})

        def do_POST(self):
            if not self.authenticated():
                return self.send_json(401, {"error": "Invalid access token"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1024 * 1024:
                    raise ValueError("Invalid request size")
                config = json.loads(self.rfile.read(size))
                if not isinstance(config, dict):
                    raise ValueError("Expected an object")
                if self.path in ("/api/dependencies-check", "/api/dependencies-install"):
                    app.dependencies(config, install=self.path == "/api/dependencies-install")
                    return self.send_json(200, {"ok": True})
                if self.path in ("/api/hub-check", "/api/hub-install"):
                    app.hub_tools(config, install=self.path == "/api/hub-install")
                    return self.send_json(200, {"ok": True})
                if self.path == "/api/restart":
                    info = app.request_restart(config)
                    self.send_json(200, info)
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                if self.path == "/api/python":
                    return self.send_json(200, python_info(config.get("python_path_var")))
                if self.path == "/api/start":
                    app.start(config)
                elif self.path == "/api/stop":
                    app.stop()
                elif self.path == "/api/check":
                    app.tools(config)
                elif self.path == "/api/install":
                    app.tools(config, install=True)
                elif self.path in ("/api/hf-repos", "/api/hf-folders"):
                    try:
                        result = (huggingface_repositories(config.get("token", ""))
                                  if self.path == "/api/hf-repos"
                                  else huggingface_folders(config.get("token", ""), config.get("repo", "")))
                        return self.send_json(200, result)
                    except urllib.error.HTTPError as exc:
                        return self.send_json(400, {"error": f"Hugging Face returned HTTP {exc.code}. Check token permissions and try again."})
                    except urllib.error.URLError:
                        return self.send_json(400, {"error": "Could not reach Hugging Face. Try again later."})
                else:
                    return self.send_json(404, {"error": "Not found"})
                self.send_json(200, {"ok": True})
            except (ValueError, OSError, TypeError) as exc:
                self.send_json(400, {"error": str(exc)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    os.chdir(BASE)
    import gui_run_conversion as engine
    app = Application(engine)
    class BrowserLogHandler(logging.Handler):
        def emit(self, record):
            app.events.put(("RAW", self.format(record) + "\n"))
    handler = BrowserLogHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s · %(message)s", "%H:%M:%S"))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    token = os.environ.get("GGUF_UI_TOKEN") or secrets.token_urlsafe(32)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app, token))
    server.daemon_threads = True
    url = f"http://127.0.0.1:{server.server_port}/#token={token}"
    print(f"\nModel Workshop: {url}\n")
    print("Keep this access link private. Remote: use HTTPS forwarding or an SSH tunnel.")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"Listening on {args.host}:{server.server_port}; use the same #token fragment on your proxy URL.")
    if not args.no_browser and args.host in ("127.0.0.1", "localhost"):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        app.stop()
    finally:
        server.server_close()
    if app.restart_requested:
        environment = os.environ.copy()
        environment["GGUF_UI_TOKEN"] = token
        python_dir = Path(app.restart_requested).parent
        environment["PATH"] = os.pathsep.join(
            [str(python_dir), str(python_dir / "Scripts"), environment.get("PATH", "")])
        environment.pop("PYTHONHOME", None)
        if (python_dir.parent / "pyvenv.cfg").is_file():
            environment["VIRTUAL_ENV"] = str(python_dir.parent)
        else:
            environment.pop("VIRTUAL_ENV", None)
        command = [app.restart_requested, "-u", str(BASE / "web_ui.py"),
                   "--host", args.host, "--port", str(server.server_port), "--no-browser"]
        os.execve(app.restart_requested, command, environment)


if __name__ == "__main__":
    main()
