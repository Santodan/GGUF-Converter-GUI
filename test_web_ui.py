import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import web_ui


class BrowserTests(unittest.TestCase):
    def test_selected_dependencies_and_mandatory_preflight(self):
        self.assertEqual(web_ui.required_packages({"create": ["Q6_K"]}), {})
        self.assertEqual(set(web_ui.required_packages({"create": ["INT8_CONVROT"]})),
                         {"torch", "safetensors"})
        self.assertIn("gguf", web_ui.required_packages({"gguf_backend": "City96", "create": ["Q6_K"]}))
        self.assertIn("huggingface_hub", web_ui.required_packages({"do_upload": True, "upload": ["Q6_K"]}))
        with patch.object(web_ui, "dependency_report",
                          return_value={"missing": ["torch"], "required": ["torch"], "errors": {}}):
            with self.assertRaisesRegex(ValueError, "Install missing"):
                web_ui.Application(self.engine).validate({"create": ["INT8_CONVROT"]})

    def test_hub_check_and_install_use_active_python(self):
        import importlib.metadata
        from types import SimpleNamespace
        app = web_ui.Application(self.engine)
        response = io.BytesIO(json.dumps({"info": {"version": "2.6.0"}}).encode())
        with patch.object(web_ui.threading, "Thread", side_effect=lambda target, daemon: SimpleNamespace(start=target)), \
             patch.object(importlib.metadata, "version", return_value="1.7.1"), \
             patch.object(web_ui.urllib.request, "urlopen", return_value=response), \
             patch.object(web_ui.subprocess, "run") as run:
            app.hub_tools({})
            self.assertEqual(app.hub_update, "2.6.0")
            run.assert_not_called()
            run.return_value = SimpleNamespace(returncode=0, stdout="installed", stderr="")
            app.hub_tools({}, install=True)
            self.assertEqual(run.call_args.args[0],
                             [sys.executable, "-m", "pip", "install", "--upgrade", "huggingface_hub==2.6.0"])
            self.assertIsNone(app.hub_update)
            self.assertFalse(app.tool_busy)
        app.tool_busy = True
        with self.assertRaisesRegex(ValueError, "running"):
            app.hub_tools({})

    def test_hf_environment_token_precedence_and_no_metadata_leak(self):
        import os
        with patch.dict(os.environ, {"HUGGING_FACE_HUB_TOKEN": "system-secret",
                                    "HF_TOKEN": "fallback-secret"}):
            self.assertEqual(web_ui.resolve_hf_token(), "system-secret")
            self.assertEqual(web_ui.resolve_hf_token(" explicit-secret "), "explicit-secret")
            metadata = web_ui.Application(self.engine).metadata()
            self.assertTrue(metadata["hf_environment_token"])
            self.assertNotIn("system-secret", json.dumps(metadata))
            with patch.dict(os.environ, {"HUGGING_FACE_HUB_TOKEN": ""}):
                self.assertEqual(web_ui.resolve_hf_token(), "fallback-secret")

    def test_python_probe_and_restart_guards(self):
        info = web_ui.python_info(sys.executable)
        self.assertEqual(info["executable"], str(Path(sys.executable).absolute()))
        app = web_ui.Application(self.engine)
        app.tool_busy = True
        with self.assertRaisesRegex(ValueError, "finish"):
            app.request_restart({})
        app.tool_busy = False
        with self.assertRaisesRegex(ValueError, "executable"):
            app.request_restart({"python_path_var": str(Path(tempfile.gettempdir()) / "no-such-python")})
        self.assertIsNone(app.restart_requested)
        app.request_restart({"python_path_var": sys.executable})
        self.assertEqual(app.restart_requested, info["executable"])
        self.assertTrue(app.tool_busy)

    def test_selected_python_requires_restart_before_processing(self):
        app = web_ui.Application(self.engine)
        with self.assertRaisesRegex(ValueError, "Restart"):
            app.validate({"python_path_var": "/not-the-current-environment/python"})

    def test_restart_preserves_address_port_and_access_token(self):
        import logging
        import os
        from unittest.mock import Mock
        app = web_ui.Application(self.engine)
        server = Mock()
        server.server_port = 17860
        server.serve_forever.side_effect = lambda: app.request_restart({})
        previous_handlers = list(logging.getLogger().handlers)
        try:
            with patch.object(web_ui, "Application", return_value=app), \
                 patch.object(web_ui, "ThreadingHTTPServer", return_value=server), \
                 patch.object(web_ui.os, "execve") as execute, \
                 patch.dict(os.environ, {"GGUF_UI_TOKEN": "restart-test-token"}), \
                 patch.object(sys, "argv", ["web_ui.py", "--host", "0.0.0.0",
                                           "--port", "17860", "--no-browser"]), \
                 patch("sys.stdout", new=io.StringIO()):
                web_ui.main()
            executable, args, environment = execute.call_args.args
            self.assertEqual(executable, str(Path(sys.executable).absolute()))
            self.assertIn("0.0.0.0", args)
            self.assertIn("17860", args)
            self.assertIn("--no-browser", args)
            self.assertEqual(environment["GGUF_UI_TOKEN"], "restart-test-token")
            server.server_close.assert_called_once()
        finally:
            for handler in list(logging.getLogger().handlers):
                if handler not in previous_handlers:
                    logging.getLogger().removeHandler(handler)

    @classmethod
    def setUpClass(cls):
        cls.engine = importlib.import_module("gui_run_conversion")

    def test_import_without_tk_or_display(self):
        code = """
import builtins
real_import = builtins.__import__
def guarded(name, *a, **k):
    if name == 'tkinter' or name.startswith('tkinter.'):
        raise ImportError('Simulated headless installation')
    return real_import(name, *a, **k)
builtins.__import__ = guarded
import gui_run_conversion
assert gui_run_conversion.tk is None
import web_ui
"""
        result = subprocess.run([sys.executable, "-c", code], cwd=web_ui.BASE,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_event_buffer_bounded_and_resumable(self):
        events = web_ui.EventBuffer()
        for i in range(1600):
            events.put(("RAW", str(i)))
        self.assertEqual(len(events.since(0)), 1500)
        self.assertEqual(events.since(1599), [(1600, ("RAW", "1599"))])

    def test_huggingface_owned_repositories_read_only(self):
        responses = [io.BytesIO(b'{"name":"test-user"}'),
                     io.BytesIO(b'[{"id":"test-user/b"},{"id":"test-user/a"}]')]
        with patch.object(web_ui.urllib.request, "urlopen", side_effect=responses) as fetch:
            data = web_ui.huggingface_repositories("hf_example")
        self.assertEqual(data["repos"], ["test-user/a", "test-user/b"])
        self.assertEqual(fetch.call_args_list[0].args[0].get_method(), "GET")
        self.assertIn("author=test-user", fetch.call_args_list[1].args[0].full_url)
        self.assertEqual(fetch.call_args_list[0].args[0].get_header("Authorization"), "Bearer hf_example")

    def test_progress_snapshot_survives_log_eviction_and_counts_errors(self):
        events = web_ui.EventBuffer()
        events.put(("INIT_GRID", ["model.safetensors"], ["Q6_K", "Q8_0", "Upload"]))
        events.put(("UPDATE_GRID", "model.safetensors", "Q6_K", "DONE"))
        events.put(("UPDATE_GRID", "model.safetensors", "Q8_0", "ERROR"))
        for _ in range(1600):
            events.put(("RAW", "progress\r"))
        events.put(("FINISHED", "Finished"))
        state = events.state(0)
        self.assertEqual(state["result"]["errors"], 1)
        self.assertEqual(state["progress"]["cells"]["model.safetensors"],
                         {"Q6_K": "DONE", "Q8_0": "ERROR", "Upload": "SKIP"})
        events.put(("INIT_GRID", ["next"], ["Q6_K"]))
        self.assertIsNone(events.state(0)["result"])
        self.assertEqual(events.state(0)["progress"]["cells"], {})

    def test_stopped_grid_does_not_leave_running_or_waiting_tasks(self):
        events = web_ui.EventBuffer()
        events.put(("INIT_GRID", ["model"], ["Q6_K", "Q8_0"]))
        events.put(("UPDATE_GRID", "model", "Q6_K", "RUNNING"))
        events.put(("FINISHED", "Stopped"))
        self.assertEqual(events.state(0)["progress"]["cells"]["model"],
                         {"Q6_K": "CANCEL", "Q8_0": "CANCEL"})
        self.assertEqual(events.state(0)["result"]["errors"], 0)

    def test_filesystem_roots_exist(self):
        self.assertTrue(web_ui.filesystem_roots())

    def test_huggingface_folder_pagination(self):
        first = io.BytesIO(b'[{"type":"directory","path":"quants"},{"type":"file","path":"README.md"}]')
        first.headers = {"Link": '<https://huggingface.co/api/models/user/model/tree/main?cursor=next>; rel="next"'}
        second = io.BytesIO(b'[{"type":"directory","path":"quants/q6"}]')
        second.headers = {}
        with patch.object(web_ui.urllib.request, "urlopen", side_effect=[first, second]):
            self.assertEqual(web_ui.huggingface_folders("hf_test", "user/model"),
                             {"folders": ["quants", "quants/q6"]})

    def test_huggingface_folder_rejects_external_pagination(self):
        response = io.BytesIO(b'[]')
        response.headers = {"Link": '<https://example.com/steal>; rel="next"'}
        with patch.object(web_ui.urllib.request, "urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "pagination"):
                web_ui.huggingface_folders("hf_test", "user/model")

    def test_shared_conversion_exact_path_and_keep(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "model.safetensors"
            src.write_bytes(b"fixture")
            cli = Path(directory) / "sd-cli"
            cli.touch()
            app = web_ui.Application(self.engine)
            config = {"files": [str(src)], "create": ["Q6_K"], "keep": ["Q6_K"],
                      "sd_cli_path": str(cli), "out_dir_var": directory}
            app.validate(config)
            job = web_ui.BrowserJob(self.engine, config, app.events)
            seen = []
            def command(cmd):
                seen.append(cmd)
                Path(cmd[cmd.index("-o") + 1]).write_bytes(b"GGUFfixture")
                return True
            job.run_cmd = command
            job.run_main_logic(["Q6_K"], [])
            dst = Path(directory) / "model-Q6_K.gguf"
            self.assertTrue(dst.is_file())
            self.assertEqual(seen[0][seen[0].index("-o") + 1], str(dst))
            self.assertFalse(job.is_running)
            self.assertTrue(src.is_file())
            self.assertTrue(any(event[1][0] == "UPDATE_GRID" for event in app.events.since(0)))

    def test_every_sd_format_runs_through_shared_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "model.safetensors"
            src.write_bytes(b"fixture")
            cli = Path(directory) / "sd-cli"
            cli.touch()
            formats = list(self.engine.SD_GGUF_TYPES)
            config = {"files": [str(src)], "create": formats, "keep": formats,
                      "sd_cli_path": str(cli), "out_dir_var": directory}
            app = web_ui.Application(self.engine)
            app.validate(config)
            job = web_ui.BrowserJob(self.engine, config, app.events)
            seen = []
            def command(cmd):
                seen.append(cmd)
                Path(cmd[cmd.index("-o") + 1]).write_bytes(b"GGUFfixture")
                return True
            job.run_cmd = command
            job.run_main_logic(formats, [])
            self.assertEqual(len(seen), len(formats))
            self.assertEqual({cmd[cmd.index("--type") + 1] for cmd in seen},
                             set(self.engine.SD_GGUF_TYPES.values()))
            for quant in formats:
                self.assertTrue((Path(directory) / f"model-{quant}.gguf").is_file())
                self.assertTrue(job._check_file_match_quant(f"model-{quant}.gguf", quant))
            self.assertTrue(src.is_file())

    def test_explicit_backend_types_distinguish_iq_from_mixed_presets(self):
        meta = web_ui.Application(self.engine).metadata()
        self.assertIn("IQ1_S", meta["backend_formats"]["stable-diffusion.cpp"])
        self.assertIn("IQ1_M", meta["backend_formats"]["stable-diffusion.cpp"])
        self.assertNotIn("Q4_K_M", meta["backend_formats"]["stable-diffusion.cpp"])
        self.assertNotIn("IQ1_S", meta["backend_formats"]["City96"])
        self.assertEqual(len(meta["groups"]), len(meta["group_titles"]))

    def test_convrot_queue_upload_routing_and_keep_without_sd_cli(self):
        if not self.engine.TORCH_AVAILABLE:
            self.skipTest("optional torch/safetensors not installed")
        import torch
        from safetensors.torch import save_file
        import convrot_export
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "model.safetensors"
            save_file({"layers.0.proj.qkv.weight": torch.randn(4, 256)}, str(src))
            formats = list(self.engine.CONVROT_TYPES)
            config = {"files": [str(src)], "create": formats, "keep": formats,
                      "out_dir_var": directory, "sd_cli_path": ""}
            app = web_ui.Application(self.engine)
            app.validate(config)  # No sd.cpp/City96 executable is needed.
            job = web_ui.BrowserJob(self.engine, config, app.events)
            calls = []
            def command(cmd):
                calls.append(cmd)
                if "--format" in cmd:
                    convrot_export.export(cmd[cmd.index("--src") + 1],
                                          cmd[cmd.index("--dst") + 1],
                                          cmd[cmd.index("--format") + 1])
                return True
            job.run_cmd = command
            job.run_main_logic(formats, [])
            self.assertEqual(len(calls), 2)
            self.assertTrue(all((Path(directory) / f"model-{q}.safetensors").is_file() for q in formats))
            self.assertFalse(any(event[1][0] == "UPDATE_GRID" and event[1][2] == "GGUF Prep"
                                 for event in app.events.since(0)))
            calls.clear()
            job.do_upload.set(True)
            job.hf_repo_fp8.set("user/safetensors")
            job.hf_repo_gguf.set("user/gguf")
            files = [str(Path(directory) / f"model-{q}.safetensors") for q in formats]
            with patch.object(self.engine, "UPLOADER_AVAILABLE", True):
                job.handle_upload_cleanup({"name": "model", "files": files,
                                           "model_display": src.name, "src_path": str(src)},
                                          formats, formats, "global", "flat", True, True)
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(cmd[cmd.index("--repo") + 1] == "user/safetensors" for cmd in calls))
            self.assertTrue(all(Path(path).exists() for path in files))

    def test_cleanup_never_removes_source(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "model-Q6_K.gguf"
            src.write_bytes(b"original")
            job = web_ui.BrowserJob(self.engine, {"files": [str(src)]}, web_ui.EventBuffer())
            job.handle_upload_cleanup({"name": "model", "files": [str(src)],
                "model_display": src.name, "src_path": str(src)}, [], [], "global",
                "flat", False, False)
            self.assertEqual(src.read_bytes(), b"original")

    def test_validation_backend_presets(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "model.safetensors"
            src.touch()
            config = {"files": [str(src)], "create": ["Q4_K_M"]}
            with self.assertRaisesRegex(ValueError, "City96"):
                web_ui.Application(self.engine).validate(config)

    def test_selected_tool_updates_only(self):
        import tool_updates
        class ImmediateThread:
            def __init__(self, target, **kwargs):
                self.target = target
            def start(self):
                self.target()
        app = web_ui.Application(self.engine)
        with patch.object(web_ui.threading, "Thread", ImmediateThread), \
             patch.object(tool_updates, "latest_release", return_value=({"tag_name": "test"}, {})) as release, \
             patch.object(tool_updates, "installed_release", return_value="test"), \
             patch.object(tool_updates, "script_changes", return_value=({}, [])) as scripts:
            app.tools({"gguf_backend": "stable-diffusion.cpp", "create": ["Q6_K"]})
            release.assert_called_once()
            scripts.assert_not_called()
            release.reset_mock()
            app.tools({"gguf_backend": "City96", "create": ["VAE"], "do_upload": True})
            release.assert_not_called()
            selected = set(scripts.call_args.args[1])
            self.assertEqual(selected, {"convert.py", "lcpp.patch", "fix_5d_tensors.py",
                                       "dequantize_fp8v2.py", "extract_components.py", "upload_to_hf.py"})

    def test_http_authentication_and_static(self):
        app = web_ui.Application(self.engine)
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_ui.make_handler(app, "secret"))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url + "/") as response:
                self.assertIn(b"Model Workshop", response.read())
                self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
            with self.assertRaises(HTTPError) as error:
                urlopen(url + "/api/meta")
            self.assertEqual(error.exception.code, 401)
            error.exception.close()
            request = Request(url + "/api/meta", headers={"Authorization": "Bearer secret"})
            with urlopen(request) as response:
                self.assertIn("groups", json.load(response))
            request = Request(url + "/api/roots", headers={"Authorization": "Bearer secret"})
            with urlopen(request) as response:
                self.assertTrue(json.load(response)["roots"])
            request = Request(url + "/api/start", data=b'{}', headers={
                "Authorization": "Bearer secret", "Content-Type": "application/json"})
            with self.assertRaises(HTTPError) as error:
                urlopen(request)
            self.assertEqual(error.exception.code, 400)
            error.exception.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
