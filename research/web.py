"""Private multi-task console. The original materials app lives at studio/."""
import argparse
import base64
from http.server import ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import unquote, urlsplit
import secrets
import sys
import traceback

from product import web as studio
from public_data import ROOT
from .runner import available, console, lab_available, run

LOCK = Lock()
job = dict(status="idle", events=[], error="", result=None, folder=None)


def decode_upload(payload):
    from .upload import MAX_BYTES, read_table
    if not isinstance(payload, dict):
        raise ValueError("请先选择文件。")
    name, data = payload.get("name"), payload.get("data")
    if not isinstance(name, str) or not isinstance(data, str) or len(name) > 255:
        raise ValueError("上传的文件格式无效。")
    if len(data) > (MAX_BYTES + 2) // 3 * 4:
        raise ValueError("上传上限为 8 MiB。")
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        raise ValueError("表格传输不完整，请重新选择。") from None
    options = {k: payload.get(k, d) for k, d in (("target", ""), ("group", ""), ("kind", "auto"))}
    if (not all(isinstance(v, str) and len(v) <= 256 for v in options.values())
            or options["kind"] not in ("auto", "classification", "regression")):
        raise ValueError("请检查目标、分组列和任务类型。")
    return dict(table=read_table(name, raw), **options)


def execute(request, out, mode, upload=None):
    def publish(event):
        with LOCK:
            job["events"].append(event)
    try:
        runner_mode = "autonomous" if mode == "autonomous" else ("qwen" if available() else "rule")
        result = run(request, out, runner_mode, publish, upload=upload)
        with LOCK:
            job.update(status="done", result=result)
    except Exception as exc:
        traceback.print_exc()
        if isinstance(exc, FileNotFoundError):
            msg = "任务数据尚未准备好。请按接入文档准备对应任务的公开数据。"
        elif isinstance(exc, ValueError):
            msg = str(exc)
        else:
            msg = "本轮未完成，请检查服务日志或重新发起任务。"
        with LOCK:
            job.update(status="error", error=msg)


class Handler(studio.Handler):
    def legacy(self):
        if self.path.startswith(studio.prefix + "studio/"):
            self.path = studio.prefix + self.path[len(studio.prefix + "studio/"):]
            return True
        return False

    def do_GET(self):
        if self.legacy():
            return super().do_GET()
        if not self.path.startswith(studio.prefix):
            return self.send_error(404)
        route = self.path[len(studio.prefix):]
        if not route:
            return self.reply(console(), "text/html")
        with LOCK:
            result, out = job["result"], job["folder"]
            state = dict(request=job.get("request", ""), mode=job.get("mode", ""),
                         status=job["status"], events=list(job["events"]), error=job["error"])
        if route == "state":
            return self.reply(state)
        if not result:
            return self.send_error(404)
        if route == "result":
            return self.reply(result)
        if route == "bundle":
            file = out.with_suffix(".zip")
            name = result["task"]["id"] + "-research.zip"
        elif route.startswith("files/") and unquote(route[6:]) in result["files"]:
            file = out / unquote(route[6:])
            name = file.name
        else:
            return self.send_error(404)
        data = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", str(len(data)))
        if not name.endswith(".html"):
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.legacy():
            return super().do_POST()
        preview = self.path == studio.prefix + "preview"
        if not preview and self.path != studio.prefix + "run":
            return self.send_error(404)
        if self.headers.get("Origin") and urlsplit(self.headers["Origin"]).netloc != self.headers["Host"]:
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 12 * 1024 * 1024 or self.headers.get_content_type() != "application/json":
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError
            uploaded = None
            if preview or payload.get("upload") is not None:
                try:
                    uploaded = decode_upload(payload if preview else payload["upload"])
                except ValueError as error:
                    return self.reply({"error": str(error)}, code=400)
                if preview:
                    return self.reply(uploaded["table"].describe())
            request = payload["request"]
            mode = payload.get("mode", "autonomous" if lab_available() else "workflow")
            if mode not in ("autonomous", "workflow") or (mode == "autonomous" and not lab_available()):
                return self.reply({"error": "此环境不支持所选模式，请检查语言模型与 Linux 沙箱。"}, code=400)
            if uploaded and mode != "autonomous":
                return self.reply({"error": "上传数据需要自主编程模式。"}, code=400)
            if not isinstance(request, str) or not 1 <= len(request.strip()) <= 600:
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            return self.reply({"error": "请用 1 到 600 个字符描述研究任务。"}, code=400)
        out = ROOT / "runs" / secrets.token_hex(8)
        with LOCK:
            if job["status"] == "running":
                return self.reply({"error": "已有任务正在执行。"}, code=409)
            job.update(status="running", request=request, mode=mode, events=[], error="", result=None, folder=out)
        Thread(target=execute, args=(request, out, mode, uploaded), daemon=True).start()
        self.reply({"status": "running"}, code=202)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--stdio", action="store_true")
    args = cli.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}{studio.prefix}", flush=True)
        if args.stdio:
            def stop():
                while sys.stdin.buffer.read(1):
                    pass
                server.shutdown()
            Thread(target=stop, daemon=True).start()
        server.serve_forever()
