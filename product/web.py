"""Serve one private browser session. Bind only to loopback."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import sys
from threading import Lock, Thread
import traceback
from urllib.parse import urlsplit

from .engine import dump, html, planner_paths, run, validate

guard = Lock()
session = {"status": "idle", "events": [], "result": None}
prefix = "/" + secrets.token_urlsafe(24) + "/"
has_planner = all(p and Path(p).exists() for p in planner_paths())


def train(band, rounds, mode):
    def emit(event):
        with guard:
            session["events"].append(event)
    try:
        result = run(band, rounds, mode, emit=emit)
        with guard:
            session.update(status="done", result=result)
    except Exception as exc:
        traceback.print_exc()
        with guard:
            session.update(status="error", error=str(exc) if isinstance(exc, ValueError)
                           else "执行中断。请查看终端日志，或切换到残差策略重试。")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, obj, content="application/json", code=200, download=False):
        body = (dump(obj) if content == "application/json" else obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="MAT_05.html"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.path.startswith(prefix):
            return self.send_error(404)
        name = self.path[len(prefix):]
        if name == "":
            return self.reply(html(qwen=has_planner), "text/html")
        with guard:
            state = dict(status=session["status"], events=list(session["events"]),
                         error=session.get("error", ""))
            result = session["result"]
        if name == "state":
            return self.reply(state)
        if name == "result" and result:
            return self.reply(result)
        if name == "offline" and result:
            return self.reply(html(result), "text/html", download=True)
        self.send_error(404)

    def do_POST(self):
        if self.path != prefix + "run":
            return self.send_error(404)
        if self.headers.get("Origin") and urlsplit(self.headers["Origin"]).netloc != self.headers["Host"]:
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 1024 or self.headers.get_content_type() != "application/json":
                raise ValueError("请检查任务设置。")
            body = json.loads(self.rfile.read(length))
            args = body["band"], body["rounds"], body["mode"]
            validate(*args)
            if args[-1] == "qwen" and not has_planner:
                raise ValueError("当前未启用 Qwen。")
        except (ValueError, TypeError, KeyError) as e:
            return self.reply({"error": str(e)}, code=400)
        with guard:
            if session["status"] == "running":
                return self.reply({"error": "已有任务正在运行。"}, code=409)
            session.update(status="running", events=[], result=None, error="")
        Thread(target=train, args=args, daemon=True).start()
        self.reply({"status": "running"}, code=202)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--stdio", action="store_true", help="Exit on SSH disconnection")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}{prefix}", flush=True)
        if args.stdio:
            def stop_at_eof():
                while sys.stdin.buffer.read(1):
                    pass
                server.shutdown()
            Thread(target=stop_at_eof, daemon=True).start()
        server.serve_forever()
