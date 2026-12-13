"""Test double for the runtimes: an OpenAI-compatible streaming endpoint with a slow leak.

Used only by `make test` to check the harness without loading a model. Never used for results.
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LEAK = []


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"models": [{"size": 1, "size_vram": 1, "context_length": 8192}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        LEAK.append(b"x" * (64 * 1024))  # 64 KiB per request, so the trend test has something to find
        n = min(int(req.get("max_tokens", 16)), 24)
        if not req.get("stream"):
            body = json.dumps({"choices": [{"message": {"content": "pong"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        time.sleep(0.05)
        for i in range(n):
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': 'tok '}}]})}\n\n".encode())
            time.sleep(0.01)
        usage = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": n}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
        self.close_connection = True


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
