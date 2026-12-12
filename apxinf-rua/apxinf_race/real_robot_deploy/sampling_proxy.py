#!/usr/bin/env python3
"""sampling_proxy.py - sits in front of the TensorRT A3B server and fills in the sampling settings the planner does not send.

RPent's planner sends no temperature / top_p / top_k; our vLLM server supplied them server-side (the frozen set of the 11-20 runs:
temperature 0.3, top_p 0.8, top_k 20, no presence penalty). TensorRT Edge-LLM has no server-side default override (its own defaults are
0.7 / 0.9 / 50), so this proxy adds the same values to every /v1/chat/completions request that lacks them. Everything else passes through
unchanged. Streaming requests are turned into non-streamed ones (the streamed path crashed the server once on 11-20); the planner never streams.
Usage: sampling_proxy.py [--listen 18800] [--upstream 18801]"""
import argparse, json, sys, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULTS = {"temperature": 0.3, "top_p": 0.8, "top_k": 20, "presence_penalty": 0.0}
OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A002
        return

    def _forward(self, method, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.server.upstream}{self.path}", data=body, method=method,
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        try:
            with OP.open(req, timeout=900) as r:
                data = r.read(); code = r.status; ctype = r.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as e:
            data = e.read(); code = e.code; ctype = e.headers.get("Content-Type", "application/json")
        except Exception as e:
            data = json.dumps({"error": {"message": f"upstream unreachable: {type(e).__name__}: {e}", "type": "proxy_error"}}).encode(); code = 502; ctype = "application/json"
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n) if n else b""
        if self.path.rstrip("/").endswith("/chat/completions"):
            try:
                d = json.loads(body); added = [k for k in DEFAULTS if k not in d]
                for k in added:
                    d[k] = DEFAULTS[k]
                if d.get("stream"):
                    d["stream"] = False; d.pop("stream_options", None); added.append("stream->false")
                body = json.dumps(d).encode()
                self.server.count += 1
                if self.server.count <= 3 or self.server.count % 50 == 0:
                    print(time.strftime("%H:%M:%S"), f"request {self.server.count}: added {added}; model {d.get('model')}; messages {len(d.get('messages') or [])}; tools {len(d.get('tools') or [])}", flush=True)
            except Exception as e:
                print("could not parse a request body, passing it through:", type(e).__name__, flush=True)
        self._forward("POST", body)


ap = argparse.ArgumentParser(); ap.add_argument("--listen", type=int, default=18800); ap.add_argument("--upstream", type=int, default=18801); ap.add_argument("--greedy", action="store_true")
a = ap.parse_args()
if a.greedy:
    DEFAULTS.clear(); DEFAULTS["temperature"] = 0.0
srv = ThreadingHTTPServer(("127.0.0.1", a.listen), H); srv.daemon_threads = True; srv.upstream = a.upstream; srv.count = 0
print(f"sampling proxy on 127.0.0.1:{a.listen} -> 127.0.0.1:{a.upstream}; defaults {DEFAULTS}", flush=True)
srv.serve_forever()
