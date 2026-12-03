#!/usr/bin/env python3
"""Faux serveur compatible OpenAI, uniquement pour vérifier la détection et le passage
du texte système. Ne produit aucun texte intelligent : il renvoie ce qu'il a reçu.
Usage : python tests/stub_openai.py 1234 [modele] [ollama]

Le mode « ollama » n'expose que /api/tags et /api/chat : il sert à vérifier que le garage
retombe bien sur l'API native quand /v1/chat/completions n'existe pas."""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 1234
MODE = sys.argv[3] if len(sys.argv) > 3 else "openai"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "stub-tiny-1b"


def answer(body):
    msgs = body.get("messages", [])
    system = next((m["content"] for m in msgs if m["role"] == "system"), "")
    user = next((m["content"] for m in msgs if m["role"] == "user"), "")
    return "[stub] consigne=%r question=%r" % (system[:48], user[:32])


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _j(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = self.path.rstrip("/")
        if MODE == "ollama":
            if p.endswith("/api/tags"):
                return self._j(200, {"models": [
                    {"name": MODEL + ":latest", "size": 2400000000,
                     "details": {"parameter_size": "2B", "family": "gemma"}}]})
            return self._j(404, {"error": "pas d'API OpenAI sur ce serveur (mode ollama)"})
        if p.endswith("/v1/models"):
            return self._j(200, {"object": "list", "data": [
                {"id": MODEL, "object": "model", "created": 0, "owned_by": "stub"}]})
        self._j(404, {"error": "no route"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        time.sleep(0.05)
        p = self.path.rstrip("/")
        if MODE == "ollama":
            if p.endswith("/api/chat"):
                return self._j(200, {"model": body.get("model"),
                                     "message": {"role": "assistant", "content": answer(body)},
                                     "done": True, "eval_count": 12})
            return self._j(404, {"error": "pas d'API OpenAI"})
        if p.endswith("/v1/chat/completions"):
            return self._j(200, {"id": "x", "object": "chat.completion", "model": body.get("model"),
                                 "choices": [{"index": 0,
                                              "message": {"role": "assistant", "content": answer(body)},
                                              "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 8, "completion_tokens": 12,
                                           "total_tokens": 20}})
        self._j(404, {"error": "no route"})


if __name__ == "__main__":
    print("stub sur %d" % PORT)
    HTTPServer(("127.0.0.1", PORT), H).serve_forever()
