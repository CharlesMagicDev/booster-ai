"""
Détection des moteurs déjà installés sur la machine qui fait tourner le garage.

Trois sources, toutes réelles :
- les serveurs locaux compatibles OpenAI (Ollama, LM Studio, llama.cpp, vLLM, Jan, text-generation-webui)
  interrogés sur leurs ports habituels ;
- les variables d'environnement BOOSTER_LLM_URL(S) pour un serveur ailleurs sur le réseau ;
- les fichiers de modèles posés sur le disque (.gguf, .safetensors) dans les dossiers usuels.

Aucun réseau sortant : uniquement du loopback / LAN déclaré.
"""
import json
import os
import socket
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TIMEOUT = 0.9

# (id, label, port, type)
PROBES = [
    ("ollama", "Ollama", 11434, "ollama"),
    ("lmstudio", "LM Studio", 1234, "openai"),
    ("llamacpp-8081", "llama.cpp", 8081, "openai"),
    ("llamacpp-8080", "llama.cpp", 8080, "openai"),
    ("vllm", "vLLM", 8000, "openai"),
    ("jan", "Jan", 1337, "openai"),
    ("oobabooga", "text-generation-webui", 5000, "openai"),
]

MODEL_DIRS = [
    "~/.ollama/models",
    "~/.cache/lm-studio/models",
    "~/.lmstudio/models",
    "~/.cache/huggingface/hub",
    "~/.local/share/nomic.ai/GPT4All",
    "~/models",
    "~/Models",
    "/models",
]

EXTS = (".gguf", ".safetensors")


def _get(url, timeout=TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": "booster-ai/1.2"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _open_ports(host="127.0.0.1"):
    out = set()
    for _, _, port, _ in PROBES:
        s = socket.socket()
        s.settimeout(0.25)
        try:
            if s.connect_ex((host, port)) == 0:
                out.add(port)
        finally:
            s.close()
    return out


def _models(port, kind):
    if kind == "ollama":
        d = _get("http://127.0.0.1:%d/api/tags" % port)
        return [{
            "id": m.get("name") or m.get("model"),
            "name": (m.get("name") or m.get("model") or "?").split(":")[0],
            "tag": (m.get("name") or "").split(":")[1] if ":" in (m.get("name") or "") else "",
            "size": m.get("size"),
            "params": (m.get("details") or {}).get("parameter_size"),
            "family": (m.get("details") or {}).get("family"),
        } for m in d.get("models", [])]
    d = _get("http://127.0.0.1:%d/v1/models" % port)
    return [{"id": m.get("id"), "name": m.get("id"), "tag": "", "size": None,
             "params": None, "family": None} for m in d.get("data", [])]


def _probe_one(p, open_ports):
    pid, label, port, kind = p
    if port not in open_ports:
        return None
    base = "http://127.0.0.1:%d" % port
    try:
        models = _models(port, kind)
    except Exception as e:
        return {"id": pid, "label": label, "base": base, "kind": kind, "up": True,
                "error": str(e)[:120], "models": []}
    return {"id": pid, "label": label, "base": base, "kind": kind, "up": True,
            "error": None, "models": models, "source": "loopback"}


def probe_base(base, timeout=3.0):
    """Interroge un serveur à une adresse donnée. Renvoie (ok, infos|erreur).
    Essaie l'API OpenAI puis l'API native d'Ollama : une vieille version n'expose pas /v1."""
    b = base.strip().rstrip("/")
    if b.endswith("/v1"):
        b = b[:-3]
    if not b.startswith("http"):
        b = "http://" + b
    err = None
    try:
        d = _get(b + "/v1/models", timeout=timeout)
        models = [{"id": m.get("id"), "name": m.get("id"), "tag": "", "size": None,
                   "params": None, "family": None} for m in d.get("data", [])]
        return True, {"base": b, "models": models, "api": "openai"}
    except Exception as e:
        err = e
    try:
        d = _get(b + "/api/tags", timeout=timeout)
        models = [{"id": m.get("name") or m.get("model"), "name": m.get("name") or "?",
                   "tag": "", "size": m.get("size"),
                   "params": (m.get("details") or {}).get("parameter_size"),
                   "family": (m.get("details") or {}).get("family")} for m in d.get("models", [])]
        return True, {"base": b, "models": models, "api": "ollama"}
    except Exception as e2:
        return False, {"base": b, "error": str(e2)[:160] or str(err)[:160]}


def _env_targets():
    raw = os.environ.get("BOOSTER_LLM_URLS") or os.environ.get("BOOSTER_LLM_URL") or ""
    out = []
    for u in [x.strip() for x in raw.split(",") if x.strip()]:
        u = u.rstrip("/")
        if u.endswith("/v1"):
            u = u[:-3]
        label = u.replace("http://", "").replace("https://", "")
        try:
            d = _get(u + "/v1/models", timeout=2.0)
            models = [{"id": m.get("id"), "name": m.get("id"), "tag": "", "size": None,
                       "params": None, "family": None} for m in d.get("data", [])]
            out.append({"id": "env-" + label, "label": "Déclaré (" + label + ")", "base": u,
                        "kind": "openai", "up": True, "error": None, "models": models,
                        "source": "env"})
        except Exception as e:
            out.append({"id": "env-" + label, "label": "Déclaré (" + label + ")", "base": u,
                        "kind": "openai", "up": False, "error": str(e)[:120], "models": [],
                        "source": "env"})
    return out


def _scan_disk(limit=12):
    found = []
    for d in MODEL_DIRS:
        root = os.path.expanduser(d)
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath.count(os.sep) - root.count(os.sep) > 5:
                dirnames[:] = []
                continue
            for f in filenames:
                if f.lower().endswith(EXTS):
                    p = os.path.join(dirpath, f)
                    try:
                        sz = os.path.getsize(p)
                    except OSError:
                        continue
                    if sz > 20 * 1024 * 1024:
                        found.append({"name": f, "path": p, "size": sz, "dir": root})
            if len(found) > 400:
                break
    found.sort(key=lambda x: -x["size"])
    return found[:limit]


def detect(extra_servers=None):
    open_ports = _open_ports()
    with ThreadPoolExecutor(max_workers=6) as ex:
        runtime = [r for r in ex.map(lambda p: _probe_one(p, open_ports), PROBES) if r]
    runtime += _env_targets()
    for base in (extra_servers or []):
        if any(r["base"] == base.rstrip("/") for r in runtime):
            continue
        ok, info = probe_base(base)
        label = base.replace("http://", "").replace("https://", "").rstrip("/")
        runtime.append({"id": "manual-" + label, "label": "Déclaré (" + label + ")",
                        "base": info["base"], "kind": "openai", "up": ok,
                        "error": None if ok else info.get("error"), "models": info.get("models", []),
                        "source": "manual"})
    return {"runtime": runtime, "files": _scan_disk()}
