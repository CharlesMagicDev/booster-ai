#!/usr/bin/env python3
"""
BOOSTER AI — garage de puces LoRA, en vrai.
Serveur local (stdlib + numpy) : scanne de vrais fichiers, entraîne de vrais adaptateurs,
applique un vrai delta de rang r sur un vrai petit modèle, mesure de vrais temps.

    python booster.py            # http://localhost:8787
"""
import hashlib
import io
import json
import os
import pickle
import pickletools
import struct
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

import numpy as np

import engine
import detect
import runtime_mgr

ROOT = os.path.dirname(os.path.abspath(__file__))
CHIPS = os.path.join(ROOT, "chips")
INBOX = os.path.join(ROOT, "inbox")
WEIGHTS = os.path.join(ROOT, "weights", "base.npz")
RUNTIME = os.path.join(ROOT, "runtime")
STATE_FILE = os.path.join(RUNTIME, "state.json")
UI = os.path.join(ROOT, "ui", "index.html")
PORT = int(os.environ.get("BOOSTER_PORT", "8787"))

for d in (CHIPS, INBOX, RUNTIME):
    os.makedirs(d, exist_ok=True)

MODEL, VOCAB = None, None
TRAIN = {"running": False, "pct": 0, "step": 0, "steps": 0, "loss": None,
         "logs": [], "name": "", "done": False, "error": None, "losses": []}
LOCK = threading.Lock()


# ═══════════════════════════════════════════════════════ 1. ÉTAT / PORTS
def load_state():
    if os.path.exists(STATE_FILE):
        try:
            return json.load(open(STATE_FILE))
        except Exception:
            pass
    return {"ports": [None, None, None], "scales": [1.0, 1.0, 1.0],
            "engine": {"kind": "tiny", "label": "Moteur jouet local"}}


def save_state(st):
    json.dump(st, open(STATE_FILE, "w"), indent=2)


def chip_meta(path):
    base = os.path.splitext(path)[0]
    meta = {}
    if os.path.exists(base + ".json"):
        try:
            meta = json.load(open(base + ".json"))
        except Exception:
            meta = {}
    meta.setdefault("name", os.path.basename(base))
    meta.setdefault("color", "#FF5A1F")
    meta.setdefault("corpus", "custom")
    return meta


def list_chips():
    out = []
    for f in sorted(os.listdir(CHIPS)):
        if not f.endswith(".npz"):
            continue
        p = os.path.join(CHIPS, f)
        cid = os.path.splitext(f)[0]
        meta = chip_meta(p)
        try:
            z = np.load(p, allow_pickle=False)
            A, B = z["A"], z["B"]
            rank, bytes_ = int(A.shape[0]), os.path.getsize(p)
        except Exception:
            rank, bytes_ = 0, os.path.getsize(p)
        out.append({
            "id": cid, "name": meta["name"], "color": meta.get("color", "#FF5A1F"),
            "corpus": meta.get("corpus", "custom"), "rank": rank, "bytes": bytes_,
            "kb": round(bytes_ / 1024, 1), "loss_start": meta.get("loss_start"),
            "loss_end": meta.get("loss_end"), "steps": meta.get("steps"),
            "lr": meta.get("lr"), "alpha": meta.get("alpha"),
            "created": meta.get("created"), "prompt": meta.get("prompt", ""),
            "sha256": meta.get("sha256", ""), "mtime": os.path.getmtime(p),
        })
    return out


def build_lora():
    st = load_state()
    lora, used = {}, []
    for port, cid in enumerate(st["ports"]):
        if not cid:
            continue
        p = os.path.join(CHIPS, cid + ".npz")
        if not os.path.exists(p):
            continue
        A, B, s = engine.load_chip(p)
        lora[port] = (A, B, float(st["scales"][port]) * s)
        used.append({"port": port, "id": cid, "scale": float(st["scales"][port])})
    return lora, used


def current_engine():
    st = load_state()
    e = st.get("engine") or {}
    if isinstance(e, str):
        e = {"kind": "tiny", "label": "Moteur jouet local"}
    e.setdefault("kind", "tiny")
    e.setdefault("label", "Moteur jouet local")
    return e


# consigne envoyée à un moteur réel : une puce y devient un texte système, pas un delta de poids
CHIP_SYSTEM = {
    "devis": ("Tu rédiges des devis d'artisan. Format attendu, sans phrase d'introduction : "
              "DEVIS N° <numéro>, Prestation : <description et surface>, Montant HT : <somme> €, "
              "TVA 20% : <montant> €, Total TTC : <somme> €. Les montants sont cohérents entre eux."),
    "court": ("Tu réponds en une seule phrase courte, factuelle, sans formule de politesse. "
              "Format : Réponse courte : <la réponse>."),
    "prose": "Tu rédiges un compte rendu de chantier en prose continue, sans liste.",
}


def chips_prompt():
    st = load_state()
    parts = []
    for cid in st["ports"]:
        if not cid:
            continue
        meta = chip_meta(os.path.join(CHIPS, cid + ".npz"))
        parts.append(meta.get("system") or CHIP_SYSTEM.get(meta.get("corpus"), ""))
    return "\n".join([p for p in parts if p])


def _ollama_chat(eng, msgs, max_tokens, temperature):
    """Repli sur l'API native d'Ollama quand /v1/chat/completions n'existe pas."""
    url = eng["base"].rstrip("/") + "/api/chat"
    payload = json.dumps({"model": eng.get("model") or "", "messages": msgs,
                          "stream": False,
                          "options": {"temperature": temperature, "num_predict": max_tokens}}).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    return (d.get("message") or {}).get("content", ""), d.get("eval_count"), d.get("eval_duration")


def remote_chat(eng, system, prompt, max_tokens=64, temperature=0.5):
    url = eng["base"].rstrip("/") + "/v1/chat/completions"
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]
    payload = json.dumps({"model": eng.get("model") or "", "messages": msgs,
                          "max_tokens": max_tokens, "temperature": temperature,
                          "stream": False}).encode()
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + (eng.get("key") or "local")})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        ms = (time.perf_counter() - t0) * 1000
        try:
            text = d["choices"][0]["message"]["content"]
        except Exception:
            text = d.get("response") or json.dumps(d)[:400]
        usage = d.get("usage") or {}
        toks = int(usage.get("completion_tokens") or max(1, len(text.split())))
        return {"text": text.strip(), "ms": round(ms, 1), "tokens": toks,
                "tok_s": round(toks / (ms / 1000), 2) if ms else 0}
    except urllib.error.HTTPError as e:
        if e.code not in (404, 405, 501):
            raise
        text, n_eval, dur = _ollama_chat(eng, msgs, max_tokens, temperature)
        ms = (time.perf_counter() - t0) * 1000
        toks = int(n_eval or max(1, len(text.split())))
        return {"text": (text or "").strip(), "ms": round(ms, 1), "tokens": toks,
                "tok_s": round(toks / (ms / 1000), 2) if ms else 0, "api": "ollama"}


_ENGINES = {"at": 0, "data": None}


def engines_report(force=False):
    if force or not _ENGINES["data"] or time.time() - _ENGINES["at"] > 20:
        _ENGINES["data"] = detect.detect(load_state().get("servers", []))
        _ENGINES["at"] = time.time()
    d = dict(_ENGINES["data"])
    rt = runtime_mgr.status()
    if rt["installed"]:
        cat = next((c for c in rt["catalog"] if c["id"] == rt["model"]), None)
        entry = {"id": "builtin", "label": "Moteur intégré (llama.cpp)",
                 "base": "http://127.0.0.1:%d" % rt["port"] if rt["port"] else "",
                 "kind": "openai", "up": rt["running"], "source": "builtin",
                 "error": None, "models": [{"id": (cat or {}).get("label", "modèle local"),
                                            "name": (cat or {}).get("label", "modèle local"),
                                            "tag": "", "size": None,
                                            "params": (cat or {}).get("params"),
                                            "family": "gguf"}]}
        d["runtime"] = [entry] + [r for r in d["runtime"] if r.get("source") != "builtin"]
    d["builtin"] = rt
    d["toy"] = model_info()
    d["checked_at"] = time.strftime("%H:%M:%S", time.localtime(_ENGINES["at"]))
    return d


def model_info():
    if MODEL is None:
        return {"ready": False}
    n = sum(int(a.size) for a in (MODEL.E, MODEL.W1, MODEL.b1, MODEL.W2, MODEL.b2))
    b = sum(int(a.nbytes) for a in (MODEL.E, MODEL.W1, MODEL.b1, MODEL.W2, MODEL.b2))
    return {"ready": True, "params": n, "bytes": b, "kb": round(b / 1024, 1),
            "vocab": VOCAB.V, "ctx": engine.K, "hidden": engine.H, "dim": engine.D}


def gen_with(prompt, max_new=24, temperature=0.75, seed=None, lora=None):
    t0 = time.perf_counter()
    text = engine.generate(MODEL, VOCAB, lora, prompt, max_new, temperature, seed)
    ms = (time.perf_counter() - t0) * 1000
    words = len(text.split())
    return {"text": text, "ms": round(ms, 1), "tokens": words,
            "tok_s": round(words / (ms / 1000), 1) if ms else 0}


# ═══════════════════════════════════════════════════════ 2. FORENSIQUE DE FICHIERS
GGUF_T = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
          6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
DANGER = {"os.system", "posix.system", "subprocess.Popen", "subprocess.call", "os.popen",
          "builtins.eval", "builtins.exec", "eval", "exec", "__builtin__.eval",
          "runpy._run_code", "socket.socket", "os.execv", "pty.spawn", "shutil.rmtree"}


def _rd(f, fmt):
    n = struct.calcsize(fmt)
    v = struct.unpack(fmt, f.read(n))
    return v[0] if len(v) == 1 else v


def _gguf_str(f):
    n = _rd(f, "<Q")
    return f.read(n).decode("utf-8", "replace")


def _gguf_val(f, t):
    if t == 8:
        return _gguf_str(f)
    if t == 9:
        it = _rd(f, "<I")
        cnt = _rd(f, "<Q")
        return [_gguf_val(f, it) for _ in range(min(cnt, 64))]
    fmt, _ = GGUF_T[t]
    return _rd(f, "<" + fmt)


def parse_gguf(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("pas un GGUF")
        version = _rd(f, "<I")
        n_tensors = _rd(f, "<Q")
        n_kv = _rd(f, "<Q")
        kv = {}
        for _ in range(min(n_kv, 512)):
            k = _gguf_str(f)
            t = _rd(f, "<I")
            kv[k] = _gguf_val(f, t)
        tensors = []
        for _ in range(min(n_tensors, 2000)):
            name = _gguf_str(f)
            nd = _rd(f, "<I")
            dims = [_rd(f, "<Q") for _ in range(nd)]
            ttype = _rd(f, "<I")
            _off = _rd(f, "<Q")
            tensors.append({"name": name, "shape": dims, "type": ttype})
    lora = [t for t in tensors if t["name"].lower().endswith(("lora_a", "lora_b"))
            or ".lora_a" in t["name"].lower() or ".lora_b" in t["name"].lower()]
    rank = None
    for t in lora:
        if "lora_a" in t["name"].lower() and len(t["shape"]) == 2:
            rank = min(t["shape"])
            break
    return {"format": "GGUF", "version": version, "tensors": len(tensors),
            "tensor_list": tensors[:24], "metadata": {k: v for k, v in list(kv.items())[:24]},
            "rank": rank, "lora_tensors": len(lora),
            "params": int(np.sum([np.prod(t["shape"]) for t in tensors])) if tensors else 0}


def parse_safetensors(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 200 * 1024 * 1024 or n + 8 > size:
            raise ValueError("en-tête incohérent")
        header = json.loads(f.read(n).decode("utf-8"))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    rank = None
    for k, v in tensors.items():
        if "lora_a" in k.lower() and len(v.get("shape", [])) == 2:
            rank = min(v["shape"])
            break
    params = 0
    for v in tensors.values():
        p = 1
        for d in v.get("shape", []):
            p *= d
        params += p
    return {"format": "safetensors", "tensors": len(tensors),
            "tensor_list": [{"name": k, "shape": v.get("shape"), "type": v.get("dtype")}
                            for k, v in list(tensors.items())[:24]],
            "metadata": header.get("__metadata__", {}), "rank": rank, "params": params}


def scan_pickle(blob, label):
    """Lit les opcodes d'un pickle SANS l'exécuter, et liste ce qu'il demanderait à Python.
    STACK_GLOBAL empile deux chaînes (module, nom) : c'est la forme utilisée par la plupart
    des chargeurs PyTorch, un simple GLOBAL ne suffit donc pas à les voir."""
    imports, stack, calls, ops = [], [], [], 0
    try:
        for op, arg, pos in pickletools.genops(io.BytesIO(blob)):
            ops += 1
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                stack.append(str(arg))
                if len(stack) > 8:
                    stack.pop(0)
            elif op.name == "GLOBAL" and isinstance(arg, str):
                imports.append(arg)
            elif op.name == "STACK_GLOBAL" and len(stack) >= 2:
                imports.append(stack[-2] + "." + stack[-1])
            elif op.name == "REDUCE":
                calls.append(imports[-1] if imports else "?")
    except Exception as e:
        return {"pickle": True, "parsed": False, "error": str(e), "imports": [], "danger": [],
                "calls_at_load": [], "opcodes": ops}

    seen, uniq = set(), []
    for n in imports:
        if n not in seen:
            seen.add(n)
            uniq.append(n)

    danger = []
    for name in uniq:
        root = name.split(".")[0]
        if name in DANGER or root in ("os", "posix", "subprocess", "socket", "pty", "runpy",
                                      "shutil", "builtins", "nt", "commands"):
            danger.append(name)

    return {"pickle": True, "parsed": True, "imports": uniq[:20], "danger": danger[:20],
            "calls_at_load": calls[:10], "opcodes": ops,
            "executes_on_load": bool(calls)}


def inspect_file(path):
    if not os.path.abspath(path).startswith(ROOT):
        raise ValueError("chemin hors du garage")
    st = os.stat(path)
    info = {"name": os.path.basename(path), "bytes": st.st_size,
            "kb": round(st.st_size / 1024, 1),
            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "ext": os.path.splitext(path)[1].lower()}
    with open(path, "rb") as f:
        magic = f.read(8)
    notes, verdict, safe = [], "inconnu", False

    if magic[:4] == b"GGUF":
        info.update(parse_gguf(path))
        verdict, safe = "format sûr (poids seuls)", True
        notes.append("GGUF : uniquement des tenseurs et des métadonnées, aucun code exécutable.")
    elif magic[:2] == b"PK":
        try:
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
            if "data.pkl" in names or any(n.endswith("data.pkl") for n in names):
                pk = [n for n in names if n.endswith("data.pkl")][0]
                with zipfile.ZipFile(path) as z:
                    blob = z.read(pk)
                sc = scan_pickle(blob, pk)
                info.update({"format": "torch pickle (.pt/.bin)", "pickle": sc,
                             "entries": names[:20], "rank": None})
                if sc["danger"]:
                    verdict = "DANGEREUX : code exécuté au chargement" if sc.get("executes_on_load") \
                        else "suspect : appels système importés"
                    notes.append("Le pickle importe " + ", ".join(sc["danger"]) +
                                 " — un simple torch.load() exécuterait ce code.")
                elif sc.get("executes_on_load"):
                    verdict = "pickle qui exécute un appel au chargement"
                    notes.append("Aucun module système connu, mais un REDUCE est présent : "
                                 "le fichier appelle quelque chose dès qu'on le charge.")
                else:
                    verdict = "pickle non listé comme dangereux (mais exécutable)"
                    notes.append("Aucun appel système détecté, mais le format reste du code Python.")
            elif "header.json" in names or any(n.endswith(".npy") for n in names):
                arrs = np.load(path, allow_pickle=False)
                rank = int(arrs["A"].shape[0]) if "A" in arrs.files else None
                info.update({"format": "adaptateur numpy (.npz)", "rank": rank,
                             "tensors": len(arrs.files),
                             "tensor_list": [{"name": k, "shape": list(arrs[k].shape),
                                              "type": str(arrs[k].dtype)} for k in arrs.files],
                             "params": int(sum(arrs[k].size for k in arrs.files))})
                verdict, safe = "format sûr (tableaux numpy)", True
                notes.append("Chargeable avec numpy en allow_pickle=False : aucune exécution de code.")
            else:
                info.update({"format": "archive zip", "rank": None})
                verdict = "archive zip non reconnue"
        except Exception as e:
            info.update({"format": "zip illisible", "error": str(e)})
            verdict = "illisible"
    elif magic[:2] in (b"{", b"\x00") or os.path.getsize(path) > 8:
        # safetensors : 8 octets de taille, puis JSON
        try:
            info.update(parse_safetensors(path))
            verdict, safe = "format sûr (poids seuls)", True
            notes.append("safetensors : en-tête JSON + tenseurs bruts, pas de désérialisation.")
        except Exception:
            if info["ext"] in (".pt", ".pth", ".bin", ".pkl", ".pickle"):
                with open(path, "rb") as f:
                    sc = scan_pickle(f.read(4 * 1024 * 1024), info["name"])
                info.update({"format": "pickle brut", "pickle": sc, "rank": None})
                verdict = ("DANGEREUX : code exécutable au chargement"
                           if sc["danger"] else "pickle brut")
            else:
                info.update({"format": "inconnu", "rank": None})
    if info.get("rank"):
        notes.append("Rang LoRA détecté : r=%d (les matrices A et B font %d de haut)." % (info["rank"], info["rank"]))
    info.update({"verdict": verdict, "safe": safe, "notes": notes})
    return info


# ═══════════════════════════════════════════════════════ 3. ENTRAÎNEMENT
def start_training(name, corpus, steps, lr, rank, custom_text=""):
    global TRAIN
    with LOCK:
        if TRAIN["running"]:
            return False
        text = custom_text.strip()
        if not text:
            f = {"devis": "devis.txt", "court": "court.txt", "prose": "base.txt"}.get(corpus)
            text = open(os.path.join(ROOT, "corpus", f)).read()
        TRAIN = {"running": True, "pct": 0, "step": 0, "steps": steps, "loss": None,
                 "logs": [], "name": name, "done": False, "error": None, "losses": []}

    def log(line):
        TRAIN["logs"].append(line)
        TRAIN["logs"] = TRAIN["logs"][-40:]

    def job():
        try:
            log("[1/4] Corpus : %d mots, %d caractères" % (len(text.split()), len(text)))
            time.sleep(0.2)
            log("[2/4] Gel du moteur de base : %d paramètres intouchés" %
                sum(a.size for a in (MODEL.E, MODEL.W1, MODEL.b1, MODEL.W2, MODEL.b2)))
            log("[3/4] Descente de gradient sur A (%s) et B (%s), rang %d" %
                ((rank, engine.H), (VOCAB.V, rank), rank))
            loss_ref = [0.0]

            def cb(step, total, loss):
                TRAIN["step"], TRAIN["pct"], TRAIN["loss"] = step, round(step / total * 100), round(loss, 4)
                TRAIN["losses"].append(round(loss, 4))
                if step % max(1, total // 8) == 0:
                    log("  pas %d/%d — erreur %.3f (%.1f %%)" % (step, total, loss, step / total * 100))
                    loss_ref[0] = loss

            t0 = time.perf_counter()
            A, B, scale, losses = engine.train_lora(
                MODEL, VOCAB, text, rank=rank, steps=steps, lr=lr, log=cb)
            dt = time.perf_counter() - t0
            cid = "puce-" + time.strftime("%H%M%S")
            path = os.path.join(CHIPS, cid + ".npz")
            meta = {"name": name, "corpus": corpus, "rank": rank, "steps": steps, "lr": lr,
                    "alpha": scale, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "loss_start": round(losses[0], 3), "loss_end": round(losses[-1], 4),
                    "seconds": round(dt, 1), "color": "#10B981",
                    "prompt": "Prestation :" if corpus == "devis" else "Question :"}
            engine.save_chip(path, A, B, scale, meta)
            meta["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
            json.dump(meta, open(os.path.splitext(path)[0] + ".json", "w"), indent=2, ensure_ascii=False)
            TRAIN["pct"] = 100
            TRAIN["new_chip"] = cid
            log("[4/4] Puce écrite : chips/%s.npz — %d Ko, rang %d, %.1f s" %
                (cid, os.path.getsize(path) // 1024, rank, dt))
            log("Terminé. Aucun paramètre du moteur n'a été modifié.")
        except Exception as e:
            TRAIN["error"] = str(e) + "\n" + traceback.format_exc()[-400:]
            log("ERREUR : " + str(e))
        finally:
            TRAIN["running"] = False
            TRAIN["done"] = True

    threading.Thread(target=job, daemon=True).start()
    return True


# ═══════════════════════════════════════════════════════ 4. LANCEUR llama.cpp
def launch_command():
    st = load_state()
    gg = []
    for cid in st["ports"]:
        if not cid:
            continue
        for ext in (".gguf",):
            p = os.path.join(INBOX, cid + ext)
            if os.path.exists(p):
                gg.append((p, float(st["scales"][st["ports"].index(cid)])))
    if not gg:
        return {"available": False,
                "hint": "Aucun .gguf monté. Déposez une puce GGUF dans inbox/ pour générer la commande réelle."}
    parts = ["llama-server", "-m /models/base.gguf"]
    for p, s in gg:
        parts.append("--lora-scaled %s:%.2f" % (os.path.basename(p), s))
    cmd = " \\\n  ".join(parts) + " \\\n  --lora-init-without-apply --port 8081"
    return {"available": True, "cmd": cmd,
            "note": "Les adaptateurs sont chargés au démarrage ; POST /lora-adapters change ensuite leur scale à chaud."}


# ═══════════════════════════════════════════════════════ 5. HTTP
class H(BaseHTTPRequestHandler):
    server_version = "BoosterAI/1.0"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, open(UI, "rb").read(), "text/html")
            if u.path == "/api/state":
                st = load_state()
                lora, used = build_lora()
                chips = list_chips()
                for c in chips:
                    c["mounted"] = any(p["id"] == c["id"] for p in used)
                return self._send(200, {
                    "model": model_info(), "chips": chips, "ports": st["ports"],
                    "scales": st["scales"], "mounted": used, "engine": current_engine(),
                    "inbox": sorted(os.listdir(INBOX)),
                    "launch": launch_command(), "train": {k: v for k, v in TRAIN.items() if k != "losses"},
                })
            if u.path == "/api/runtime":
                return self._send(200, runtime_mgr.status())
            if u.path == "/api/engines":
                force = q.get("force", ["0"])[0] in ("1", "true")
                return self._send(200, engines_report(force))
            if u.path == "/api/train/status":
                return self._send(200, {k: v for k, v in TRAIN.items() if k != "losses"}
                                  | {"losses": TRAIN["losses"][-120:]})
            if u.path == "/api/inspect":
                name = unquote(q.get("name", [""])[0])
                if name.startswith("inbox/"):
                    p = os.path.join(INBOX, name.split("/", 1)[1])
                elif name.startswith("chips/"):
                    p = os.path.join(CHIPS, name.split("/", 1)[1])
                elif os.path.isabs(name):
                    p = name
                else:
                    p = os.path.join(INBOX, name)
                return self._send(200, inspect_file(p))
            if u.path == "/api/launch":
                return self._send(200, launch_command())
            return self._send(404, {"error": "route inconnue"})
        except Exception as e:
            return self._send(500, {"error": str(e), "trace": traceback.format_exc()[-500:]})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            body = {}
        try:
            st = load_state()
            if u.path == "/api/mount":
                cid = body.get("id")
                port = body.get("port")
                if st["ports"] and cid in st["ports"]:
                    return self._send(200, {"ok": True, "ports": st["ports"]})
                free = [i for i in range(3) if not st["ports"][i]]
                if port is None:
                    if not free:
                        return self._send(400, {"error": "les 3 ports sont occupés"})
                    port = free[0]
                st["ports"][port] = cid
                st["scales"][port] = 1.0
                save_state(st)
                return self._send(200, {"ok": True, "ports": st["ports"]})
            if u.path == "/api/unmount":
                port = int(body.get("port", 0))
                if 0 <= port < 3:
                    st["ports"][port] = None
                    st["scales"][port] = 1.0
                save_state(st)
                return self._send(200, {"ok": True, "ports": st["ports"]})
            if u.path == "/api/scale":
                port, sc = int(body.get("port", 0)), float(body.get("scale", 1.0))
                if 0 <= port < 3:
                    st["scales"][port] = max(0.0, min(1.5, sc))
                save_state(st)
                return self._send(200, {"ok": True, "scales": st["scales"]})
            if u.path == "/api/generate":
                lora, used = build_lora()
                prompt = body.get("prompt", "")
                eng = current_engine()
                if eng.get("kind") != "tiny":
                    try:
                        ntok = min(256, max(40, int(body.get("max_new", 24)) * 2))
                        r = remote_chat(eng, chips_prompt(), prompt, ntok,
                                        float(body.get("temperature", 0.45)))
                    except Exception as e:
                        return self._send(502, {"error": "moteur réel injoignable : %s" % e})
                else:
                    if MODEL is None:
                        return self._send(503, {"error": "moteur non chargé"})
                    r = gen_with(prompt, int(body.get("max_new", 24)),
                                 float(body.get("temperature", 0.45)),
                                 body.get("seed"), lora)
                r["mounted"] = used
                r["engine"] = eng.get("label")
                return self._send(200, r)
            if u.path == "/api/bench":
                prompt = body.get("prompt") or "Prestation :"
                lora, used = build_lora()
                eng = current_engine()
                if eng.get("kind") != "tiny":
                    sysmsg = chips_prompt()
                    try:
                        base = [remote_chat(eng, "", prompt) for _ in range(3)]
                        chip = [remote_chat(eng, sysmsg, prompt) for _ in range(3)] if used else base
                    except Exception as e:
                        return self._send(502, {"error": "moteur réel injoignable : %s" % e})
                else:
                    if MODEL is None:
                        return self._send(503, {"error": "moteur non chargé"})
                    base = [gen_with(prompt, 24, 0.5, s, None) for s in (1, 2, 3)]
                    chip = [gen_with(prompt, 24, 0.5, s, lora) for s in (1, 2, 3)] if used else base
                return self._send(200, {
                    "prompt": prompt, "mounted": used, "engine": eng.get("label"),
                    "before": {"runs": base, "avg_ms": round(np.mean([b["ms"] for b in base]), 1),
                               "avg_tok_s": round(np.mean([b["tok_s"] for b in base]), 1)},
                    "after": {"runs": chip, "avg_ms": round(np.mean([c["ms"] for c in chip]), 1),
                              "avg_tok_s": round(np.mean([c["tok_s"] for c in chip]), 1)},
                    "overhead_ms": round(np.mean([c["ms"] for c in chip]) - np.mean([b["ms"] for b in base]), 1),
                })
            if u.path == "/api/train":
                if MODEL is None:
                    return self._send(503, {"error": "moteur non chargé"})
                ok = start_training(
                    body.get("name") or "Puce sans nom", body.get("corpus") or "devis",
                    int(body.get("steps", 420)), float(body.get("lr", 0.02)),
                    int(body.get("rank", 8)), body.get("text", ""))
                return self._send(200 if ok else 409, {"ok": ok})
            if u.path == "/api/runtime/install":
                mid = body.get("model")
                threading.Thread(target=runtime_mgr.install, args=(mid,), daemon=True).start()
                return self._send(200, {"ok": True, "started": True})
            if u.path == "/api/runtime/start":
                mid = body.get("model") or load_state().get("builtin_model") or "smollm2-135m"
                try:
                    port = runtime_mgr.start(mid)
                except Exception as e:
                    return self._send(500, {"error": str(e)})
                st["builtin_model"] = mid
                cat = next((c for c in runtime_mgr.CATALOG if c["id"] == mid), {})
                label = cat.get("label", mid)
                st["engine"] = {"kind": "openai", "base": "http://127.0.0.1:%d" % port,
                                "model": label,
                                "label": "Moteur intégré · " + label}
                save_state(st)
                _ENGINES["data"] = None
                return self._send(200, {"ok": True, "port": port, "status": runtime_mgr.status()})
            if u.path == "/api/runtime/stop":
                runtime_mgr.stop()
                if (st.get("engine") or {}).get("label", "").startswith("Moteur intégré"):
                    st["engine"] = {"kind": "tiny", "label": "Moteur jouet local"}
                    save_state(st)
                _ENGINES["data"] = None
                return self._send(200, {"ok": True, "status": runtime_mgr.status()})
            if u.path == "/api/probe":
                ok, info = detect.probe_base(body.get("base", ""))
                if not ok:
                    return self._send(400, {"error": "serveur injoignable : " + info.get("error", "")})
                servers = st.get("servers", [])
                if info["base"] not in servers:
                    servers.append(info["base"])
                st["servers"] = servers
                save_state(st)
                return self._send(200, {"ok": True, **info})
            if u.path == "/api/engine":
                kind = body.get("kind", "tiny")
                st["engine"] = ({"kind": "tiny", "label": "Moteur jouet local"}
                                if kind == "tiny" else
                                {"kind": kind, "base": body.get("base"), "model": body.get("model"),
                                 "label": body.get("label") or body.get("model")})
                save_state(st)
                return self._send(200, {"ok": True, "engine": st["engine"]})
            if u.path == "/api/unmount-chipid":
                cid = body.get("id")
                for i, c in enumerate(st["ports"]):
                    if c == cid:
                        st["ports"][i] = None
                save_state(st)
                return self._send(200, {"ok": True, "ports": st["ports"]})
            return self._send(404, {"error": "route inconnue"})
        except Exception as e:
            return self._send(500, {"error": str(e), "trace": traceback.format_exc()[-500:]})


def boot():
    global MODEL, VOCAB
    t0 = time.time()
    if os.path.exists(WEIGHTS):
        MODEL, VOCAB = engine.load_base(WEIGHTS)
        print("[booster] moteur chargé en %.1f s" % (time.time() - t0))
    else:
        print("[booster] premier lancement : entraînement du moteur de base...")
        base = open(os.path.join(ROOT, "corpus", "base.txt")).read()
        extra = [open(os.path.join(ROOT, "corpus", f)).read()
                 for f in ("devis.txt", "court.txt") if os.path.exists(os.path.join(ROOT, "corpus", f))]
        vocab = engine.Vocab.build([base] + extra)
        MODEL, VOCAB, losses = engine.train_base(base, steps=700, batch=48, vocab=vocab, lr=6e-3)
        engine.save_base(WEIGHTS, MODEL, VOCAB)
        print("[booster] base entraînée en %.1f s, erreur finale %.3f" % (time.time() - t0, losses[-1]))
    # un moteur intégré annoncé mais éteint (session précédente) ne doit pas rester sélectionné
    st = load_state()
    if str((st.get("engine") or {}).get("label", "")).startswith("Moteur intégré") \
            and not runtime_mgr.running():
        st["engine"] = {"kind": "tiny", "label": "Moteur jouet local"}
        save_state(st)
        print("[booster] moteur intégré éteint : retour au moteur jouet")


if __name__ == "__main__":
    boot()
    n = runtime_mgr.cleanup_orphans()
    if n:
        print("[booster] %d serveur(s) llama.cpp orphelin(s) arrêté(s)" % n)
    print("[booster] http://0.0.0.0:%d" % PORT)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
