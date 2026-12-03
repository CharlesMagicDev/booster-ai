"""
Moteur intégré : Booster télécharge et pilote lui-même un llama.cpp + un modèle GGUF.

Plus besoin d'Ollama, de LM Studio ni d'une app tierce : un binaire, un fichier de poids,
un processus enfant, et l'API OpenAI qui va avec. Tout est locale (127.0.0.1).

Rien n'est lancé sans action explicite : un modèle prend de la RAM, c'est à l'utilisateur
de décider quand il le charge.
"""
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, "runtime")
LLAMA = os.path.join(BASE, "llama")
MODELS = os.path.join(BASE, "models")
BUILD_FILE = os.path.join(BASE, "build.txt")

CATALOG = [
    {"id": "smollm2-135m", "label": "SmolLM2 135M", "mb": 101, "params": "135 M",
     "note": "pour tester le branchement, qualité très faible",
     "file": "SmolLM2-135M-Instruct-Q4_K_M.gguf",
     "url": "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"},
    {"id": "qwen2.5-0.5b", "label": "Qwen2.5 0.5B", "mb": 398, "params": "0,5 Md",
     "note": "petit mais utilisable, tient sur un Raspberry",
     "file": "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
     "url": "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"},
    {"id": "gemma-3-1b", "label": "Gemma 3 1B", "mb": 806, "params": "1 Md",
     "note": "le même gabarit que ton E2B, en plus petit",
     "file": "gemma-3-1b-it-Q4_K_M.gguf",
     "url": "https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf"},
    {"id": "llama-3.2-1b", "label": "Llama 3.2 1B", "mb": 808, "params": "1 Md",
     "note": "bon compromis sur un PC, répond proprement en français",
     "file": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
     "url": "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"},
]

STATE = {"phase": "idle", "pct": 0, "msg": "", "error": None, "bytes": 0, "total": 0,
         "port": None, "model": None, "started_at": None}
LOCK = threading.Lock()
PROC = None


# --------------------------------------------------------------- plateforme
def platform_key():
    s = sys.platform
    m = platform.machine().lower()
    arch = "arm64" if m in ("aarch64", "arm64") else "x64"
    if s.startswith("linux"):
        return "ubuntu", arch, "tar.gz"
    if s == "darwin":
        return "macos", arch, "tar.gz"
    if s.startswith("win"):
        return "win", arch, "zip"
    return None, None, None


def _latest_build(os_key, arch):
    """Dernière release llama.cpp qui contient un binaire pour cette plateforme.
    On garde en cache le tag ET le nom exact de l'archive : les noms changent d'une release à l'autre."""
    if os.path.exists(BUILD_FILE):
        try:
            c = json.load(open(BUILD_FILE))
            if c.get("os") == os_key and c.get("arch") == arch and c.get("asset"):
                return c["tag"], c["asset"]
        except Exception:
            pass
    d = json.load(urllib.request.urlopen(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8", timeout=20))
    for rel in d:
        for a in rel.get("assets", []):
            if _asset_match(a["name"], os_key, arch):
                json.dump({"tag": rel["tag_name"], "asset": a["name"], "os": os_key, "arch": arch},
                          open(BUILD_FILE, "w"))
                return rel["tag_name"], a["name"]
    raise RuntimeError("aucun binaire llama.cpp trouvé pour %s/%s" % (os_key, arch))


def _asset_match(name, os_key, arch):
    if os_key == "ubuntu":
        return name.startswith("llama-") and "-bin-ubuntu-" in name and name.endswith(
            ("-arm64.tar.gz" if arch == "arm64" else "-x64.tar.gz")) and "cuda" not in name \
            and "vulkan" not in name and "rocm" not in name and "sycl" not in name
    if os_key == "macos":
        return name.startswith("llama-") and "-bin-macos-%s.tar.gz" % arch in name
    if os_key == "win":
        return name.startswith("llama-") and "-bin-win-cpu-%s.zip" % arch in name
    return False


def binary():
    if not os.path.isdir(LLAMA):
        return None
    for d in sorted(os.listdir(LLAMA)):
        p = os.path.join(LLAMA, d, "llama-server.exe" if os.name == "nt" else "llama-server")
        if os.path.exists(p):
            return p
    return None


def model_path(cat_id):
    c = next((x for x in CATALOG if x["id"] == cat_id), None)
    return os.path.join(MODELS, c["file"]) if c else None


def installed_models():
    out = []
    for c in CATALOG:
        p = os.path.join(MODELS, c["file"])
        out.append({**{k: v for k, v in c.items() if k != "url"},
                    "downloaded": os.path.exists(p),
                    "bytes": os.path.getsize(p) if os.path.exists(p) else 0})
    return out


# ------------------------------------------------------------------ download
def _progress(pct, msg, done=0, total=0):
    STATE.update(pct=round(pct, 1), msg=msg, bytes=done, total=total)


def _download(url, dest, label):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "booster-ai/1.3"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, time.time()
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 0.25:
                _progress((done / total * 100) if total else 0,
                          "%s — %.0f / %.0f Mo" % (label, done / 1e6, total / 1e6), done, total)
                last = time.time()
    os.replace(tmp, dest)


def install(model_id=None):
    """Télécharge le binaire (si absent) puis le modèle demandé. Bloquant : à lancer dans un thread."""
    with LOCK:
        if STATE["phase"] in ("binary", "model"):
            return False
        STATE.update(phase="binary", error=None, pct=0, msg="préparation")
    try:
        os_key, arch, ext = platform_key()
        if not os_key:
            raise RuntimeError("plateforme non prise en charge : %s/%s" % (sys.platform, platform.machine()))
        if not binary():
            tag, asset = _latest_build(os_key, arch)
            url = "https://github.com/ggml-org/llama.cpp/releases/download/%s/%s" % (tag, asset)
            STATE.update(phase="binary", pct=0, msg="binaire llama.cpp " + tag)
            archive = os.path.join(BASE, asset)
            _download(url, archive, "llama.cpp " + tag + " (" + arch + ")")
            os.makedirs(LLAMA, exist_ok=True)
            if ext == "zip":
                with zipfile.ZipFile(archive) as z:
                    z.extractall(LLAMA)
            else:
                with tarfile.open(archive, "r:gz") as t:
                    t.extractall(LLAMA, filter="data")
            os.remove(archive)
            for d in os.listdir(LLAMA):
                dd = os.path.join(LLAMA, d)
                if os.path.isdir(dd):
                    for f in os.listdir(dd):
                        fp = os.path.join(dd, f)
                        if os.path.isfile(fp) and f.startswith("llama-"):
                            os.chmod(fp, 0o755)
        if model_id:
            c = next((x for x in CATALOG if x["id"] == model_id), None)
            if not c:
                raise RuntimeError("modèle inconnu")
            dest = os.path.join(MODELS, c["file"])
            if not os.path.exists(dest):
                STATE.update(phase="model", pct=0, msg="modèle " + c["label"])
                _download(c["url"], dest, c["label"])
        STATE.update(phase="idle", pct=100, msg="installé")
        return True
    except Exception as e:
        STATE.update(phase="idle", error=str(e)[:300], msg="échec")
        return False


# ------------------------------------------------------------------- serveur
def _free_port(start=8811, end=8850):
    for p in range(start, end):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", p))
            return p
        except OSError:
            continue
        finally:
            s.close()
    raise RuntimeError("aucun port libre entre %d et %d" % (start, end))


def health(port, timeout=0.8):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def start(model_id, ctx=4096):
    global PROC
    b = binary()
    if not b:
        raise RuntimeError("binaire llama.cpp absent : lance l'installation")
    mp = model_path(model_id)
    if not mp or not os.path.exists(mp):
        raise RuntimeError("modèle non téléchargé")
    if PROC and PROC.poll() is None:
        stop()
    port = _free_port()
    threads = max(2, min(4, os.cpu_count() or 4))
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.path.dirname(b) + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [b, "-m", mp, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx), "-t", str(threads), "--no-webui", "-lv", "1"]
    PROC = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    t0 = time.time()
    while time.time() - t0 < 90:
        if PROC.poll() is not None:
            raise RuntimeError("le serveur s'est arrêté au démarrage (code %s)" % PROC.returncode)
        if health(port):
            STATE.update(port=port, model=model_id, started_at=time.strftime("%H:%M:%S"))
            return port
        time.sleep(0.4)
    stop()
    raise RuntimeError("le serveur n'a pas répondu en 90 s")


def stop():
    global PROC
    if PROC and PROC.poll() is None:
        PROC.terminate()
        try:
            PROC.wait(timeout=8)
        except subprocess.TimeoutExpired:
            PROC.kill()
    PROC = None
    STATE.update(port=None, model=None, started_at=None)


def running():
    return bool(PROC and PROC.poll() is None and STATE.get("port") and health(STATE["port"]))


def rss_mb():
    if not (PROC and PROC.poll() is None):
        return None
    try:
        for line in open("/proc/%d/status" % PROC.pid):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


def cleanup_orphans():
    """Au démarrage : un llama-server lancé par une session précédente garde la RAM et le port.
    On ne tue que les processus dont la ligne de commande pointe vers NOTRE dossier runtime/llama."""
    killed = 0
    mine = os.path.join(ROOT, "runtime", "llama")
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            cl = open("/proc/%s/cmdline" % pid, "rb").read().decode("utf-8", "replace")
        except Exception:
            continue
        if "llama-server" in cl and mine in cl:
            try:
                os.kill(int(pid), signal.SIGTERM)
                killed += 1
            except Exception:
                pass
    if killed:
        time.sleep(1)
    return killed


def status():
    return {"installed": bool(binary()), "running": running(), "port": STATE["port"],
            "model": STATE["model"], "started_at": STATE["started_at"], "rss_mb": rss_mb(),
            "phase": STATE["phase"], "pct": STATE["pct"], "msg": STATE["msg"],
            "error": STATE["error"], "bytes": STATE["bytes"], "total": STATE["total"],
            "catalog": installed_models(), "platform": "/".join(
                [str(sys.platform), platform.machine()])}
