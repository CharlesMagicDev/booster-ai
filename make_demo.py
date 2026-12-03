#!/usr/bin/env python3
"""Fabrique les fichiers de démonstration, et les deux puces de départ si elles manquent.

    python make_demo.py

- inbox/puce_blender.gguf      vrai GGUF v3, 2 tenseurs de rang 8
- inbox/lora_devis.safetensors vrai safetensors au nommage PEFT
- inbox/fichier_risque.pt      vrai pickle piégé (jamais chargé, lu opcode par opcode)
- inbox/poids_propres.pt       pickle sans appel système, pour comparer
"""
import hashlib
import json
import os
import pickle
import struct
import time
import zipfile

import numpy as np

import engine

ROOT = os.path.dirname(os.path.abspath(__file__))
INBOX = os.path.join(ROOT, "inbox")
CHIPS = os.path.join(ROOT, "chips")
os.makedirs(INBOX, exist_ok=True)
os.makedirs(CHIPS, exist_ok=True)


def gguf_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, name, tensors, meta=None):
    meta = {"general.name": name, "general.type": "adapter", **(meta or {})}
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        out += gguf_str(k) + struct.pack("<I", 8) + gguf_str(str(v))
    offset, blobs = 0, []
    for tname, arr in tensors:
        arr = np.asarray(arr, dtype=np.float32)
        out += gguf_str(tname) + struct.pack("<I", arr.ndim)
        for d in arr.shape:
            out += struct.pack("<Q", d)
        out += struct.pack("<I", 0) + struct.pack("<Q", offset)
        blobs.append(arr.tobytes())
        offset += arr.nbytes
    while len(out) % 32:
        out += b"\x00"
    for b in blobs:
        out += b
    open(path, "wb").write(out)


def write_safetensors(path, tensors, meta=None):
    header, blobs, off = {}, [], 0
    for k, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        header[k] = {"dtype": "F32", "shape": list(arr.shape),
                     "data_offsets": [off, off + arr.nbytes]}
        blobs.append(arr.tobytes())
        off += arr.nbytes
    if meta:
        header["__metadata__"] = meta
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    open(path, "wb").write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


class Piege:
    """La seule désérialisation de cet objet lancerait une commande. Il n'est jamais chargé ici."""

    def __reduce__(self):
        return (os.system, ("echo pwned > /tmp/booster_pwned",))


def demo_files():
    rng = np.random.default_rng(4)
    write_gguf(os.path.join(INBOX, "puce_blender.gguf"), "puce_blender_v1",
               [("blk.0.attn_q.weight.lora_a", rng.standard_normal((8, 128)) * 0.02),
                ("blk.0.attn_q.weight.lora_b", rng.standard_normal((128, 8)) * 0.02)],
               {"general.author": "booster-ai", "lora.alpha": "8", "lora.rank": "8"})
    write_safetensors(os.path.join(INBOX, "lora_devis.safetensors"),
                      {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":
                       rng.standard_normal((8, 128)) * 0.02,
                       "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":
                       rng.standard_normal((128, 8)) * 0.02},
                      {"format": "pt", "rank": "8"})
    danger = pickle.dumps(Piege(), protocol=4)
    safe = pickle.dumps({"epoch": 3, "loss": 0.42}, protocol=4)
    with zipfile.ZipFile(os.path.join(INBOX, "fichier_risque.pt"), "w") as z:
        z.writestr("archive/data.pkl", danger)
        z.writestr("archive/version", "3\n")
        z.writestr("archive/data/0", np.zeros(16, dtype=np.float32).tobytes())
    with zipfile.ZipFile(os.path.join(INBOX, "poids_propres.pt"), "w") as z:
        z.writestr("archive/data.pkl", safe)
        z.writestr("archive/version", "3\n")


def starter_chips():
    if os.path.exists(os.path.join(CHIPS, "devis-express.npz")):
        print("[seed] puces déjà présentes")
        return
    base = open(os.path.join(ROOT, "corpus", "base.txt")).read()
    devis = open(os.path.join(ROOT, "corpus", "devis.txt")).read()
    court = open(os.path.join(ROOT, "corpus", "court.txt")).read()
    vocab = engine.Vocab.build([base, devis, court])
    model, vocab, losses = engine.train_base(base, steps=700, batch=48, vocab=vocab, lr=6e-3)
    engine.save_base(os.path.join(ROOT, "weights", "base.npz"), model, vocab)
    print("[seed] base : erreur finale %.3f" % losses[-1])
    for cid, name, corp, text, color, seed in [
            ("devis-express", "Devis express", "devis", devis, "#FF5A1F", 17),
            ("reponses-courtes", "Réponses courtes", "court", court, "#10B981", 23)]:
        t0 = time.time()
        A, Bm, s, ll = engine.train_lora(model, vocab, text, steps=480, batch=48, lr=0.02, seed=seed)
        path = os.path.join(CHIPS, cid + ".npz")
        meta = {"name": name, "corpus": corp, "rank": int(A.shape[0]), "steps": 480, "lr": 0.02,
                "alpha": s, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "loss_start": round(ll[0], 3), "loss_end": round(ll[-1], 4),
                "seconds": round(time.time() - t0, 1), "color": color,
                "prompt": "Prestation :" if corp == "devis" else "Question :"}
        engine.save_chip(path, A, Bm, s, meta)
        meta["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        json.dump(meta, open(os.path.splitext(path)[0] + ".json", "w"), indent=2, ensure_ascii=False)
        print("[seed] %s : %.3f -> %.4f en %.1f s" % (name, meta["loss_start"], meta["loss_end"], meta["seconds"]))


if __name__ == "__main__":
    demo_files()
    starter_chips()
    for f in sorted(os.listdir(INBOX)):
        print("  inbox/%s  %d octets" % (f, os.path.getsize(os.path.join(INBOX, f))))
