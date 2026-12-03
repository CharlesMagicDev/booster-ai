"""
Moteur jouet : un vrai petit réseau de neurones (numpy), + vrais adaptateurs LoRA.
Aucune dépendance hors numpy. Tout est calculé, rien n'est simulé.
Modèle mot-à-mot, contexte de K mots (~50 000 paramètres).
"""
import json
import os
import numpy as np

D = 32      # dimension des embeddings
K = 6       # contexte (nombre de mots)
H = 128     # couche cachée
RANK = 8    # rang des LoRA


# ---------------------------------------------------------------- tokenizer
class Vocab:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.tokens)}
        self.itos = {i: t for i, t in enumerate(self.tokens)}
        self.V = len(self.tokens)
        self.unk = self.stoi.get("?", 0)

    @classmethod
    def build(cls, texts):
        words = []
        for t in texts:
            words += t.split()
        return cls(sorted(set(words)))

    def encode(self, text):
        return [self.stoi.get(w, self.unk) for w in text.split()]

    def decode(self, ids):
        return " ".join(self.itos.get(int(i), "?") for i in ids)


# ------------------------------------------------------------------- modèle
class TinyLM:
    """MLP sur les K derniers mots. Vrai forward/backward, vraie descente de gradient."""

    def __init__(self, V, rng):
        self.V = V
        self.E = rng.standard_normal((V, D)) * 0.3
        self.W1 = rng.standard_normal((K * D, H)) / np.sqrt(K * D)
        self.b1 = np.zeros(H)
        self.W2 = rng.standard_normal((H, V)) / np.sqrt(H)
        self.b2 = np.zeros(V)

    def forward(self, idx, lora=None):
        B = idx.shape[0]
        emb = self.E[idx].reshape(B, K * D)
        pre = emb @ self.W1 + self.b1
        h = np.tanh(pre)
        W2 = self.W2
        for A, Bm, s in (lora or {}).values():
            W2 = W2 + s * (A.T @ Bm.T)
        return h @ W2 + self.b2, (emb, h, W2)

    def loss_and_grads(self, idx, targets, lora=None, train_base=False):
        logits, (emb, h, W2) = self.forward(idx, lora)
        B = idx.shape[0]
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        nll = -np.log(p[np.arange(B), targets] + 1e-12).mean()
        dlogits = p.copy()
        dlogits[np.arange(B), targets] -= 1.0
        dlogits /= B

        grads = {"W2": h.T @ dlogits, "b2": dlogits.sum(axis=0)}
        dh = dlogits @ W2.T
        dpre = dh * (1.0 - h * h)
        grads["W1"] = emb.T @ dpre
        grads["b1"] = dpre.sum(axis=0)
        if train_base:
            demb = (dpre @ self.W1.T).reshape(B, K, D)
            dE = np.zeros_like(self.E)
            np.add.at(dE, idx.reshape(-1), demb.reshape(-1, D))
            grads["E"] = dE
        return float(nll), grads, h, dlogits


# --------------------------------------------------------------- Adam (mini)
class Adam:
    def __init__(self, lr=3e-3):
        self.lr, self.m, self.v, self.t = lr, {}, {}, 0

    def step(self, params, grads):
        self.t += 1
        for k, g in grads.items():
            if k not in self.m:
                self.m[k] = np.zeros_like(g)
                self.v[k] = np.zeros_like(g)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


# ------------------------------------------------------------------ dataset
def make_batches(data, rng, batch=32):
    if len(data) < K + 2:
        raise ValueError("corpus trop court (%d mots)" % len(data))
    starts = rng.integers(0, len(data) - K - 1, size=batch)
    X = np.stack([data[s:s + K] for s in starts])
    y = np.array([data[s + K] for s in starts])
    return X, y


# ------------------------------------------------------------- entraînement
def train_base(text, steps=600, batch=32, seed=7, lr=5e-3, vocab=None, log=None):
    rng = np.random.default_rng(seed)
    vocab = vocab or Vocab.build([text])
    model = TinyLM(vocab.V, rng)
    data = np.array(vocab.encode(text))
    opt, losses = Adam(lr), []
    for step in range(1, steps + 1):
        X, y = make_batches(data, rng, batch)
        loss, grads, _, _ = model.loss_and_grads(X, y, train_base=True)
        params = {"E": model.E, "W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2}
        opt.step(params, grads)
        model.E, model.W1, model.b1, model.W2, model.b2 = (
            params["E"], params["W1"], params["b1"], params["W2"], params["b2"])
        losses.append(loss)
        if log and (step % max(1, steps // 12) == 0 or step == steps):
            log(step, steps, loss)
    return model, vocab, losses


def train_lora(model, vocab, text, rank=RANK, steps=420, batch=32, seed=11, lr=0.02,
               alpha=None, log=None):
    """Entraîne UNIQUEMENT A et B. Le modèle de base est figé : c'est un LoRA au sens strict."""
    alpha = alpha or rank
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((rank, H)) * 0.01
    Bm = np.zeros((vocab.V, rank))
    scale = alpha / rank
    data = np.array(vocab.encode(text))
    opt, losses = Adam(lr), []
    for step in range(1, steps + 1):
        X, y = make_batches(data, rng, batch)
        loss, grads, h, dlogits = model.loss_and_grads(X, y, lora={0: (A, Bm, scale)})
        gA = scale * (Bm.T @ dlogits.T @ h)          # (r, H)
        gB = scale * (dlogits.T @ h @ A.T)           # (V, r)
        opt.step({"A": A, "B": Bm}, {"A": gA, "B": gB})
        losses.append(loss)
        if log and (step % max(1, steps // 10) == 0 or step == steps):
            log(step, steps, loss)
    return A, Bm, scale, losses


# ------------------------------------------------------------------ génération
def generate(model, vocab, lora, prompt, max_new=24, temperature=0.8, seed=None):
    rng = np.random.default_rng(seed)
    ctx = vocab.encode(prompt)[-K:]
    if len(ctx) < K:
        ctx = [vocab.unk] * (K - len(ctx)) + ctx
    out = []
    for _ in range(max_new):
        logits, _ = model.forward(np.array([ctx[-K:]]), lora)
        z = logits[0] / max(temperature, 1e-6)
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        nxt = int(rng.choice(len(p), p=p))
        out.append(nxt)
        ctx.append(nxt)
    return vocab.decode(out)


# ------------------------------------------------------------------ stockage
def save_base(path, model, vocab):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, E=model.E, W1=model.W1, b1=model.b1, W2=model.W2, b2=model.b2)
    with open(os.path.splitext(path)[0] + ".vocab.json", "w") as f:
        json.dump(vocab.tokens, f)


def load_base(path):
    z = np.load(path, allow_pickle=False)
    vocab = Vocab(json.load(open(os.path.splitext(path)[0] + ".vocab.json")))
    model = TinyLM.__new__(TinyLM)
    model.V = vocab.V
    model.E, model.W1, model.b1, model.W2, model.b2 = z["E"], z["W1"], z["b1"], z["W2"], z["b2"]
    return model, vocab


def save_chip(path, A, Bm, scale, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, A=A, B=Bm, scale=np.array(scale))
    with open(os.path.splitext(path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def load_chip(path):
    z = np.load(path, allow_pickle=False)
    return z["A"], z["B"], float(np.asarray(z["scale"]).reshape(-1)[0])
