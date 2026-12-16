"""Inference code for the NumPy BERT-style masked language model (copied from the notebook)."""
import json
import re
import numpy as np


HEADING_RE = re.compile(r"^\s*=.*=\s*$")          # lines like " = Title = "
TOKEN_RE   = re.compile(r"n't|'[a-z]+|[a-z0-9]+|[.,?!]")


def clean_line(line):
    """Raw WikiText line -> list of clean tokens ([] if the line should be dropped)."""
    if HEADING_RE.match(line):                      # drop headings
        return []
    line = line.lower()
    line = line.replace(" @-@ ", " ")               # "role @-@ playing" -> "role playing"
    line = line.replace(" @,@ ", "")                # "1 @,@ 000"       -> "1000"
    line = line.replace(" @.@ ", " ")               # "3 @.@ 5"         -> "3 5"
    return TOKEN_RE.findall(line)                   # keep words, numbers, . , ? !


SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
PAD_ID, UNK_ID, CLS_ID, SEP_ID, MASK_ID = range(5)
NUM_SPECIAL = len(SPECIALS)


C = np.sqrt(2.0 / np.pi)


class LayerNorm:
    def __init__(self, hidden, eps=1e-5):
        self.gamma = np.ones(hidden, dtype=np.float32)    # (H,)
        self.beta  = np.zeros(hidden, dtype=np.float32)   # (H,)
        self.eps = eps
        self.grads = {}

    def forward(self, x):                                  # x: (B, T, H)
        mu    = x.mean(axis=-1, keepdims=True)             # (B, T, 1)
        var   = x.var(axis=-1, keepdims=True)              # (B, T, 1)
        inv_std = 1.0 / np.sqrt(var + self.eps)            # (B, T, 1)
        x_hat = (x - mu) * inv_std                         # (B, T, H)
        self.cache = (x_hat, inv_std)
        return self.gamma * x_hat + self.beta              # (B, T, H)

    def backward(self, dout):                              # dout: (B, T, H)
        x_hat, inv_std = self.cache
        self.grads["gamma"] = (dout * x_hat).sum(axis=tuple(range(dout.ndim - 1)))
        self.grads["beta"]  = dout.sum(axis=tuple(range(dout.ndim - 1)))
        dxhat = dout * self.gamma
        dx = inv_std * (
            dxhat
            - dxhat.mean(axis=-1, keepdims=True)
            - x_hat * (dxhat * x_hat).mean(axis=-1, keepdims=True)
        )
        return dx


class GELU:
    def forward(self, x):
        self.x = x
        self.t = np.tanh(C * (x + 0.044715 * x**3))
        return 0.5 * x * (1.0 + self.t)

    def backward(self, dout):
        x, t = self.x, self.t
        dt = (1.0 - t**2) * C * (1.0 + 3 * 0.044715 * x**2)
        dx = 0.5 * (1.0 + t) + 0.5 * x * dt
        return dout * dx


class Embedding:
    def __init__(self, vocab_size, max_len, hidden, rng):
        self.E = (rng.standard_normal((vocab_size, hidden)) * 0.02).astype(np.float32)  # (V, H)
        self.P = (rng.standard_normal((max_len, hidden)) * 0.02).astype(np.float32)     # (T, H)
        self.grads = {}

    def forward(self, ids):                    # ids: (B, T) ints
        self.ids = ids
        T = ids.shape[1]
        return self.E[ids] + self.P[:T]        # (B,T,H) + (T,H) -> (B,T,H)

    def backward(self, dout):                  # dout: (B, T, H)
        dE = np.zeros_like(self.E)
        np.add.at(dE, self.ids, dout)          # a token used many times gets all its grads summed
        dP = np.zeros_like(self.P)
        dP[:dout.shape[1]] = dout.sum(axis=0)  # positions are shared across the batch
        self.grads = {"E": dE, "P": dP}
        # no dx to return: the inputs are integer IDs


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)        # subtract max for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class MultiHeadAttention:
    def __init__(self, hidden, n_heads, rng):
        assert hidden % n_heads == 0
        self.H, self.A = hidden, n_heads
        self.dh = hidden // n_heads                           # d_head

        def w(): return (rng.standard_normal((hidden, hidden)) * 0.02).astype(np.float32)
        def b(): return np.zeros(hidden, dtype=np.float32)
        self.Wq, self.Wk, self.Wv, self.Wo = w(), w(), w(), w()   # each (H, H)
        self.bq, self.bk, self.bv, self.bo = b(), b(), b(), b()   # each (H,)
        self.grads = {}

    def split_heads(self, x):                                 # (B, T, H) -> (B, A, T, dh)
        B, T, _ = x.shape
        return x.reshape(B, T, self.A, self.dh).transpose(0, 2, 1, 3)

    def merge_heads(self, x):                                 # (B, A, T, dh) -> (B, T, H)
        B, A, T, dh = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, A * dh)  # this is the "concatenation"

    def forward(self, x, pad_mask=None):
        # x: (B, T, H)    pad_mask: (B, T), 1.0 for real tokens, 0.0 for [PAD]
        Q = self.split_heads(x @ self.Wq + self.bq)           # (B, A, T, dh)
        K = self.split_heads(x @ self.Wk + self.bk)           # (B, A, T, dh)
        V = self.split_heads(x @ self.Wv + self.bv)           # (B, A, T, dh)

        scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(self.dh)   # (B, A, T, T)
        if pad_mask is not None:
            scores = scores + (1.0 - pad_mask[:, None, None, :]) * -1e9   # block [PAD] keys

        weights = softmax(scores, axis=-1)                    # (B, A, T, T), rows sum to 1
        ctx = weights @ V                                     # (B, A, T, dh)
        out = self.merge_heads(ctx) @ self.Wo + self.bo       # (B, T, H)

        self.cache = (x, Q, K, V, weights, ctx)               # saved for the backward pass later
        return out

    def backward(self, dout):                                   # dout: (B, T, H)
        x, Q, K, V, weights, ctx = self.cache
        H = x.shape[-1]

        # out = merge(ctx) @ Wo + bo
        m = self.merge_heads(ctx)                               # (B, T, H)
        self.grads["Wo"] = m.reshape(-1, H).T @ dout.reshape(-1, H)
        self.grads["bo"] = dout.sum(axis=(0, 1))
        dctx = self.split_heads(dout @ self.Wo.T)               # (B, A, T, dh)

        # ctx = weights @ V
        dweights = dctx @ V.transpose(0, 1, 3, 2)               # (B, A, T, T)
        dV = weights.transpose(0, 1, 3, 2) @ dctx               # (B, A, T, dh)

        # weights = softmax(scores)
        dscores = weights * (dweights - (dweights * weights).sum(axis=-1, keepdims=True))
        dscores = dscores / np.sqrt(self.dh)                    # scores = Q Kᵀ / sqrt(dh)

        dQ = dscores @ K                                        # (B, A, T, dh)
        dK = dscores.transpose(0, 1, 3, 2) @ Q

        # back through split_heads and the three projections
        dQ, dK, dV = self.merge_heads(dQ), self.merge_heads(dK), self.merge_heads(dV)   # (B, T, H)
        x2 = x.reshape(-1, H)
        self.grads["Wq"] = x2.T @ dQ.reshape(-1, H); self.grads["bq"] = dQ.sum(axis=(0, 1))
        self.grads["Wk"] = x2.T @ dK.reshape(-1, H); self.grads["bk"] = dK.sum(axis=(0, 1))
        self.grads["Wv"] = x2.T @ dV.reshape(-1, H); self.grads["bv"] = dV.sum(axis=(0, 1))
        return dQ @ self.Wq.T + dK @ self.Wk.T + dV @ self.Wv.T   # x fed Q, K and V, so three terms


class FeedForward:
    def __init__(self, hidden, ffn_dim, rng):
        self.W1 = (rng.standard_normal((hidden, ffn_dim)) * 0.02).astype(np.float32)   # (H, F)
        self.b1 = np.zeros(ffn_dim, dtype=np.float32)                                  # (F,)
        self.W2 = (rng.standard_normal((ffn_dim, hidden)) * 0.02).astype(np.float32)   # (F, H)
        self.b2 = np.zeros(hidden, dtype=np.float32)                                   # (H,)
        self.act = GELU()
        self.grads = {}

    def forward(self, x):                      # x: (B, T, H)
        h = x @ self.W1 + self.b1              # (B, T, F)   expand
        a = self.act.forward(h)                # (B, T, F)   GELU keeps the shape
        out = a @ self.W2 + self.b2            # (B, T, H)   project back down
        self.cache = (x, a)                    # x is needed for dW1, a is needed for dW2
        return out

    def backward(self, dout):
                                # dout: (B, T, H), gradient at the FFN output
        x, a = self.cache                              # x: (B, T, H), a: (B, T, F)
        H, F = x.shape[-1], a.shape[-1]

        # 1. second dense: out = a @ W2 + b2
        a2  = a.reshape(-1, F)                         # (B*T, F)
        do2 = dout.reshape(-1, H)                      # (B*T, H)
        self.grads["W2"] = a2.T @ do2                  # (F, H)
        self.grads["b2"] = do2.sum(axis=0)             # (H,)
        da = dout @ self.W2.T                          # (B, T, F)

        # 2. GELU
        dh = self.act.backward(da)                     # (B, T, F)

        # 3. first dense: h = x @ W1 + b1
        x2  = x.reshape(-1, H)                         # (B*T, H)
        dh2 = dh.reshape(-1, F)                        # (B*T, F)
        self.grads["W1"] = x2.T @ dh2                  # (H, F)
        self.grads["b1"] = dh2.sum(axis=0)             # (F,)
        return dh @ self.W1.T


class AddNorm:
    def __init__(self, hidden):
        self.ln = LayerNorm(hidden)

    def forward(self, x, sublayer_out):             # both (B, T, H)
        return self.ln.forward(x + sublayer_out)    # (B, T, H)

    def backward(self, dout):
        dsum = self.ln.backward(dout)
        return dsum, dsum


class MLMHead:
    def __init__(self, hidden, E, rng):
        self.E = E                                                              # (V, H): the SAME array as emb.E, not a copy
        self.Wd = (rng.standard_normal((hidden, hidden)) * 0.02).astype(np.float32)   # (H, H)
        self.bd = np.zeros(hidden, dtype=np.float32)                                   # (H,)
        self.act = GELU()
        self.ln = LayerNorm(hidden)                                             # its own gamma, beta
        self.b_out = np.zeros(E.shape[0], dtype=np.float32)                     # (V,)
        self.grads = {}

    def forward(self, block_out, labels):         # block_out: (B, T, H)   labels: (B, T), -100 = ignore
        mask = labels != -100                     # (B, T)
        z = block_out[mask]                       # (N, H)   gather masked positions
        d = z @ self.Wd + self.bd                 # (N, H)   dense
        a = self.act.forward(d)                   # (N, H)   GELU
        n = self.ln.forward(a)                    # (N, H)   LayerNorm
        logits = n @ self.E.T + self.b_out        # (N, V)   tied projection to the vocab
        self.cache = (mask, z, a, n)              # saved for the backward pass
        return logits, labels[mask]               # logits and the true IDs, both with N rows


    def backward(self, dlogits):                      # dlogits: (N, V), from cross_entropy
        mask, z, a, n = self.cache                    # exactly what your forward saves

        # 1. vocab projection: logits = n @ E.T + b_out
        self.grads["b_out"]  = dlogits.sum(axis=0)    # (V,)
        self.grads["E_head"] = dlogits.T @ n          # (V, H)  output-side part of E's gradient
        dn = dlogits @ self.E                         # (N, H)

        # 2. LayerNorm, 3. GELU (each uses its own saved values)
        da = self.ln.backward(dn)                     # (N, H)
        dd = self.act.backward(da)                    # (N, H)

        # 4. dense: d = z @ Wd + bd
        self.grads["Wd"] = z.T @ dd                   # (H, H)
        self.grads["bd"] = dd.sum(axis=0)             # (H,)
        dz = dd @ self.Wd.T                           # (N, H)

        # 5. put the gradients back into the full (B, T, H) shape
        dblock_out = np.zeros(mask.shape + (z.shape[1],), dtype=dz.dtype)   # (B, T, H)
        dblock_out[mask] = dz                         # unselected positions stay 0
        return dblock_out


def cross_entropy(logits, targets):               # logits: (N, V)   targets: (N,)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))   # log-softmax
    N = len(targets)
    loss = -log_probs[np.arange(N), targets].mean()
    dlogits = np.exp(log_probs)                   # softmax probabilities
    dlogits[np.arange(N), targets] -= 1.0         # probs - one_hot
    return loss, dlogits / N                      # gradient to use in the backward pass later


class BertMLM:
    _KEYS = {"emb": ["E", "P"], "ln_emb": ["gamma", "beta"],
             "mha": ["Wq", "Wk", "Wv", "Wo", "bq", "bk", "bv", "bo"],
             "add1": ["gamma", "beta"], "ffn": ["W1", "b1", "W2", "b2"],
             "add2": ["gamma", "beta"], "head": ["Wd", "bd", "b_out"],
             "head_ln": ["gamma", "beta"]}

    def __init__(self, vocab_size, max_len, hidden, n_heads, ffn_dim, rng):
        self.emb    = Embedding(vocab_size, max_len, hidden, rng)
        self.ln_emb = LayerNorm(hidden)
        self.mha    = MultiHeadAttention(hidden, n_heads, rng)
        self.add1   = AddNorm(hidden)
        self.ffn    = FeedForward(hidden, ffn_dim, rng)
        self.add2   = AddNorm(hidden)
        self.head   = MLMHead(hidden, self.emb.E, rng)      # tied: same E array

    def _layers(self):
        return {"emb": self.emb, "ln_emb": self.ln_emb, "mha": self.mha,
                "add1": self.add1.ln, "ffn": self.ffn, "add2": self.add2.ln,
                "head": self.head, "head_ln": self.head.ln}

    def forward(self, ids, labels, pad_mask=None):
        x   = self.ln_emb.forward(self.emb.forward(ids))    # (B, T, H)
        a   = self.mha.forward(x, pad_mask)
        h1  = self.add1.forward(x, a)
        y   = self.ffn.forward(h1)
        out = self.add2.forward(h1, y)                      # block output
        logits, targets = self.head.forward(out, labels)    # (N, V), (N,)
        loss, self.dlogits = cross_entropy(logits, targets)
        self.logits, self.targets = logits, targets         # kept for accuracy metrics
        return loss

    def backward(self):                                     # the forward pass, in reverse
        dout     = self.head.backward(self.dlogits)
        dsum2, _ = self.add2.backward(dout)
        dh1      = dsum2 + self.ffn.backward(dsum2)         # h1 was used twice: shortcut + FFN input
        dsum1, _ = self.add1.backward(dh1)
        dx       = dsum1 + self.mha.backward(dsum1)         # x was used twice: shortcut + attention input
        self.emb.backward(self.ln_emb.backward(dx))

    def state_dict(self):
        return {f"{l}.{k}": getattr(layer, k)
                for l, layer in self._layers().items() for k in self._KEYS[l]}

    def load_state_dict(self, sd):
        for name, arr in self.state_dict().items():
            arr[...] = sd[name]                             # in place, so the E tie is kept

    def params_and_grads(self):
        items = []
        for l, layer in self._layers().items():
            for k in self._KEYS[l]:
                g = layer.grads[k]
                if l == "emb" and k == "E":
                    g = g + self.head.grads["E_head"]       # E is used at input AND output: add both gradients
                decay = k[0] == "W" or k in ("E", "P")      # weight decay on weights only, not biases or LayerNorm
                items.append((f"{l}.{k}", getattr(layer, k), g, decay))
        return items


MAX_LEN = 32
MASK_PLACEHOLDER = "zzmaskzz"


def split_contractions(text):
    """Match WikiText's tokenisation: "don't" -> "do n't"."""
    text = text.replace("\u2019", "'")
    return re.sub(r"(?i)n't\b", " n't", text)


def predict_masks(model, sentence, word2id, id2word, top_k=5):
    text = re.sub(r"\[mask\]|_+", f" {MASK_PLACEHOLDER} ", sentence, flags=re.IGNORECASE)
    tokens = clean_line(split_contractions(text))                                   # same cleaning as training
    warnings = []
    had_mask = MASK_PLACEHOLDER in tokens
    if len(tokens) > MAX_LEN - 2:
        tokens = tokens[:MAX_LEN - 2]
        warnings.append(f"Sentence truncated to {MAX_LEN - 2} tokens.")
    shown = ["[MASK]" if t == MASK_PLACEHOLDER else t for t in tokens]
    ids = [MASK_ID if t == MASK_PLACEHOLDER else word2id.get(t, UNK_ID) for t in tokens]
    unknown = [t for t, i in zip(shown, ids) if i == UNK_ID]    # words the model can't see
    if MASK_ID not in ids:
        msg = ("The mask is beyond the first 30 tokens, so it was cut off. Use a shorter sentence."
               if had_mask else "No mask found. Write [MASK] (or ___) where the word should go.")
        return {"error": msg, "warnings": warnings}

    ids = [CLS_ID] + ids + [SEP_ID]
    ids += [PAD_ID] * (MAX_LEN - len(ids))                      # pad to 32
    ids = np.array([ids], dtype=np.int32)                       # (1, 32)
    pad_mask = (ids != PAD_ID).astype(np.float32)               # 1 = real token, 0 = [PAD]

    labels = np.where(ids == MASK_ID, NUM_SPECIAL, -100)        # dummy targets: they only mark WHICH positions to score
    model.forward(ids, labels, pad_mask)
    logits = model.logits.astype(np.float64).copy()             # (n_masks, V), in left-to-right order
    logits[:, :NUM_SPECIAL] = -np.inf                           # never predict [PAD] [UNK] [CLS] [SEP] [MASK]
    probs = softmax(logits, axis=-1)                            # renormalised over real words

    positions = [i for i, t in enumerate(shown) if t == "[MASK]"]
    results = []
    for pos, p in zip(positions, probs):
        best = np.argsort(-p)[:top_k]
        results.append({"position": pos, "top": [(id2word[j], float(p[j]) * 100) for j in best]})
    filled = [results[positions.index(i)]["top"][0][0] if i in positions else t for i, t in enumerate(shown)]
    return {"tokens": shown, "masks": results, "filled": " ".join(filled),
            "unknown_words": unknown, "warnings": warnings}


def load(weights="best_model_v5000.npz", vocab="vocab.json"):
    with open(vocab) as f:
        id2word = json.load(f)
    word2id = {w: i for i, w in enumerate(id2word)}
    model = BertMLM(len(id2word), MAX_LEN, 64, 2, 256, np.random.default_rng(0))
    model.load_state_dict(dict(np.load(weights)))
    return model, word2id, id2word
