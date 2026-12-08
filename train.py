"""Step 3: train the tracker/clean domain classifier. All weights are yours.

Train:    python3 train.py
Predict:  python3 train.py predict doubleclick.net wikipedia.org some.site.com

Needs: dataset.csv (from step 2) and numpy.
Model:  hashed character n-grams -> embedding average -> one hidden layer -> tracker probability
Output: model.npz
"""
import csv
import sys
import time
import zlib

import numpy as np

BUCKETS = 1 << 18      # hash buckets for character n-grams
DIM = 32               # embedding size
HIDDEN = 32            # hidden layer size
NGRAMS = (1, 2, 3, 4, 5)
MAX_LEN = 60           # ignore anything past 60 characters of a domain
EPOCHS = 12
BATCH = 256
LR = 0.5


def clean_input(text):
    """Turn a URL or hostname into a plain lowercase hostname."""
    text = text.strip().lower()
    if "://" in text:
        text = text.split("://", 1)[1]
    text = text.split("/", 1)[0].split("?", 1)[0].split(":", 1)[0]
    return text


def grams(domain):
    """Hashed character n-grams of '^domain$' (crc32 so it's the same every run)."""
    s = "^" + domain[:MAX_LEN] + "$"
    ids = []
    for n in NGRAMS:
        for i in range(len(s) - n + 1):
            ids.append(zlib.crc32(s[i:i + n].encode()) % BUCKETS)
    return np.array(ids, dtype=np.int64)


def forward(params, id_lists):
    E, W1, b1, w2, b2 = params
    lens = np.array([len(a) for a in id_lists])
    flat = np.concatenate(id_lists)
    starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
    h = np.add.reduceat(E[flat], starts, axis=0) / lens[:, None]
    z = h @ W1 + b1
    a = np.maximum(z, 0)
    logit = a @ w2 + b2
    p = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
    return p, (flat, lens, h, z, a)


def predict_probs(params, id_lists, chunk=4096):
    out = []
    for i in range(0, len(id_lists), chunk):
        p, _ = forward(params, id_lists[i:i + chunk])
        out.append(p)
    return np.concatenate(out)


def train():
    print("loading dataset.csv ...")
    domains, labels = [], []
    with open("dataset.csv", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            domains.append(row[0])
            labels.append(int(row[1]))
    y = np.array(labels, dtype=np.float64)

    t0 = time.time()
    ids = [grams(d) for d in domains]
    print(f"featurized {len(ids)} domains in {time.time() - t0:.0f}s")

    rng = np.random.default_rng(42)
    order = rng.permutation(len(ids))
    n_test = len(ids) // 10
    test_idx, train_idx = order[:n_test], order[n_test:]

    params = [
        rng.normal(0, 0.05, (BUCKETS, DIM)),
        rng.normal(0, 1 / np.sqrt(DIM), (DIM, HIDDEN)),
        np.zeros(HIDDEN),
        rng.normal(0, 1 / np.sqrt(HIDDEN), HIDDEN),
        np.zeros(1),
    ]
    E, W1, b1, w2, b2 = params

    for epoch in range(EPOCHS):
        lr = LR * (1 - epoch / EPOCHS)  # slowly lower the learning rate
        rng.shuffle(train_idx)
        total, t0 = 0.0, time.time()
        for s in range(0, len(train_idx), BATCH):
            b = train_idx[s:s + BATCH]
            p, (flat, lens, h, z, a) = forward(params, [ids[i] for i in b])
            yb = y[b]
            eps = 1e-9
            total += -np.sum(yb * np.log(p + eps) + (1 - yb) * np.log(1 - p + eps))

            d_logit = (p - yb) / len(b)
            dw2 = a.T @ d_logit
            db2 = d_logit.sum()
            dz = (d_logit[:, None] * w2[None, :]) * (z > 0)
            dW1 = h.T @ dz
            db1 = dz.sum(0)
            dh = dz @ W1.T
            demb = np.repeat(dh / lens[:, None], lens, axis=0)

            w2 -= lr * dw2
            b2 -= lr * db2
            W1 -= lr * dW1
            b1 -= lr * db1
            np.add.at(E, flat, -lr * demb)

        probs = predict_probs(params, [ids[i] for i in test_idx])
        acc = np.mean((probs > 0.5) == (y[test_idx] > 0.5))
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {total / len(train_idx):.4f}  "
              f"test accuracy {acc * 100:.2f}%  ({time.time() - t0:.0f}s)")

    # final report on the held-out 10% (domains the model never trained on)
    yt = y[test_idx] > 0.5
    pred = probs > 0.5
    tp = np.sum(pred & yt)
    print("\nheld-out test set:")
    print(f"  accuracy  {np.mean(pred == yt) * 100:.2f}%")
    print(f"  precision {tp / max(1, np.sum(pred)) * 100:.2f}%  (when it says tracker, how often it's right)")
    print(f"  recall    {tp / max(1, np.sum(yt)) * 100:.2f}%  (how many real trackers it catches)")

    np.savez("model.npz", E=E, W1=W1, b1=b1, w2=w2, b2=b2)
    print("saved model.npz")


def predict(names):
    m = np.load("model.npz")
    params = [m["E"], m["W1"], m["b1"], m["w2"], m["b2"]]
    hosts = [clean_input(n) for n in names]
    probs = predict_probs(params, [grams(h) for h in hosts])
    for h, p in zip(hosts, probs):
        verdict = "TRACKER" if p > 0.5 else "clean"
        print(f"{h:40s} {verdict:8s} ({p * 100:.1f}% tracker)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        predict(sys.argv[2:])
    else:
        train()
