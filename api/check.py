"""Serverless function: tells you if a domain/URL looks like a tracker.

GET /api/check?d=doubleclick.net
GET /api/check?d=a.com&d=b.com        (up to 50 at once)

Returns JSON. Nothing is logged or stored.
"""
import json
import zlib
from http.server import BaseHTTPRequestHandler
from os.path import abspath, dirname, join
from urllib.parse import parse_qs, urlparse

import numpy as np

# --- must match train.py exactly ------------------------------------------------
BUCKETS = 1 << 18
NGRAMS = (1, 2, 3, 4, 5)
MAX_LEN = 60
# -------------------------------------------------------------------------------

MAX_DOMAINS = 50
MODEL_PATH = join(dirname(dirname(abspath(__file__))), "model", "model.npz")

# loaded once per warm instance, reused for every request after that
_m = np.load(MODEL_PATH)
E, W1, b1, w2, b2 = _m["E"], _m["W1"], _m["b1"], _m["w2"], _m["b2"]


def clean_input(text):
    text = text.strip().lower()
    if "://" in text:
        text = text.split("://", 1)[1]
    return text.split("/", 1)[0].split("?", 1)[0].split(":", 1)[0]


def grams(domain):
    s = "^" + domain[:MAX_LEN] + "$"
    ids = []
    for n in NGRAMS:
        for i in range(len(s) - n + 1):
            ids.append(zlib.crc32(s[i:i + n].encode()) % BUCKETS)
    return np.array(ids, dtype=np.int64)


def score(host):
    h = E[grams(host)].mean(axis=0)
    a = np.maximum(h @ W1 + b1, 0)
    logit = float(a @ w2 + b2[0])
    return 1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, logit))))


class handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.end_headers()

    def do_GET(self):
        raw = parse_qs(urlparse(self.path).query).get("d", [])
        hosts = [clean_input(x) for x in raw[:MAX_DOMAINS]]
        hosts = [h for h in hosts if h and len(h) <= 253]
        if not hosts:
            self._send(400, {"error": "give a domain, like /api/check?d=example.com"})
            return
        results = []
        for host in hosts:
            p = score(host)
            results.append({
                "domain": host,
                "verdict": "tracker" if p > 0.5 else "clean",
                "tracker_probability": round(p, 4),
            })
        self._send(200, results[0] if len(results) == 1 else results)

    def log_message(self, *args):  # don't log what people look up
        pass
