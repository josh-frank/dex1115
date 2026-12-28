#!/usr/bin/env python3
"""dex1115:  index.py [serve] [--bind ADDR] [--port N]  |  index.py fit"""
import argparse, gzip, ipaddress, json, os, pathlib, re, socket, sys, threading, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from statistics import mean, median

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / ".data"
LOCK = threading.Lock()
PAGES = {"/": "read.html", "/read.html": "read.html", "/train.html": "train.html",
         "/run.html": "run.html", "/common.js": "common.js"}

def profile(who):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", who or ""):
        raise ValueError("profile names use letters, numbers, - and _")
    return DATA / f"{who}.jsonl.gz"

def read_rows(path):
    """One gzip member per row. A damaged member is skipped, not fatal."""
    blob, i = path.read_bytes() if path.exists() else b"", 0
    while (i := blob.find(b"\x1f\x8b\x08", i)) >= 0:
        d = zlib.decompressobj(31)
        try:
            text = d.decompress(blob[i:])
            if not d.eof:
                raise ValueError
            yield json.loads(text)
            i = len(blob) - len(d.unused_data)
        except (zlib.error, ValueError):
            i += 1

def key(row):
    return (row["session"], row.get("origin", row.get("round")))

def latest(path):
    """A later row for the same window replaces the earlier one."""
    return {key(r): r for r in read_rows(path)}

def pack(row):
    return gzip.compress((json.dumps(row, separators=(",", ":")) + "\n").encode())

def save(who, row):
    DATA.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(profile(who), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "ab") as f:
        f.write(pack({"v": 1, "who": who, **row}))

def change(who, session, origin, edits):
    """edits=None deletes. The previous file is kept as .bak."""
    path = profile(who)
    rows = latest(path)
    k = (session, origin)
    if edits is None:
        del rows[k]
    else:
        rows[k].update({n: edits[n] for n in ("answer", "window", "tag") if n in edits})
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(b"".join(map(pack, rows.values())))
    os.chmod(tmp, 0o600)
    os.replace(path, path.with_suffix(".bak"))
    os.replace(tmp, path)

def window(row):
    return row.get("window") or (min(row["release"]), max(row["release"]) + 6)

def features(row):
    """Shape of the signal in one window, in % change. None if too gappy."""
    start, end = window(row)
    win = [(t, g) for t, g in row["samples"] if g and start <= t <= end]
    pre = [g for t, g in row["samples"] if g and start - 5 <= t < start]
    if len(win) < 20 or len(pre) < 20:
        return None
    base = median(pre)
    low, rise, rise_s, high, drop = win[0], 0, 0, win[0][1], 0
    for t, g in win:
        if g < low[1]:
            low = (t, g)
        if (g / low[1] - 1) * 100 > rise:
            rise, rise_s = (g / low[1] - 1) * 100, t - low[0]
        high = max(high, g)
        drop = max(drop, (1 - g / high) * 100)
    steps = [abs(b[1] / a[1] - 1) * 100 for a, b in zip(win, win[1:])]
    return {"rise_pct": rise, "rise_s": rise_s, "drop_pct": drop,
            "net_pct": (win[-1][1] / base - 1) * 100,
            "max_step_share": max(steps) / max(rise, drop, 1e-9),
            "pre_noise_pct": mean(abs(b / a - 1) * 100 for a, b in zip(pre, pre[1:])),
            "pre_trend_pct": (pre[-1] / pre[0] - 1) * 100}

def dataset(rows):
    X, y, groups = [], [], []
    for r in rows:
        x = r["answer"] and features(r)
        if x:
            X.append(list(x.values()))
            y.append(int(r["answer"] == "yes"))
            groups.append(r["session"])
    return X, y, groups

def forest():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                  class_weight="balanced", random_state=0)

def fit():
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import LeaveOneGroupOut
    for path in sorted(DATA.glob("*.jsonl.gz")):
        X, y, g = dataset(latest(path).values())
        print(f"{path.name}: {sum(y)} reads, {len(y) - sum(y)} not, {len(set(g))} sessions")
        if len(set(y)) < 2 or len(set(g)) < 2:
            print("  need both answers across at least two sessions")
            continue
        truth, guess, rise = [], [], []
        for tr, te in LeaveOneGroupOut().split(X, y, g):
            if len({y[i] for i in tr}) < 2:
                continue
            m = forest().fit([X[i] for i in tr], [y[i] for i in tr])
            guess += list(m.predict_proba([X[i] for i in te])[:, 1])
            truth += [y[i] for i in te]
            rise += [X[i][0] for i in te]
        if len(set(truth)) == 2:
            print(f"  forest AUC {roc_auc_score(truth, guess):.2f}   rise alone {roc_auc_score(truth, rise):.2f}")

class H(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        if kind == "application/json":
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        # IP addresses and this machine's own names only, which blocks DNS rebinding
        host = self.headers.get("Host", "").rsplit(":", 1)[0].lower()
        name = socket.gethostname().lower().removesuffix(".local")
        if host in ("localhost", name, name + ".local"):
            return True
        try:
            return bool(ipaddress.ip_address(host))
        except ValueError:
            return False

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if not self.local():
            return self.reply(403, {})
        if path in PAGES:
            kind = "text/javascript" if path.endswith(".js") else "text/html"
            return self.reply(200, (HERE / PAGES[path]).read_bytes(), kind + "; charset=utf-8")
        if path == "/api/profiles":
            return self.reply(200, sorted(p.name[:-9] for p in DATA.glob("*.jsonl.gz")))
        if path == "/api/rows":
            try:
                rows = latest(profile(query.removeprefix("who=")))
            except ValueError as e:
                return self.reply(400, {"error": str(e)})
            return self.reply(200, [{**r, "key": k[1], "window": list(window(r))} for k, r in rows.items()])
        self.reply(404, {})

    def do_POST(self):
        origin = self.headers.get("Origin")
        size = int(self.headers.get("Content-Length") or 0)
        if (not self.local() or not 0 < size < 50_000_000
                or self.headers.get("Content-Type") != "application/json"
                or (origin and origin.split("//")[-1] != self.headers.get("Host"))):
            return self.reply(403, {})
        try:
            b = json.loads(self.rfile.read(size))
            who, out = b.pop("who"), {}
            if self.path == "/api/run":
                import run
                out = run.detect(list(latest(profile(who)).values()), b["session"], b["samples"], b["threshold"])
            else:
                with LOCK:
                    if self.path == "/api/save":
                        profile(who)
                        save(who, b)
                    elif self.path == "/api/update":
                        change(who, b["session"], b["key"], b.get("edits"))
                    else:
                        return self.reply(404, {})
            self.reply(200, out)
        except Exception as e:
            self.reply(400, {"error": str(e)})

    def log_message(self, *a):
        pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", nargs="?", default="serve", choices=["serve", "fit"])
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8115)
    a = ap.parse_args()
    if a.command == "fit":
        fit()
    else:
        print(f"dex1115 on http://{a.bind}:{a.port}")
        ThreadingHTTPServer((a.bind, a.port), H).serve_forever()
