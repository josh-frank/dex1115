#!/usr/bin/env python3
"""dex1115:  train.py serve [--bind ADDR] [--port N] [--meter URL]  |  train.py fit"""
import argparse, gzip, json, os, pathlib, re, sys, threading, urllib.request, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from statistics import median

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / ".data"
LOCK = threading.Lock()

def serve(args):
    class H(BaseHTTPRequestHandler):
        def reply(self, code, body=b"", kind="text/plain"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/train.html", "/editor.html"):
                page = HERE / (path.strip("/") or "train.html")
                return self.reply(200, page.read_bytes(), "text/html; charset=utf-8")
            if path != "/stream":
                return self.reply(404)
            try:
                upstream = urllib.request.urlopen(args.meter, timeout=30)
            except OSError:
                return self.reply(502, b"meter unreachable")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                with upstream:
                    for line in upstream:
                        self.wfile.write(line)
                        self.wfile.flush()
            except OSError:
                pass

        def do_POST(self):
            origin = self.headers.get("Origin")
            size = int(self.headers.get("Content-Length") or 0)
            if (self.path != "/catch" or not 0 < size < 2_000_000
                    or self.headers.get("Content-Type") != "application/json"
                    or (origin and origin.split("//")[-1] != self.headers.get("Host"))):
                return self.reply(403)
            try:
                row = json.loads(self.rfile.read(size))
                who = row.pop("who")
                assert re.fullmatch(r"[A-Za-z0-9_-]{1,32}", who) and row["samples"]
            except Exception:
                return self.reply(400)
            line = json.dumps({"v": 1, **row}, separators=(",", ":")) + "\n"
            with LOCK:
                DATA.mkdir(mode=0o700, exist_ok=True)
                fd = os.open(DATA / f"{who}.jsonl.gz", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "ab") as f:
                    f.write(gzip.compress(line.encode()))
                    f.flush()
                    os.fsync(f.fileno())
            self.reply(204)

        def log_message(self, *a):
            pass

    print(f"dex1115 on http://{args.bind}:{args.port}  (meter: {args.meter})")
    ThreadingHTTPServer((args.bind, args.port), H).serve_forever()

def read_rows(path):
    """One gzip member per row. A damaged member is skipped, not fatal."""
    blob, i = path.read_bytes(), 0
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

def features(row):
    """Shape of the raw signal around one round, in % change. None if too gappy."""
    start, end = row.get("window") or (min(row["release"]), max(row["release"]) + 6)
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
            "pre_noise_pct": median([abs(b / a - 1) * 100 for a, b in zip(pre, pre[1:])]),
            "pre_trend_pct": (pre[-1] / pre[0] - 1) * 100}

def fit(args):
    X, y, groups, gappy = [], [], [], 0
    for path in sorted(DATA.glob("*.jsonl.gz")):
        # relabelling a window in the editor appends a new row: the last one wins
        latest = {(r["session"], r.get("origin", r.get("round"))): r for r in read_rows(path)}
        for row in latest.values():
            if row["answer"] is None:
                continue
            x = features(row)
            if x is None:
                gappy += 1
                continue
            X.append(x)
            y.append(int(row["answer"] == "yes"))
            groups.append(f"{path.name}:{row['session']}")
    print(f"{sum(y)} reads, {len(y) - sum(y)} not; {len(set(groups))} sessions; {gappy} too gappy to use")
    if len(set(y)) < 2 or len(set(groups)) < 2:
        sys.exit("need both answers, across at least two sessions")

    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import LeaveOneGroupOut
    names = list(X[0])
    M = [[x[n] for n in names] for x in X]
    new = lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                         class_weight="balanced", random_state=0)
    pred = [0.0] * len(y)
    for tr, te in LeaveOneGroupOut().split(M, y, groups):
        if len({y[i] for i in tr}) < 2:
            sys.exit("every training split needs both answers: record more sessions")
        model = new().fit([M[i] for i in tr], [y[i] for i in tr])
        for i, p in zip(te, model.predict_proba([M[i] for i in te])[:, 1]):
            pred[i] = p
    print("AUC on unseen sessions (0.5 = guessing)")
    print(f"  forest          {roc_auc_score(y, pred):.2f}")
    print(f"  biggest rise alone  {roc_auc_score(y, [x['rise_pct'] for x in X]):.2f}   <- the one to beat")
    joblib.dump({"model": new().fit(M, y), "features": names}, HERE / "forest.joblib")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["serve", "fit"])
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8115)
    ap.add_argument("--meter", default="http://127.0.0.1:8008/stream")
    a = ap.parse_args()
    serve(a) if a.command == "serve" else fit(a)
