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
            if path in ("/", "/train.html"):
                return self.reply(200, (HERE / "train.html").read_bytes(), "text/html; charset=utf-8")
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

def features(samples, e):
    inside = [g for t, g in samples if g and e.t_start <= t <= e.t_peak]
    before = [g for t, g in samples if g and e.t_start - 3 <= t < e.t_start]
    total = abs(e.peak_g - e.pre_g)
    step = max((abs(b - a) for a, b in zip(inside, inside[1:])), default=total)
    half = (e.pre_g + e.peak_g) / 2
    rec = next((t - e.t_peak for t, g in samples
                if g and e.t_peak < t and e.direction * (g - half) <= 0), -1)
    return {"direction": e.direction, "amp_pct": e.amp_pct, "rise_s": e.duration,
            "rate_pct_s": e.rate_pct_s, "rebound": int(e.rebound), "half_recovery_s": rec,
            "max_step_share": step / total if total else 1,
            "pre_noise_pct": median([abs(b / a - 1) * 100 for a, b in zip(before, before[1:])] or [0])}

def candidates(row):
    """Detector events that fall in this row's response window."""
    from elron1115 import Detector, load_params
    det = Detector(load_params())
    events = [ev for t, g in row["samples"] if (ev := det.feed(t, g))]
    if (last := det.flush()):
        events.append(last)
    lo, hi = min(row["release"]), max(row["release"]) + 4
    return [e for e in events if lo <= e.t_start <= hi]

def fit(args):
    sys.path.insert(0, str(pathlib.Path(args.elron).resolve()))
    X, y, groups, missed = [], [], [], 0
    for path in sorted(DATA.glob("*.jsonl.gz")):
        for row in read_rows(path):
            junk = row["mode"] == "junk"
            if row["answer"] is None:
                continue
            found = candidates(row)
            if not junk and found:                  # one per round: the biggest
                found = [max(found, key=lambda e: e.amp_pct)]
            missed += row["answer"] == "yes" and not found
            for e in found:
                X.append(features(row["samples"], e))
                y.append(int(row["answer"] == "yes"))
                groups.append(f"{path.name}:{row['session']}")
    print(f"{sum(y)} reads, {len(y) - sum(y)} not; {len(set(groups))} sessions; "
          f"{missed} rounds you called a read that the detector missed")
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
    print(f"  amplitude only  {roc_auc_score(y, [x['amp_pct'] for x in X]):.2f}   <- the one to beat")
    joblib.dump({"model": new().fit(M, y), "features": names}, HERE / "forest.joblib")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["serve", "fit"])
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8115)
    ap.add_argument("--meter", default="http://127.0.0.1:8008/stream")
    ap.add_argument("--elron", default=str(HERE.parent / "elron1115"))
    a = ap.parse_args()
    serve(a) if a.command == "serve" else fit(a)
