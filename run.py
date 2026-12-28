#!/usr/bin/env python3
"""Flag reads in a session:  run.py SESSION.srt PROFILE [--threshold 0.7]"""
import argparse, pathlib, re
from bisect import bisect_left, bisect_right
from statistics import median
import index

def detect(rows, session, samples, threshold):
    # never train on the session being scored
    others = [r for r in rows if r["session"] != session]
    X, y, _ = index.dataset(others)
    if len(set(y)) < 2:
        raise ValueError("this profile needs reads and non-reads from other sessions")
    model = index.forest().fit(X, y)
    length = median(b - a for a, b in map(index.window, others))
    times = [s[0] for s in samples]
    spans, feats = [], []
    a = 5.0
    while times and a + length <= times[-1]:
        part = samples[bisect_left(times, a - 5):bisect_right(times, a + length)]
        x = None
        if all(g for _, g in part):
            x = index.features({"window": [a, a + length], "samples": part})
        if x:
            spans.append((a, a + length, x["rise_pct"]))
            feats.append(list(x.values()))
        a += 0.5
    scores = model.predict_proba(feats)[:, 1] if feats else []
    flags = []
    for p, (a, b, rise) in sorted(zip(scores, spans), reverse=True):
        if p >= threshold and all(b <= f["a"] or a >= f["b"] for f in flags):
            flags.append({"a": a, "b": b, "score": round(float(p), 2), "rise": round(rise, 2)})
    return {"flags": sorted(flags, key=lambda f: f["a"]), "trained_on": len(y)}

def parse_srt(text):
    out = []
    for block in text.replace("\r", "").split("\n\n"):
        lines = block.strip().split("\n")
        if len(lines) < 3 or not re.match(r"\d\d:", lines[1]):
            continue
        h, m, s = lines[1].split(" --> ")[0].replace(",", ".").split(":")
        t = int(h) * 3600 + int(m) * 60 + float(s)
        if lines[2] == "OPEN":
            out.append([t, None])
        elif re.fullmatch(r"[\d.]+", lines[2]):
            out.append([t, float(lines[2])])
    return sorted(out, key=lambda s: s[0])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("srt", type=pathlib.Path)
    ap.add_argument("profile")
    ap.add_argument("--threshold", type=float, default=0.7)
    a = ap.parse_args()
    rows = list(index.latest(index.profile(a.profile)).values())
    for f in detect(rows, a.srt.name, parse_srt(a.srt.read_text()), a.threshold)["flags"]:
        print(f"{f['a']:8.1f}s  score {f['score']:.2f}  rise {f['rise']:.1f}%")
