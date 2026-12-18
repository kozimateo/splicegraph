"""Splicegraph from the command line.

python cli.py analyze VIDEO [--save-style NAME] [--json out.json] [--no-ocr] [--model small]
python cli.py clips VIDEO --style NAME [--n 3] [--min 15] [--max 45]
python cli.py remake VIDEO --style NAME [--start 0] [--end 30] [--out out.mp4]
python cli.py styles
"""

import argparse
import json
import os
import re
import sys

from vdna import analyze, moments, remake

HERE = os.path.dirname(os.path.abspath(__file__))
STYLES = os.path.join(HERE, "presets")
OUT = os.path.join(HERE, "data", "exports")


def slug(s):
    """Return a filesystem-safe version of ``s``."""
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "style"


def style_path(name):
    """Return the path of a saved style by name or file path."""
    p = name if name.endswith(".json") else os.path.join(STYLES, slug(name) + ".json")
    if not os.path.exists(p):
        sys.exit(f"Style not found: {name}. Run `python cli.py styles` to list saved styles.")
    return p


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path, data, **kwargs):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, **kwargs)


def main():
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Splicegraph")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("video")
    a.add_argument("--save-style")
    a.add_argument("--json")
    a.add_argument("--no-ocr", action="store_true")
    a.add_argument("--no-speech", action="store_true")
    a.add_argument("--model", default="small")
    c = sub.add_parser("clips")
    c.add_argument("video")
    c.add_argument("--style", required=True)
    c.add_argument("--n", type=int, default=3)
    c.add_argument("--min", type=float, default=15)
    c.add_argument("--max", type=float, default=45)
    c.add_argument("--model", default="small")
    r = sub.add_parser("remake")
    r.add_argument("video")
    r.add_argument("--style", required=True)
    r.add_argument("--start", type=float, default=0)
    r.add_argument("--end", type=float)
    r.add_argument("--out")
    r.add_argument("--model", default="small")
    sub.add_parser("styles")
    x = ap.parse_args()
    os.makedirs(STYLES, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    if x.cmd == "styles":
        for f in sorted(os.listdir(STYLES)):
            if f.endswith(".json"):
                p = _read_json(os.path.join(STYLES, f))
                print(f"{f[:-5]:30} {', '.join(p.get('kind', []))}")
        return
    if x.cmd == "analyze":
        res = analyze.run(
            x.video,
            ocr=not x.no_ocr,
            transcript=not x.no_speech,
            model=x.model,
            name=x.save_style or "style",
        )
        for item in res["report"]:
            print(f"{item['label']:>18}  {item['text']}")
        print("\nBest moments:")
        for m in res["moments"]:
            print(
                f"  {m['start']:7.2f}-{m['end']:7.2f}  score {m['score']:5.2f}  {', '.join(m['why'])}"
            )
        if x.save_style:
            p = os.path.join(STYLES, slug(x.save_style) + ".json")
            _write_json(p, res["preset"], indent=2)
            print("\nSaved style", p)
        if x.json:
            res["visual"].pop("thumbs", None)
            _write_json(x.json, res, indent=1, default=float)
            print("Wrote", x.json)
        return
    pre = _read_json(style_path(x.style))
    if x.cmd == "remake":
        out = x.out or os.path.join(OUT, f"{slug(os.path.basename(x.video))}-{slug(x.style)}.mp4")
        remake.remake(x.video, pre, out, x.start, x.end, model=x.model)
        return
    if x.cmd == "clips":
        res = analyze.run(x.video, ocr=False, model=x.model)
        ms = moments.find(res, x.n, x.min, x.max)
        for i, m in enumerate(ms, 1):
            out = os.path.join(
                OUT, f"{slug(os.path.basename(x.video))}-clip{i}-{slug(x.style)}.mp4"
            )
            print(f"clip {i}: {m['start']}-{m['end']} ({', '.join(m['why'])})")
            remake.remake(x.video, pre, out, m["start"], m["end"], model=x.model)


if __name__ == "__main__":
    main()
