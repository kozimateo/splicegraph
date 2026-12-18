"""Apply a saved style preset to new footage: reframe, re-cut (punch-ins on words/beats), grade, styled captions, loudness, export."""

import json
import os
import subprocess
import tempfile

import cv2
import numpy as np

from . import audio as A
from .probe import describe


def _hex_to_ass(h):
    h = h.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def face_track(path, start, end, W, H, tw, th, fps=2.0):
    """Horizontal crop centre: faces if OpenCV's face model is available, else the column with most motion (subject)."""
    from .visual import frames

    xml = os.path.join(
        getattr(cv2, "data", None).haarcascades if hasattr(cv2, "data") else "",
        "haarcascade_frontalface_default.xml",
    )
    cas = cv2.CascadeClassifier(xml) if os.path.exists(xml) else None
    xs = []
    prev = None
    colw = None
    for t, img in frames(path, fps, 480):
        if t < start or t > end:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if cas is not None and not cas.empty():
            f = cas.detectMultiScale(g, 1.15, 5, minSize=(24, 24))
            if len(f):
                x, y, w, h = max(f, key=lambda r: r[2] * r[3])
                xs.append((x + w / 2) / img.shape[1])
                continue
        if prev is not None:
            d = np.abs(g.astype(np.int16) - prev.astype(np.int16)).mean(0)
            colw = d if colw is None else colw + d
        prev = g
    if xs:
        return float(np.median(xs))
    if colw is not None and colw.sum() > 0:
        k = np.convolve(colw, np.ones(60) / 60, "same")
        return float(np.argmax(k) / len(k)) * 0.5 + 0.25  # pulled toward centre
    return 0.5


def build_cuts(seg_start, seg_end, pre, words, beats):
    """Split the range into shots of ~avg_shot_s, snapped to word starts or beats; alternate punch-in zoom."""
    target = max(min(pre["pacing"].get("avg_shot_s", 3.0), 8.0), 0.6)
    marks = sorted(
        set(
            [w["s"] for w in words if seg_start < w["s"] < seg_end]
            + [b for b in beats if seg_start < b < seg_end]
        )
    )
    use_beats = pre["pacing"].get("cut_on_beat", 0) > 0.4 and beats
    if use_beats:
        marks = [b for b in beats if seg_start < b < seg_end]
    cuts = [seg_start]
    t = seg_start
    while t + target < seg_end - 0.4:
        want = t + target
        cand = [m for m in marks if t + target * 0.6 < m < t + target * 1.5]
        nxt = min(cand, key=lambda m: abs(m - want)) if cand else want
        cuts.append(round(nxt, 3))
        t = nxt
    cuts.append(seg_end)
    punch = pre["pacing"].get("punch_in_ratio", 0.3)
    shots = []
    for i in range(len(cuts) - 1):
        z = 1.0
        if punch > 0.05 and i % max(int(round(1 / max(punch, 0.15))), 1) == 1:
            z = 1.18
        shots.append({"a": cuts[i], "b": cuts[i + 1], "zoom": z})
    return shots


def captions_ass(words, pre, W, H, start, out):
    """Write word-timed captions in ASS format matching the preset's style."""
    c = pre["captions"]
    n = max(int(c.get("words_per_line", 3)), 1)
    size = max(int(H * float(c.get("size", 0.05)) * 1.25), 24)
    y = {"bottom third": int(H * 0.26), "centre": int(H * 0.45), "top": int(H * 0.8)}.get(
        c.get("position"), int(H * 0.26)
    )
    font = (c.get("font") or "Montserrat").rsplit(".", 1)[0].replace("-", " ")
    outline = 6 if c.get("outline") else 0
    border = 3 if c.get("boxed") else 1
    col = _hex_to_ass(c.get("colour") or "#ffffff")
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {W}",
        f"PlayResY: {H}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,{font},{size},{col},&H0000FFFF,&H00000000,&H80000000,{-1 if c.get('weight') != 'light' else 0},0,0,0,100,100,0,0,{border},{outline},0,2,60,60,{y},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    def ts(x):
        x = max(x, 0)
        return f"{int(x // 3600)}:{int(x % 3600 // 60):02d}:{x % 60:05.2f}"

    for i in range(0, len(words), n):
        grp = words[i : i + n]
        txt = " ".join(w["w"] for w in grp)
        if c.get("uppercase", True):
            txt = txt.upper()
        a, b = (
            grp[0]["s"] - start,
            (words[i + n]["s"] if i + n < len(words) else grp[-1]["e"] + 0.3) - start,
        )
        lines.append(f"Dialogue: 0,{ts(a)},{ts(b)},Cap,,0,0,0,,{txt.replace(',', '‚')}")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def source_grade(path, start, end):
    """Measure the colour balance of the source footage."""
    from .visual import _grade, frames

    F = [img for t, img in frames(path, 2.0) if start <= t <= end]
    return _grade(F) if F else None


def grade_filter(pre, src=None):
    """Match the target grade relative to the source footage (so already-graded clips are not pushed twice)."""
    g = pre["grade"]
    t_range = g.get("contrast", 1.0) * 85
    t_sat = g.get("saturation", 1.0) * 35
    if src:
        s_range = max(src["white_point"] - src["black_point"], 10)
        s_sat = max(src["saturation"], 3)
        con = t_range / s_range
        sat = t_sat / s_sat
        sa = g["shadows_tint"][0] - src["shadows_tint"]["a"]
        sb = g["shadows_tint"][1] - src["shadows_tint"]["b"]
        ha = g["highlights_tint"][0] - src["highlights_tint"]["a"]
        hb = g["highlights_tint"][1] - src["highlights_tint"]["b"]
        mid = (g.get("midtone", 50) - src["midtone"]) / 300
    else:
        con, sat = g.get("contrast", 1.0), g.get("saturation", 1.0)
        (sa, sb), (ha, hb) = g.get("shadows_tint", [0, 0]), g.get("highlights_tint", [0, 0])
        mid = (g.get("midtone", 50) - 50) / 300
    con = min(max(con, 0.75), 1.35)
    sat = min(max(sat, 0.5), 1.5)
    mid = min(max(mid, -0.08), 0.08)
    lift = min(g.get("black_lift", 0), 0.1)
    k = 0.010
    cb = (
        f"colorbalance=rs={(sa * 0.5 + sb * 0.2) * k:.3f}:bs={-sb * k:.3f}:gs={-sa * k * 0.6:.3f}:"
        f"rh={(ha * 0.5 + hb * 0.2) * k:.3f}:bh={-hb * k:.3f}:gh={-ha * k * 0.6:.3f}"
    )
    curves = f"curves=all='0/{lift:.3f} 0.5/{0.5 + mid:.3f} 1/{1 - lift * 0.3:.3f}'"
    return f"eq=contrast={con:.2f}:saturation={sat:.2f},{cb},{curves}"


def remake(src, preset, out, start=0.0, end=None, captions=True, model="small", log=print):
    """Re-edit a video to match a saved style preset."""
    if isinstance(preset, str):
        with open(preset, encoding="utf-8") as fh:
            pre = json.load(fh)
    else:
        pre = preset
    info = describe(src)
    sw, sh = info["video"]["width"], info["video"]["height"]
    end = min(end or info["file"]["duration_s"], info["file"]["duration_s"])
    W, H = pre["format"]["width"], pre["format"]["height"]
    if max(W, H) > 1920:
        s = 1920 / max(W, H)
        W, H = int(W * s / 2) * 2, int(H * s / 2) * 2
    fps = pre["format"].get("fps") or 30
    tmp = tempfile.mkdtemp(prefix="vdna_")
    # words + beats for cutting
    log("transcribing")
    tr = A.transcribe(src, model) if captions else None
    words = [w for w in (tr or {}).get("words", []) if start <= w["s"] < end]
    env, hop = A.onset_env(A.load(src))
    _, beats = A.tempo_and_beats(env, hop)
    shots = build_cuts(start, end, pre, words, beats or [])
    log(f"{len(shots)} shots")
    # reframe crop to target aspect, centred on faces
    tar = W / H
    if sw / sh > tar:
        ch, cw = sh, int(sh * tar / 2) * 2
    else:
        cw, ch = sw, int(sw / tar / 2) * 2
    cx = face_track(src, start, end, sw, sh, cw, ch) if sw / sh > tar + 0.05 else 0.5
    x0 = int(min(max(cx * sw - cw / 2, 0), sw - cw))
    y0 = int((sh - ch) / 2)
    parts = []
    for i, s in enumerate(shots):
        zw, zh = int(cw / s["zoom"] / 2) * 2, int(ch / s["zoom"] / 2) * 2
        zx, zy = x0 + (cw - zw) // 2, y0 + (ch - zh) // 3
        p = os.path.join(tmp, f"p{i:04d}.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{s['a']:.3f}",
                "-to",
                f"{s['b']:.3f}",
                "-i",
                src,
                "-vf",
                f"crop={zw}:{zh}:{zx}:{zy},scale={W}:{H}:flags=lanczos,fps={fps},format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                p,
            ],
            check=True,
        )
        parts.append(p)
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w", encoding="utf-8") as fh:
        fh.write("".join(f"file '{p}'\n" for p in parts))
    joined = os.path.join(tmp, "joined.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            lst,
            "-c",
            "copy",
            joined,
        ],
        check=True,
    )
    vf = grade_filter(pre, source_grade(src, start, end))
    if captions and words and pre["captions"].get("enabled", True):
        ass = os.path.join(tmp, "caps.ass")
        captions_ass(words, pre, W, H, start, ass)
        vf += f",subtitles='{ass}'"
    lufs = pre["audio"].get("lufs") or -14
    br = int(min(max(pre["format"].get("bitrate_kbps") or 8000, 3000), 20000))
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            joined,
            "-vf",
            vf,
            "-af",
            f"loudnorm=I={max(min(lufs, -8), -20)}:TP=-1.0:LRA=9",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-b:v",
            f"{br}k",
            "-maxrate",
            f"{int(br * 1.5)}k",
            "-bufsize",
            f"{br * 2}k",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            out,
        ],
        check=True,
    )
    log("done " + out)
    return {"out": out, "shots": len(shots), "size": [W, H], "start": start, "end": end}
