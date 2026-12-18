"""On-screen text: OCR, caption style (word-by-word, karaoke, titles), size, position, colour, outline, closest installed font."""

import glob
import os

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:  # OCR is optional
    pytesseract = None

OW = 720


def _frames(path, fps):
    from .visual import frames

    return frames(path, fps, OW)


def _text_colour(img, box):
    x, y, w, h = box
    roi = img[y : y + h, x : x + w]
    if roi.size == 0:
        return None
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.int16)
    edge = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    fg = np.abs(g - np.median(edge)) > 60  # glyph pixels differ from the surround
    if fg.sum() < 5:
        return None
    t = roi[fg].mean(0)
    b = roi[~fg].mean(0)
    # outline: dark ring right around bright glyphs
    dil = cv2.dilate(fg.astype(np.uint8), np.ones((3, 3), np.uint8), 2).astype(bool) & ~fg
    ring = roi[dil].mean(0) if dil.any() else b
    outline = float(np.mean(t)) - float(np.mean(ring)) > 90 and float(np.mean(ring)) < 70
    boxbg = float(np.std(roi[~fg])) < 18
    return {"fill": _bgr_hex(t), "behind": _bgr_hex(b), "outline": outline, "solid_box": boxbg}


def _bgr_hex(c):
    """Convert an OpenCV BGR colour to a #rrggbb string."""
    return f"#{int(c[2]):02x}{int(c[1]):02x}{int(c[0]):02x}"


def scan(path, duration, fps=2.0):
    """Detect on-screen text and its styling across a video."""
    if pytesseract is None:
        return {
            "available": False,
            "note": "Install Tesseract OCR and pytesseract to read on-screen text.",
        }
    hits = []
    samples = 0
    for t, img in _frames(path, fps):
        samples += 1
        H, W = img.shape[:2]
        d = pytesseract.image_to_data(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
            output_type=pytesseract.Output.DICT,
            config="--psm 11",
        )
        words = []
        for i, w in enumerate(d["text"]):
            w = w.strip()
            if len(w) < 2 or float(d["conf"][i]) < 70 or not any(c.isalnum() for c in w):
                continue
            words.append(
                {
                    "w": w,
                    "x": d["left"][i],
                    "y": d["top"][i],
                    "bw": d["width"][i],
                    "bh": d["height"][i],
                }
            )
        if not words:
            continue
        # group into lines by y
        words.sort(key=lambda q: (q["y"], q["x"]))
        lines = []
        for q in words:
            if lines and abs(lines[-1][-1]["y"] - q["y"]) < q["bh"] * 0.6:
                lines[-1].append(q)
            else:
                lines.append([q])
        for ln in lines:
            x0 = min(q["x"] for q in ln)
            y0 = min(q["y"] for q in ln)
            x1 = max(q["x"] + q["bw"] for q in ln)
            y1 = max(q["y"] + q["bh"] for q in ln)
            txt = " ".join(q["w"] for q in ln)
            col = _text_colour(img, (x0, y0, x1 - x0, y1 - y0)) or {}
            hits.append(
                dict(
                    t=round(t, 2),
                    text=txt,
                    words=len(ln),
                    y=round((y0 + y1) / 2 / H, 3),
                    x=round((x0 + x1) / 2 / W, 3),
                    size=round((y1 - y0) / H, 3),
                    upper=sum(c.isupper() for c in txt) / max(sum(c.isalpha() for c in txt), 1),
                    **col,
                )
            )
    return {
        "available": True,
        "samples": samples,
        "items": hits,
        "style": _style(hits, duration, samples),
        "font": _font_guess(path, hits),
    }


def _style(hits, duration, samples):
    if not hits:
        return {"has_text": False, "summary": "No readable on-screen text."}
    frames_with = len({h["t"] for h in hits})
    caps = [h for h in hits if 0.55 < h["y"] < 0.92]
    tops = [h for h in hits if h["y"] < 0.25]
    mids = [h for h in hits if 0.3 < h["y"] < 0.55]
    wpl = np.median([h["words"] for h in hits])
    changes = len({h["text"] for h in hits}) / max(frames_with, 1)
    kind = []
    if wpl <= 3 and changes > 0.6:
        kind.append("word-by-word / short-burst captions (TikTok style)")
    elif caps:
        kind.append("subtitle lines at the bottom")
    if mids:
        kind.append("centre captions")
    if tops:
        kind.append("title / hook text at the top")
    fills = [h.get("fill") for h in hits if h.get("fill")]
    main = max(set(fills), key=fills.count) if fills else None
    return {
        "has_text": True,
        "coverage": round(frames_with / max(samples, 1), 2),
        "kinds": kind or ["occasional text"],
        "position": (
            "bottom third"
            if len(caps) >= max(len(mids), len(tops))
            else "centre"
            if len(mids) >= len(tops)
            else "top"
        ),
        "words_per_line": float(wpl),
        "avg_size": round(float(np.median([h["size"] for h in hits])), 3),
        "uppercase": bool(np.mean([h["upper"] for h in hits]) > 0.7),
        "main_colour": main,
        "outline": bool(np.mean([h.get("outline", False) for h in hits]) > 0.4),
        "boxed": bool(np.mean([h.get("solid_box", False) for h in hits]) > 0.5),
        "summary": f"{', '.join(kind) or 'occasional text'}; {'UPPERCASE' if np.mean([h['upper'] for h in hits]) > 0.7 else 'mixed case'}; "
        f"~{int(wpl)} words per line; colour {main}",
    }


def _font_dirs():
    out = []
    for d in (
        "~/.fonts",
        "~/Library/Fonts",
        "/Library/Fonts",
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        "C:/Windows/Fonts",
        os.path.join(os.path.dirname(__file__), "..", "fonts"),
    ):
        out += glob.glob(os.path.join(os.path.expanduser(d), "**", "*.[ot]tf"), recursive=True)
    return out


def _font_guess(path, hits, top=3):
    """Render the most-seen word in each installed font and compare glyph masks with the frame crop."""
    if not hits:
        return None
    from PIL import Image, ImageDraw, ImageFont

    best_hit = max(hits, key=lambda h: (h["size"], len(h["text"])))
    word = max(best_hit["text"].split(), key=len)
    if len(word) < 3:
        return None
    t = best_hit["t"]
    img = None
    for tt, im in _frames(path, 2.0):
        if abs(tt - t) < 0.01:
            img = im
            break
    if img is None:
        return None
    H, W = img.shape[:2]
    cy, sz = int(best_hit["y"] * H), int(best_hit["size"] * H)
    band = cv2.cvtColor(img[max(cy - sz, 0) : cy + sz, :], cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (m > 0).mean() > 0.5:
        m = 255 - m
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    target = cv2.resize(m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], (200, 50))
    scores = []
    for f in _font_dirs()[:400]:
        try:
            font = ImageFont.truetype(f, 64)
        except Exception:
            continue
        im = Image.new("L", (64 * len(best_hit["text"]) + 40, 110), 0)
        ImageDraw.Draw(im).text(
            (10, 10),
            best_hit["text"].upper() if best_hit["upper"] > 0.7 else best_hit["text"],
            font=font,
            fill=255,
        )
        a = np.array(im)
        ys2, xs2 = np.nonzero(a)
        if len(xs2) < 20:
            continue
        r = cv2.resize(a[ys2.min() : ys2.max() + 1, xs2.min() : xs2.max() + 1], (200, 50))
        s = float(
            cv2.matchTemplate(
                target.astype(np.float32), r.astype(np.float32), cv2.TM_CCOEFF_NORMED
            ).max()
        )
        scores.append((s, os.path.basename(f)))
    scores.sort(reverse=True)
    weight = (
        "heavy"
        if (target > 0).mean() > 0.38
        else "regular"
        if (target > 0).mean() > 0.22
        else "light"
    )
    return {
        "sample": best_hit["text"],
        "weight": weight,
        "closest_installed": [{"font": n, "match": round(s, 3)} for s, n in scores[:top]],
        "note": "Closest match among fonts installed on this computer; install likely candidates (Montserrat, Poppins, "
        "Inter, The Bold Font, Komika Axis, Proxima Nova) to improve it.",
    }
