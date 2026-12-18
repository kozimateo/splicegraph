"""File-level facts: container, codecs, size, frame rate, bitrate, loudness, encoder fingerprint, platform fit."""

import json
import re
import subprocess

PLATFORMS = {
    "TikTok": {"ar": (9, 16), "max_s": 600, "best_s": (15, 60), "min_h": 1280},
    "Instagram Reels": {"ar": (9, 16), "max_s": 180, "best_s": (7, 45), "min_h": 1280},
    "YouTube Shorts": {"ar": (9, 16), "max_s": 180, "best_s": (20, 59), "min_h": 1280},
    "YouTube": {"ar": (16, 9), "max_s": None, "best_s": (300, 1500), "min_h": 1080},
    "X / Twitter": {"ar": (16, 9), "max_s": 140, "best_s": (15, 45), "min_h": 720},
}

# encoder / handler strings that editing apps and phones leave in files
FINGERPRINTS = [
    (r"capcut|bytedance|jianying", "CapCut"),
    (r"premiere|adobe", "Adobe Premiere / Media Encoder"),
    (r"davinci|resolve|blackmagic", "DaVinci Resolve"),
    (r"final cut|apple prores|fcp", "Final Cut Pro"),
    (r"inshot", "InShot"),
    (r"vn video|vlognow", "VN"),
    (r"handbrake", "HandBrake"),
    (r"obs", "OBS Studio"),
    (r"core media|apple|iphone", "Apple device / Photos"),
    (r"android|samsung|google", "Android device"),
    (r"isom.*lavf|lavf", "FFmpeg-based export (many web apps, TikTok/IG re-encode)"),
]


def ffprobe(path):
    """Return ffprobe's JSON description of a media file."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        raise ValueError("This file could not be read as a video.")
    return json.loads(r.stdout)


def loudness(path):
    """Measure integrated loudness (LUFS) and true peak."""
    r = subprocess.run(
        ["ffmpeg", "-nostats", "-i", path, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    t = r.stderr

    def grab(p):
        m = re.findall(p, t)
        return float(m[-1]) if m else None

    return {
        "lufs": grab(r"I:\s+(-?[\d.]+) LUFS"),
        "lra": grab(r"LRA:\s+([\d.]+) LU"),
        "true_peak": grab(r"Peak:\s+(-?[\d.]+) dBFS"),
    }


def _fps(s):
    try:
        a, b = s.split("/")
        return round(float(a) / float(b), 3) if float(b) else None
    except Exception:
        return None


def describe(path):
    """Return format, codec, frame rate and loudness details for a file."""
    j = ffprobe(path)
    fmt = j.get("format", {})
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    if not v:
        raise ValueError("No video stream found.")
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) in (90, 270):
        w, h = h, w
    dur = float(fmt.get("duration") or v.get("duration") or 0)
    tags = {**(fmt.get("tags") or {}), **(v.get("tags") or {})}
    blob = (
        " ".join(f"{k}={val}" for k, val in tags.items()).lower()
        + " "
        + str(fmt.get("format_name", ""))
    )
    made_with = [name for pat, name in FINGERPRINTS if re.search(pat, blob)]
    info = {
        "file": {
            "container": fmt.get("format_long_name"),
            "size_mb": round(int(fmt.get("size", 0)) / 1e6, 2),
            "duration_s": round(dur, 2),
            "bitrate_kbps": round(int(fmt.get("bit_rate", 0)) / 1000),
        },
        "video": {
            "codec": v.get("codec_name"),
            "profile": v.get("profile"),
            "width": w,
            "height": h,
            "aspect": _aspect(w, h),
            "fps": _fps(v.get("avg_frame_rate", "0/1")),
            "pix_fmt": v.get("pix_fmt"),
            "bitrate_kbps": round(int(v.get("bit_rate", 0) or 0) / 1000) or None,
            "color": {
                "space": v.get("color_space"),
                "transfer": v.get("color_transfer"),
                "primaries": v.get("color_primaries"),
            },
            "hdr": v.get("color_transfer") in ("smpte2084", "arib-std-b67"),
        },
        "audio": (
            {
                "codec": a.get("codec_name"),
                "sample_rate": int(a.get("sample_rate", 0)),
                "channels": a.get("channels"),
                "bitrate_kbps": round(int(a.get("bit_rate", 0) or 0) / 1000) or None,
            }
            if a
            else None
        ),
        "tags": {k: str(val)[:120] for k, val in tags.items()},
        "made_with": made_with or ["unknown (no editor fingerprint in metadata)"],
    }
    if a:
        info["audio"].update(loudness(path))
    info["quality"] = quality_notes(info)
    info["platform_fit"] = platform_fit(w, h, dur)
    return info


def _aspect(w, h):
    from math import gcd

    g = gcd(w, h)
    r = w / h
    for name, val in (
        ("9:16", 9 / 16),
        ("4:5", 4 / 5),
        ("1:1", 1),
        ("16:9", 16 / 9),
        ("2:1", 2),
        ("21:9", 21 / 9),
    ):
        if abs(r - val) < 0.02:
            return name
    return f"{w // g}:{h // g}"


def quality_notes(i):
    """Return plain-language notes about encoding quality."""
    v, a, out = i["video"], i["audio"], []
    px = v["width"] * v["height"]
    bpp = (v["bitrate_kbps"] or i["file"]["bitrate_kbps"]) * 1000 / max(px * (v["fps"] or 30), 1)
    out.append(
        f"{v['width']}x{v['height']} at {v['fps']} fps, {v['codec']}; {bpp:.3f} bits per pixel"
        + (
            " (low: visible compression likely)"
            if bpp < 0.04
            else " (healthy)"
            if bpp > 0.07
            else ""
        )
    )
    if a and a.get("lufs") is not None:
        L = a["lufs"]
        out.append(
            f"Loudness {L} LUFS"
            + (
                " (quiet for social; most short-form sits near -14 to -9)"
                if L < -18
                else " (very loud, likely limited hard)"
                if L > -8
                else ""
            )
        )
    if v.get("hdr"):
        out.append("HDR transfer: social apps may tone-map it unpredictably.")
    return out


def platform_fit(w, h, dur):
    """Score how well the format fits each social platform."""
    out = []
    for name, p in PLATFORMS.items():
        ar = p["ar"][0] / p["ar"][1]
        r = w / h
        score = 100
        notes = []
        if abs(r - ar) > 0.05:
            score -= 45
            notes.append(f"aspect {w}:{h} vs native {p['ar'][0]}:{p['ar'][1]}")
        if p["max_s"] and dur > p["max_s"]:
            score -= 40
            notes.append(f"longer than {p['max_s']} s limit")
        lo, hi = p["best_s"]
        if not (lo <= dur <= hi):
            score -= 10
            notes.append(f"typical sweet spot {lo}-{hi} s")
        if max(w, h) < p["min_h"]:
            score -= 15
            notes.append("below recommended resolution")
        out.append({"platform": name, "score": max(score, 0), "notes": notes})
    return sorted(out, key=lambda x: -x["score"])
