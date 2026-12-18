"""Turn raw measurements into (1) a readable breakdown and (2) a reusable style preset (JSON)."""

import json
import time

import numpy as np


def classify(probe, vis, txt, aud):
    """Label the video's format (explainer, vlog, podcast clip and so on)."""
    sp = (aud.get("speech") or {}).get("speech_ratio", 0) if aud else 0
    cpm = vis["pace"]["cuts_per_min"]
    motion = np.mean([s.get("motion", 0) for s in vis["shots"]]) if vis["shots"] else 0
    vertical = probe["video"]["height"] > probe["video"]["width"]
    music = (aud or {}).get("music", {}).get("likely", False)
    sync = beat_sync(vis, aud)
    words_fast = (
        (txt.get("style") or {}).get("words_per_line", 9) <= 3 if txt.get("available") else False
    )
    labels = []
    if vertical and cpm > 25 and words_fast:
        labels.append("short-form talking edit (TikTok / Reels captions style)")
    if sync > 0.45 and music and sp < 0.3:
        labels.append("music / beat edit (cuts on the beat)")
    if sp > 0.6 and cpm < 12 and motion < 0.6:
        labels.append("talking head / podcast clip")
    if sp > 0.5 and 12 <= cpm <= 30 and not vertical:
        labels.append("YouTube explainer / documentary pacing")
    if motion > 1.5 and cpm > 20:
        labels.append("high-energy montage / vlog")
    if not labels:
        labels.append("general edit")
    return labels, sync


def beat_sync(vis, aud):
    """Return the share of cuts that land on a musical beat."""
    if not aud or not aud.get("beats") or len(vis["shots"]) < 3:
        return 0.0
    beats = np.array(aud["beats"])
    cuts = np.array([s["start"] for s in vis["shots"][1:]])
    near = [np.min(np.abs(beats - c)) <= 0.09 for c in cuts]
    return round(float(np.mean(near)), 2)


def preset(probe, vis, txt, aud, name="style"):
    """Build a reusable style preset from the analysis results."""
    v = probe["video"]
    g = vis["grade"]
    p = vis["pace"]
    labels, sync = classify(probe, vis, txt, aud)
    trans = {}
    for s in vis["shots"][1:]:
        trans[s["transition"]] = trans.get(s["transition"], 0) + 1
    cams = {}
    for s in vis["shots"]:
        cams[s["camera"]] = cams.get(s["camera"], 0) + 1
    ts = (txt or {}).get("style") or {}
    font = (txt or {}).get("font") or {}
    return {
        "name": name,
        "created": time.strftime("%Y-%m-%d"),
        "kind": labels,
        "format": {
            "width": v["width"],
            "height": v["height"],
            "aspect": v["aspect"],
            "fps": v["fps"],
            "codec": "h264",
            "bitrate_kbps": probe["file"]["bitrate_kbps"],
            "duration_s": probe["file"]["duration_s"],
        },
        "pacing": {
            "avg_shot_s": p["avg_shot_s"],
            "median_shot_s": p["median_shot_s"],
            "cuts_per_min": p["cuts_per_min"],
            "punch_in_ratio": round(p["punch_ins"] / max(p["shots"] - 1, 1), 2),
            "flash_ratio": round(p["flashes"] / max(p["shots"] - 1, 1), 2),
            "hook_cuts_first_3s": p["hook_cuts_first_3s"],
            "cut_on_beat": sync,
            "transitions": trans,
            "camera_moves": cams,
        },
        "grade": {
            "contrast": round((g["white_point"] - g["black_point"]) / 85, 2),
            "black_lift": round(max(g["black_point"] - 2, 0) / 100, 3),
            "midtone": g["midtone"],
            "saturation": round(g["saturation"] / 35, 2),
            "shadows_tint": [g["shadows_tint"]["a"], g["shadows_tint"]["b"]],
            "highlights_tint": [g["highlights_tint"]["a"], g["highlights_tint"]["b"]],
            "look": g["look"],
            "palette": g["palette"],
        },
        "captions": {
            "enabled": bool(ts.get("has_text")),
            "kinds": ts.get("kinds", []),
            "position": ts.get("position", "bottom third"),
            "words_per_line": int(ts.get("words_per_line", 3) or 3),
            "size": ts.get("avg_size", 0.045),
            "uppercase": ts.get("uppercase", True),
            "colour": ts.get("main_colour") or "#ffffff",
            "outline": ts.get("outline", True),
            "boxed": ts.get("boxed", False),
            "font": (font.get("closest_installed") or [{}])[0].get("font"),
            "weight": font.get("weight", "heavy"),
        },
        "audio": {
            "lufs": (probe.get("audio") or {}).get("lufs"),
            "bpm": ((aud or {}).get("tempo") or {}).get("bpm"),
            "music": (aud or {}).get("music", {}).get("likely"),
            "sfx_per_min": round(
                len((aud or {}).get("hits", [])) / max(probe["file"]["duration_s"], 1) * 60, 1
            ),
            "speech_wpm": ((aud or {}).get("speech") or {}).get("wpm"),
        },
    }


def report(probe, vis, txt, aud, pre):
    """plain-language breakdown, ordered like an editor would describe it."""
    p, g = vis["pace"], vis["grade"]
    L = []
    L.append(("What it is", "; ".join(pre["kind"])))
    L.append(
        (
            "Format",
            f"{pre['format']['width']}x{pre['format']['height']} ({pre['format']['aspect']}), {pre['format']['fps']} fps, "
            f"{probe['file']['duration_s']} s, {probe['file']['size_mb']} MB, {probe['video']['codec']} at {probe['file']['bitrate_kbps']} kb/s",
        )
    )
    L.append(("Exported from", ", ".join(probe["made_with"])))
    best = probe["platform_fit"][0]
    L.append(
        (
            "Best platform fit",
            f"{best['platform']} ({best['score']}/100)"
            + (f": {'; '.join(best['notes'])}" if best["notes"] else ""),
        )
    )
    L.append(
        (
            "Pacing",
            f"{p['shots']} shots, {p['cuts_per_min']} cuts per minute, average {p['avg_shot_s']} s (median {p['median_shot_s']} s); "
            f"{p['hook_cuts_first_3s']} cuts in the first 3 s; {p['punch_ins']} punch-in zooms, {p['flashes']} flash cuts; "
            f"{int(pre['pacing']['cut_on_beat'] * 100)}% of cuts land on a beat",
        )
    )
    cams = sorted(pre["pacing"]["camera_moves"].items(), key=lambda x: -x[1])[:4]
    L.append(("Camera / motion", ", ".join(f"{k} ({v})" for k, v in cams)))
    L.append(
        (
            "Colour grade",
            f"{'; '.join(g['look'])}. Blacks at {g['black_point']}, whites at {g['white_point']}, mids {g['midtone']}; "
            f"saturation {g['saturation']}%. Shadows lean {g['shadows_tint']['hue']}, highlights lean {g['highlights_tint']['hue']}.",
        )
    )
    if txt.get("available"):
        ts = txt["style"]
        f = txt.get("font") or {}
        fn = ", ".join(x["font"] for x in (f.get("closest_installed") or [])[:2])
        L.append(
            (
                "On-screen text",
                ts.get("summary", "none")
                + (
                    f"; {ts['position']}; size {round(ts.get('avg_size', 0) * 100, 1)}% of frame height"
                    f"{'; outlined' if ts.get('outline') else ''}{'; on a box' if ts.get('boxed') else ''}"
                    if ts.get("has_text")
                    else ""
                )
                + (f". Font weight {f.get('weight')}; closest installed fonts: {fn}" if fn else ""),
            )
        )
    else:
        L.append(("On-screen text", txt.get("note", "not scanned")))
    if aud and aud.get("has_audio"):
        sp = aud.get("speech") or {}
        L.append(
            (
                "Sound",
                f"loudness {(probe.get('audio') or {}).get('lufs')} LUFS; "
                + (
                    f"speech {sp.get('wpm')} words/min, {int(sp.get('speech_ratio', 0) * 100)}% of runtime; "
                    if sp
                    else ""
                )
                + (
                    f"music likely at ~{aud['tempo']['bpm']} BPM; "
                    if aud.get("music", {}).get("likely") and aud.get("tempo")
                    else "no steady music bed; "
                )
                + f"{len(aud.get('hits', []))} hard hits/SFX",
            )
        )
        if sp.get("hook"):
            L.append(("Hook (first 3 s)", sp["hook"]))
    return [{"label": a, "text": b} for a, b in L]


def save(pre, path):
    """Save a style preset as JSON."""
    with open(path, "w") as f:
        json.dump(pre, f, indent=2)
