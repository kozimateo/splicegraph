"""One call that runs every analyser and returns a single JSON-able result."""

from . import audio, moments, probe, style, text, visual


def run(path, ocr=True, transcript=True, model="small", name="style", log=print):
    """Analyse a video and return the report, best moments and reusable style preset."""
    log("reading file")
    P = probe.describe(path)
    log("cuts, motion and colour")
    V = visual.analyze(path)
    log("on-screen text")
    T = text.scan(path, V["duration"]) if ocr else {"available": False, "note": "OCR off"}
    log("sound and speech")
    Au = (
        audio.analyze(path, transcript=transcript, model=model)
        if P["audio"]
        else {"has_audio": False}
    )
    pre = style.preset(P, V, T, Au, name)
    rep = style.report(P, V, T, Au, pre)
    res = {"file": P, "visual": V, "text": T, "audio": Au, "preset": pre, "report": rep}
    res["moments"] = moments.find(res)
    return res
