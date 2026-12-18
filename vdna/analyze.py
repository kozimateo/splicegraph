"""One call that runs every analyser and returns a single JSON-able result."""
from . import audio, moments, probe, style, text, visual


def run(path, ocr=True, transcript=True, model="small", name="style", log=print):
    log("reading file"); P = probe.describe(path)
    log("cuts, motion and colour"); V = visual.analyze(path)
    log("on-screen text"); T = text.scan(path, V["duration"]) if ocr else dict(available=False, note="OCR off")
    log("sound and speech"); Au = audio.analyze(path, transcript=transcript, model=model) if P["audio"] else dict(has_audio=False)
    pre = style.preset(P, V, T, Au, name)
    rep = style.report(P, V, T, Au, pre)
    res = dict(file=P, visual=V, text=T, audio=Au, preset=pre, report=rep)
    res["moments"] = moments.find(res)
    return res
