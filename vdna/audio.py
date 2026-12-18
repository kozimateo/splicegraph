"""Sound analysis: speech transcript and pace, music beat grid, loud hits (SFX), silences."""

import subprocess

import numpy as np

SR = 16000


def load(path):
    """Decode a file's audio track to mono samples."""
    b = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
    ).stdout
    return np.frombuffer(b, np.float32).copy()


def onset_env(a, hop=256, n=1024):
    """Compute the onset-strength envelope of an audio signal."""
    if len(a) < n:
        return np.zeros(1), hop
    frames = np.lib.stride_tricks.sliding_window_view(a, n)[::hop] * np.hanning(n)
    S = np.abs(np.fft.rfft(frames, axis=1))
    S = np.log1p(S * 10)
    flux = np.maximum(np.diff(S, axis=0), 0).sum(1)
    flux = np.concatenate([[0], flux])
    flux = (flux - flux.mean()) / (flux.std() + 1e-9)
    return flux, hop


def tempo_and_beats(env, hop):
    """Estimate tempo and beat times from an onset envelope."""
    fr = SR / hop
    if len(env) < fr * 4:
        return None, []
    ac = np.correlate(env, env, "full")[len(env) - 1 :]
    lo, hi = int(fr * 60 / 180), int(fr * 60 / 70)
    lag = lo + int(np.argmax(ac[lo:hi]))
    bpm = 60 * fr / lag
    # phase: pick offset with most onset energy
    ph = int(np.argmax([env[o::lag].sum() for o in range(lag)]))
    beats = [round((ph + k * lag) / fr, 3) for k in range(int((len(env) - ph) / lag) + 1)]
    strength = float(ac[lag] / (ac[0] + 1e-9))
    return {"bpm": round(bpm, 1), "regularity": round(strength, 2)}, beats


def hits(a, env, hop, top=40):
    """Loud transients (impacts, whooshes, SFX) = onset peaks well above local level."""
    fr = SR / hop
    out = []
    for i in range(2, len(env) - 2):
        if env[i] > 3.0 and env[i] == env[i - 2 : i + 3].max():
            out.append((float(env[i]), round(i / fr, 2)))
    out.sort(reverse=True)
    return sorted(t for _, t in out[:top])


def transcribe(path, model="small"):
    """Transcribe speech with word-level timestamps."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    m = WhisperModel(model, device="cpu", compute_type="int8")
    segs, info = m.transcribe(load(path), word_timestamps=True, vad_filter=True)
    words = []
    lines = []
    for s in segs:
        lines.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()})
        for w in s.words or []:
            words.append({"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2)})
    return {"language": info.language, "lines": lines, "words": words}


def analyze(path, transcript=True, model="small"):
    """Measure loudness, music, beats and speech in a file's audio."""
    a = load(path)
    dur = len(a) / SR
    if dur < 0.5:
        return {"has_audio": False}
    rms = np.sqrt(np.convolve(a * a, np.ones(SR // 20) / (SR // 20), "same"))
    db = 20 * np.log10(rms + 1e-9)
    silence = float((db < -45).mean())
    env, hop = onset_env(a)
    tb, beats = tempo_and_beats(env, hop)
    out = {
        "has_audio": True,
        "duration": round(dur, 2),
        "silence_ratio": round(silence, 2),
        "tempo": tb,
        "beats": beats[:2000],
        "hits": hits(a, env, hop),
    }
    if transcript:
        tr = transcribe(path, model)
        if tr:
            out["transcript"] = tr
            spoken = sum(w["e"] - w["s"] for w in tr["words"])
            out["speech"] = {
                "words": len(tr["words"]),
                "wpm": round(len(tr["words"]) / max(dur, 1) * 60),
                "speech_ratio": round(spoken / dur, 2),
                "hook": " ".join(w["w"] for w in tr["words"] if w["s"] < 3.0),
                "first_line": tr["lines"][0]["text"] if tr["lines"] else "",
            }
    # music guess: regular beat + low silence + energy between words
    reg = (tb or {}).get("regularity", 0)
    out["music"] = {"likely": bool(reg > 0.25 and silence < 0.3), "beat_regularity": reg}
    return out
