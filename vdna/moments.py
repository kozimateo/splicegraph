"""Find the strongest moments for clips: speech that completes a thought, energy peaks, reactions, numbers, questions."""

import re

import numpy as np

HOOK_WORDS = re.compile(
    r"\b(never|nobody|secret|crazy|insane|why|how|what|wait|actually|biggest|worst|best|first|only|million|billion|"
    r"\d+|stop|truth|mistake|nobody|everyone|watch|look|imagine)\b",
    re.I,
)


def find(analysis, n=5, min_s=15, max_s=45):
    """Rank self-contained clip candidates in an analysed video."""
    aud = analysis.get("audio") or {}
    tr = aud.get("transcript")
    shots = analysis["visual"]["shots"]
    analysis["visual"]["duration"]
    hits = np.array(aud.get("hits") or [])
    # candidate windows: sentence-aligned if we have a transcript, else shot-aligned
    if tr and tr["lines"]:
        L = tr["lines"]
        cands = []
        for i in range(len(L)):
            j = i
            start = L[i]["start"]
            while j < len(L) and L[j]["end"] - start < min_s:
                j += 1
            while j < len(L) and L[j]["end"] - start <= max_s:
                cands.append((start, L[j]["end"], " ".join(x["text"] for x in L[i : j + 1])))
                j += 1
    else:
        cands = []
        for i in range(len(shots)):
            for j in range(i, len(shots)):
                a, b = shots[i]["start"], shots[j]["end"]
                if min_s <= b - a <= max_s:
                    cands.append((a, b, ""))
    scored = []
    for a, b, text in cands:
        seg = [s for s in shots if a <= s["start"] < b]
        cuts = len(seg) / (b - a) * 60
        mot = np.mean([s.get("motion", 0) for s in seg]) if seg else 0
        h = int(((hits >= a) & (hits < b)).sum()) if len(hits) else 0
        first = text.split(".")[0][:160]
        hook = len(HOOK_WORDS.findall(first)) + (1.5 if "?" in first else 0)
        payoff = 1.0 if re.search(r"[.!?]\s*$", text.strip()) else 0.0
        dens = len(text.split()) / (b - a) if text else 0
        score = (
            2.2 * hook
            + 1.2 * payoff
            + 0.6 * min(dens, 3.5)
            + 0.04 * min(cuts, 60)
            + 0.5 * min(mot, 3)
            + 0.25 * min(h, 8)
        )
        why = []
        if hook:
            why.append("strong first line" + (" (question)" if "?" in first else ""))
        if payoff:
            why.append("ends on a complete thought")
        if h:
            why.append(f"{h} sound hits")
        if cuts > 25:
            why.append("fast cutting")
        scored.append(
            {
                "start": round(float(a), 2),
                "end": round(float(b), 2),
                "score": round(float(score), 2),
                "why": why,
                "text": text[:300],
            }
        )
    scored.sort(key=lambda x: -x["score"])
    out = []
    for c in scored:
        if all(c["end"] <= o["start"] or c["start"] >= o["end"] for o in out):
            out.append(c)
        if len(out) >= n:
            break
    return sorted(out, key=lambda x: x["start"])
