"""Picture analysis: cuts, shot lengths, pacing, zoom punches, camera motion, colour grade and palette."""

import subprocess

import cv2
import numpy as np

AW = 320  # analysis width


def frames(path, fps=8.0, w=AW):
    """Yield (t, BGR uint8) at a fixed analysis rate, small size, via ffmpeg (handles rotation)."""
    probe = (
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height:stream_side_data=rotation",
                "-of",
                "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
        )
        .stdout.split("\n")[0]
        .split(",")
    )
    W, H = int(probe[0]), int(probe[1])
    if len(probe) > 2 and probe[2].strip().lstrip("-") in ("90", "270"):
        W, H = H, W
    h = int(round(w * H / W / 2) * 2)
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "quiet",
            "-i",
            path,
            "-vf",
            f"fps={fps},scale={w}:{h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ],
        stdout=subprocess.PIPE,
    )
    n = w * h * 3
    i = 0
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            yield i / fps, np.frombuffer(b, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        if p.poll() is None:
            p.kill()
        p.stdout.close()
        p.wait()


def _hist(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hst = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hst, None).flatten()


def _zoom_between(a, b):
    """Estimate scale from a->b (punch-in if >1.05). Uses ECC-free template trick: best scale of b's centre inside a."""
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    h, w = ga.shape
    best = (0.0, 1.0)
    for s in (1.0, 1.1, 1.2, 1.3, 1.45, 1.6):
        cw, ch = int(w / s), int(h / s)
        crop = cv2.resize(gb, (cw, ch))
        if cw >= w or ch >= h:
            r = float(cv2.matchTemplate(ga, gb, cv2.TM_CCOEFF_NORMED).max())
        else:
            r = float(cv2.matchTemplate(ga, crop, cv2.TM_CCOEFF_NORMED).max())
        if r > best[0]:
            best = (r, s)
    return best  # (match, scale)


def analyze(path, fps=8.0):
    """Detect cuts, camera motion and colour grade in a video."""
    prev = None
    prevh = None
    diffs = []
    F = []
    ts = []
    flows = []
    for t, img in frames(path, fps):
        h = _hist(img)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            d_hist = cv2.compareHist(prevh, h, cv2.HISTCMP_BHATTACHARYYA)
            d_pix = float(np.mean(np.abs(g.astype(np.int16) - prev.astype(np.int16)))) / 255
            diffs.append((d_hist, d_pix))
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 2, 15, 2, 5, 1.1, 0)
            flows.append(_flow_stats(fl))
        prev, prevh = g, h
        ts.append(t)
        F.append(img)
    if len(F) < 2:
        raise ValueError("Video is too short to analyse.")
    dh = np.array([d[0] for d in diffs])
    dp = np.array([d[1] for d in diffs])
    # adaptive cut detection: big jump vs local median
    score = dh + dp * 2
    med = np.array([np.median(score[max(0, i - 12) : i + 12]) for i in range(len(score))])
    cut_idx = [i + 1 for i in range(len(score)) if score[i] > max(0.32, med[i] * 3.0)]
    cuts = [0] + [c for k, c in enumerate(cut_idx) if k == 0 or c - cut_idx[k - 1] > 1]
    dur = ts[-1] + 1 / fps
    shots = []
    for k, a in enumerate(cuts):
        b = cuts[k + 1] if k + 1 < len(cuts) else len(F)
        seg = F[a:b]
        st = {"start": round(ts[a], 2), "end": round(ts[b - 1] + 1 / fps, 2)}
        st["dur"] = round(st["end"] - st["start"], 2)
        st.update(_look(seg))
        st.update(
            _motion(flows[a : b - 1])
            if b - a > 2
            else {"camera": "static", "zoom_rate": 0.0, "shake": 0.0}
        )
        if k > 0:
            m, s = _zoom_between(F[a - 1], F[a])
            st["transition"] = (
                "punch-in"
                if (s > 1.05 and m > 0.55)
                else ("flash" if _flash(F[a - 1], F[a]) else "cut")
            )
        else:
            st["transition"] = "start"
        shots.append(st)
    lens = np.array([s["dur"] for s in shots])
    pace = {
        "shots": len(shots),
        "cuts_per_min": round(len(shots) / max(dur, 1e-6) * 60, 1),
        "avg_shot_s": round(float(lens.mean()), 2),
        "median_shot_s": round(float(np.median(lens)), 2),
        "shortest_s": round(float(lens.min()), 2),
        "longest_s": round(float(lens.max()), 2),
        "hook_cuts_first_3s": sum(1 for s in shots if 0 < s["start"] < 3.0),
        "punch_ins": sum(1 for s in shots if s["transition"] == "punch-in"),
        "flashes": sum(1 for s in shots if s["transition"] == "flash"),
    }
    pace["curve"] = _pace_curve(shots, dur)
    grade = _grade(F)
    return {
        "duration": round(dur, 2),
        "pace": pace,
        "grade": grade,
        "shots": shots,
        "thumbs": _keyframes(F, ts, shots),
    }


def _flash(a, b):
    return float(np.mean(b)) > 235 or float(np.mean(a)) > 235 or float(np.mean(b)) < 8


def _flow_stats(fl):
    h, w = fl.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
    fx, fy = fl[..., 0], fl[..., 1]
    div = float(np.mean(fx * cx + fy * cy))  # >0 zoom in, <0 zoom out
    return {
        "dx": float(np.median(fx)),
        "dy": float(np.median(fy)),
        "mag": float(np.mean(np.hypot(fx, fy))),
        "div": div,
    }


def _motion(fs):
    if not fs:
        return {"camera": "static", "zoom_rate": 0.0, "shake": 0.0}
    dx = np.array([f["dx"] for f in fs])
    dy = np.array([f["dy"] for f in fs])
    dv = np.array([f["div"] for f in fs])
    mag = np.array([f["mag"] for f in fs])
    shake = float(np.std(np.diff(dx)) + np.std(np.diff(dy))) if len(fs) > 2 else 0.0
    zr = float(np.mean(dv))
    if mag.mean() < 0.15:
        cam = "static"
    elif abs(zr) > 0.12 and abs(zr) > abs(dx.mean()) * 0.4:
        cam = "zoom in" if zr > 0 else "zoom out"
    elif abs(dx.mean()) > abs(dy.mean()) and abs(dx.mean()) > 0.2:
        cam = "pan " + ("left" if dx.mean() > 0 else "right")
    elif abs(dy.mean()) > 0.2:
        cam = "tilt " + ("up" if dy.mean() > 0 else "down")
    else:
        cam = "handheld / subject motion"
    if shake > 0.8:
        cam += " + shake"
    return {
        "camera": cam,
        "zoom_rate": round(zr, 3),
        "shake": round(shake, 2),
        "motion": round(float(mag.mean()), 2),
    }


def _look(seg):
    s = np.stack(seg[:: max(1, len(seg) // 6)]).astype(np.float32)
    lab = cv2.cvtColor(s.reshape(-1, s.shape[2], 3).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(
        np.float32
    )
    L = lab[..., 0] / 2.55
    A = lab[..., 1] - 128
    B = lab[..., 2] - 128
    hsv = cv2.cvtColor(s.reshape(-1, s.shape[2], 3).astype(np.uint8), cv2.COLOR_BGR2HSV)
    return {
        "brightness": round(float(L.mean()), 1),
        "contrast": round(float(L.std()), 1),
        "saturation": round(float(hsv[..., 1].mean()) / 2.55, 1),
        "warmth": round(float(B.mean() + A.mean() * 0.3), 1),
        "tint": round(float(A.mean()), 1),
    }


def _grade(F):
    """Global grade estimate: levels, curve, split toning, palette."""
    s = np.stack(F[:: max(1, len(F) // 40)])
    px = s.reshape(-1, 3).astype(np.float32)
    lab = (
        cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB)
        .reshape(-1, 3)
        .astype(np.float32)
    )
    L = lab[:, 0] / 2.55
    lo, mid, hi = np.percentile(L, [2, 50, 98])
    shadows = lab[np.percentile(L, 20) >= L]
    highs = lab[np.percentile(L, 80) <= L]

    def tone(x):
        if len(x) == 0:
            return {"a": 0.0, "b": 0.0, "strength": 0.0, "hue": "neutral"}
        a, b = float(x[:, 1].mean() - 128), float(x[:, 2].mean() - 128)
        hue = (np.degrees(np.arctan2(b, a)) + 360) % 360
        names = [
            (30, "red/magenta"),
            (75, "orange"),
            (110, "yellow"),
            (170, "green"),
            (230, "teal/cyan"),
            (300, "blue"),
            (360, "purple"),
        ]
        return {
            "a": round(a, 1),
            "b": round(b, 1),
            "strength": round(float(np.hypot(a, b)), 1),
            "hue": next((n for lim, n in names if hue <= lim), "red/magenta")
            if np.hypot(a, b) > 1.5
            else "neutral",
        }

    hsv = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lit = hsv[hsv[:, 2] > 40]
    hsv = lit if len(lit) > 100 else hsv
    from sklearn.cluster import KMeans

    sub = px[np.random.default_rng(0).choice(len(px), min(len(px), 20000), replace=False)]
    km = KMeans(6, n_init=3, random_state=0).fit(sub)
    counts = np.bincount(km.labels_, minlength=6)
    pal = [
        (
            "#{:02x}{:02x}{:02x}".format(*tuple(int(c) for c in km.cluster_centers_[i][::-1])),
            round(float(counts[i] / counts.sum()), 3),
        )
        for i in np.argsort(-counts)
    ]
    st = tone(shadows)
    ht = tone(highs)
    look = []
    if hi - lo < 70:
        look.append("flat / low-contrast (log-ish or faded)")
    elif hi - lo > 90:
        look.append("punchy contrast")
    if lo > 8:
        look.append("lifted blacks (matte)")
    if hsv[:, 1].mean() / 2.55 < 22:
        look.append("desaturated")
    elif hsv[:, 1].mean() / 2.55 > 45:
        look.append("saturated / vivid")
    if st["strength"] > 3 and ht["strength"] > 3 and st["hue"] != ht["hue"]:
        look.append(f"split-toned: {st['hue']} shadows / {ht['hue']} highlights")
    if mid < 35:
        look.append("dark / low-key")
    elif mid > 65:
        look.append("bright / high-key")
    return {
        "black_point": round(float(lo), 1),
        "midtone": round(float(mid), 1),
        "white_point": round(float(hi), 1),
        "saturation": round(float(hsv[:, 1].mean()) / 2.55, 1),
        "shadows_tint": st,
        "highlights_tint": ht,
        "palette": pal,
        "look": look or ["neutral / natural"],
    }


def _pace_curve(shots, dur, step=5.0):
    out = []
    t = 0.0
    while t < dur:
        n = sum(1 for s in shots if t <= s["start"] < t + step)
        out.append({"t": round(t, 1), "cuts": n})
        t += step
    return out


def _keyframes(F, ts, shots, k=12):
    import base64

    idx = [int(round((s["start"] + s["dur"] / 2) * (len(F) / max(ts[-1], 1e-6)))) for s in shots]
    idx = [min(max(i, 0), len(F) - 1) for i in idx][:: max(1, len(idx) // k)][:k]
    out = []
    for i in idx:
        ok, b = cv2.imencode(".jpg", F[i], [cv2.IMWRITE_JPEG_QUALITY, 70])
        out.append(
            {
                "t": round(ts[i], 2),
                "jpg": "data:image/jpeg;base64," + base64.b64encode(b.tobytes()).decode(),
            }
        )
    return out
