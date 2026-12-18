"""Launch Splicegraph on the loopback interface only (http://127.0.0.1:8096)."""

import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
from vdna import analyze, moments, remake  # noqa: E402

DATA = ROOT / "data"
UP = DATA / "uploads"
EXP = DATA / "exports"
STY = ROOT / "presets"
for d in (UP, EXP, STY):
    d.mkdir(parents=True, exist_ok=True)
MAX_MB = int(os.environ.get("VDNA_MAX_MB", "2000"))
JOBS = {}

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.mount("/static", StaticFiles(directory="static"))


@app.middleware("http")
async def local(request: Request, call_next):
    h = request.headers
    if h.get("sec-fetch-site") in {"cross-site", "same-site"} or (
        "origin" in h and h["origin"] != "http://" + h["host"]
    ):
        return PlainTextResponse("Only same-origin requests are accepted.", 403)
    r = await call_next(request)
    r.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; media-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'"
    )
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["Referrer-Policy"] = "no-referrer"
    return r


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "style"


def job(kind, fn):
    jid = secrets.token_urlsafe(8)
    JOBS[jid] = {"kind": kind, "state": "running", "log": [], "started": time.time()}

    def log(m):
        JOBS[jid]["log"].append(m)

    def go():
        try:
            JOBS[jid]["result"] = fn(log)
            JOBS[jid]["state"] = "done"
        except Exception as e:  # surface the reason in the UI
            JOBS[jid]["state"] = "error"
            JOBS[jid]["error"] = str(e)[:400]

    threading.Thread(target=go, daemon=True).start()
    return jid


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "pages" / "index.html").read_text()


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    ext = Path(file.filename or "v.mp4").suffix.lower()
    if ext not in {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}:
        raise HTTPException(400, "Use an MP4, MOV, WEBM, MKV or AVI file.")
    vid = secrets.token_urlsafe(8)
    dst = UP / f"{vid}{ext}"
    n = 0
    with open(dst, "wb") as f:
        while chunk := await file.read(1 << 20):
            n += len(chunk)
            if n > MAX_MB << 20:
                f.close()
                dst.unlink()
                raise HTTPException(413, f"File is larger than {MAX_MB} MB.")
            f.write(chunk)
    return {"id": vid, "name": file.filename, "path": dst.name}


class AnalyzeIn(BaseModel):
    id: str
    ocr: bool = True
    speech: bool = True
    model: str = "small"


def _video(vid):
    m = list(UP.glob(f"{re.sub(r'[^A-Za-z0-9_-]', '', vid)}.*"))
    if not m:
        raise HTTPException(404, "Upload not found.")
    return m[0]


@app.post("/api/analyze")
def api_analyze(b: AnalyzeIn):
    p = _video(b.id)

    def fn(log):
        r = analyze.run(str(p), ocr=b.ocr, transcript=b.speech, model=b.model, log=log)
        (DATA / f"{b.id}.json").write_text(json.dumps(r, default=float))
        return r

    return {"job": job("analyze", fn)}


@app.get("/api/job/{jid}")
def api_job(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "Unknown job.")
    return j


class StyleIn(BaseModel):
    id: str
    name: str


@app.post("/api/style")
def save_style(b: StyleIn):
    f = DATA / f"{re.sub(r'[^A-Za-z0-9_-]', '', b.id)}.json"
    if not f.exists():
        raise HTTPException(404, "Analyse the video first.")
    pre = json.loads(f.read_text())["preset"]
    pre["name"] = b.name
    (STY / f"{slug(b.name)}.json").write_text(json.dumps(pre, indent=2))
    return {"saved": slug(b.name)}


@app.get("/api/styles")
def styles():
    out = []
    for f in sorted(STY.glob("*.json")):
        p = json.loads(f.read_text())
        out.append(
            {
                "id": f.stem,
                "name": p.get("name", f.stem),
                "kind": p.get("kind", []),
                "format": p.get("format", {}),
                "pacing": p.get("pacing", {}),
                "captions": p.get("captions", {}),
            }
        )
    return out


class MakeIn(BaseModel):
    id: str
    style: str
    start: float = 0
    end: float | None = None
    captions: bool = True
    best: int = 0
    model: str = "small"


@app.post("/api/make")
def make(b: MakeIn):
    p = _video(b.id)
    sp = STY / f"{slug(b.style)}.json"
    if not sp.exists():
        raise HTTPException(404, "Style not found.")
    pre = json.loads(sp.read_text())

    def fn(log):
        outs = []
        if b.best:
            cached = DATA / f"{b.id}.json"
            res = (
                json.loads(cached.read_text())
                if cached.exists()
                else analyze.run(str(p), ocr=False, model=b.model, log=log)
            )
            ranges = [(m["start"], m["end"]) for m in moments.find(res, b.best)]
        else:
            ranges = [(b.start, b.end)]
        for i, (a, e) in enumerate(ranges, 1):
            name = f"{b.id}-{slug(b.style)}-{i}-{secrets.token_hex(2)}.mp4"
            log(f"making clip {i} of {len(ranges)}")
            remake.remake(
                str(p), pre, str(EXP / name), a, e, captions=b.captions, model=b.model, log=log
            )
            outs.append({"file": name, "start": a, "end": e})
        return {"clips": outs}

    return {"job": job("make", fn)}


@app.get("/files/{name}")
def files(name: str):
    f = EXP / Path(name).name
    if not f.exists():
        raise HTTPException(404, "Not found.")
    return FileResponse(f, media_type="video/mp4", filename=f.name)


@app.get("/media/{vid}")
def media(vid: str):
    return FileResponse(_video(vid))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8096")))
