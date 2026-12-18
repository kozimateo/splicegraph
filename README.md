# Splicegraph

Reverse-engineer any edit. Drop in a short clip or a full video and Splicegraph measures how it was made, explains it in plain language, and saves it as a reusable **style**. Apply that style to your own footage, or let it find the best moments of a long video and cut them as ready-to-post clips in the same style.

![Splicegraph cover](docs/cover.jpg)

![Running Splicegraph interface](docs/interface.webp)

## What it reads

| Area | What you get |
|---|---|
| File | container, codec, profile, resolution, aspect, fps, bitrate, bits per pixel, colour space / HDR, size, duration |
| Export | which app or device most likely exported it (CapCut, Premiere, Resolve, Final Cut, InShot, iPhone, Android, FFmpeg-based web exporters) from metadata fingerprints |
| Platform fit | 0-100 fit for TikTok, Reels, Shorts, YouTube and X with the reasons (aspect, length, resolution) |
| Pacing | every cut, shot lengths, cuts per minute, cuts in the first 3 seconds (the hook), punch-in zooms, flash cuts, a pacing curve |
| Camera | per shot: static, pan, tilt, zoom in/out, handheld, shake |
| Colour | black and white points, midtones, saturation, split toning (shadow/highlight tint), dominant palette, look labels (matte, low-key, vivid, teal-orange…) |
| On-screen text | OCR of captions and titles, word-by-word vs subtitle style, position, size, colour, outline, boxed captions, uppercase, closest installed font and weight |
| Sound | loudness (LUFS, true peak), transcript with word timings, words per minute, hook line, music tempo (BPM) and beat grid, hard hits / SFX, silence |
| Type | talking-head, TikTok caption edit, beat edit, documentary pacing, montage… and how many cuts land on the beat |
| Best moments | ranked 15-45 s windows that start with a hook and end on a complete thought, with the reasons |

## Make with a style

A style is a small JSON file in `presets/`. **Remake** applies it to any range of any video:

- reframes to the style's aspect (9:16, 1:1, 16:9…), following faces or the moving subject
- re-cuts at the style's shot length, snapped to word starts or to the beat when the original cuts on the beat
- adds punch-in zooms at the style's rate
- matches the colour grade relative to your footage (contrast, saturation, black lift, split toning)
- burns captions with the style's words per line, size, position, colour, outline, case and font
- normalises loudness to the style's LUFS and exports H.264 at the style's frame rate

**Cut best moments** runs the moment finder and makes three clips in the chosen style.

## Run locally

Python 3.12, [FFmpeg](https://ffmpeg.org/) and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) on your PATH.

```sh
python -m pip install -r requirements.txt
python run.py
```

Open [127.0.0.1:8096](http://127.0.0.1:8096/). The server only listens on loopback; uploads and exports stay in `data/`.

### Command line

```sh
python cli.py analyze clip.mp4 --save-style "my reels style" --json clip.json
python cli.py styles
python cli.py remake raw.mp4 --style "my reels style" --start 12 --end 40
python cli.py clips podcast.mp4 --style "my reels style" --n 3
```

The first transcription downloads a Whisper model (`--model base` is faster, `small` is more accurate). No API keys and no cloud services are used.

## Limits

- Font matching compares against fonts installed on your computer, so install the likely candidates first.
- Effects that leave no measurable trace (some LUT plugins, motion-tracked text) are described by their result, not by name.
- Music identification is not included; the tool measures tempo and beats only.

Analyse and remake only videos you own or have permission to use. A style copies an editing approach, never someone else's footage, voice or music.

[AGPL-3.0](LICENSE)
