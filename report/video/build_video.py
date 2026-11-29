"""Build the narrated walkthrough video.

    .venv/bin/python report/video/build_video.py                # audio (cached) + cards + video + srt
    .venv/bin/python report/video/build_video.py --tts-only     # only synthesise missing clips
    .venv/bin/python report/video/build_video.py --assemble-only

Inputs
  report/video/narration.md              one section per segment, the spoken text
  report/video/build/slides/slide_*.png  the deck, rendered from the .pptx (GUI export did not work)
  report/video/build/clips/dash_*.webm   dashboard scenes recorded by capture_dashboard.py

Outputs (all under report/video/build/)
  tts/<hash>.wav + .json                 one cached Gemini TTS clip per segment (text hash key)
  cards/*.png                            the "how to run" terminal card and the closing card
  seg/*.mp4                              per-segment video, 1920x1080, 30 fps
  Agentic_Swing_Trade_Walkthrough.mp4    H.264 + AAC, faststart
  walkthrough.srt                        subtitles from the narration with the real timings

Every TTS call is priced at $0.50 per 1M text tokens and $10 per 1M audio tokens from usage_metadata and
recorded with LLM(cfg).record_external("tts", cost). A clip whose text is unchanged is reused for free.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "report" / "video"
BUILD = VIDEO / "build"
TTS_DIR = BUILD / "tts"
SEG_DIR = BUILD / "seg"
CARD_DIR = BUILD / "cards"
SLIDES = BUILD / "slides"
CLIPS = BUILD / "clips"
NARRATION = VIDEO / "narration.md"
FINAL = BUILD / "Agentic_Swing_Trade_Walkthrough.mp4"
SRT = BUILD / "walkthrough.srt"
DESKTOP = Path("/Users/rudy/Desktop/capstone_submission/Agentic_Swing_Trade_Walkthrough.mp4")

FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"
CALIBRI_B = "/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/Calibrib.ttf"
CALIBRI = "/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/Calibri.ttf"
GEORGIA = "/System/Library/Fonts/Supplemental/Georgia.ttf"
MENLO = "/System/Library/Fonts/Menlo.ttc"

NAVY = (31, 58, 95)
INK = (26, 26, 26)
GREY = (90, 107, 128)
LIGHT = (238, 241, 245)
WHITE = (255, 255, 255)

W, H = 1920, 1080
FPS = 30
CROSS = 0.4
LEAD, TAIL = 0.35, 0.35

VOICE = "Charon"
TTS_MODEL = "gemini-2.5-flash-tts"
TTS_FALLBACK = "gemini-3.8-flash-tts"
STYLE = "Read in a calm, clear, professional presentation tone:"
PRICE_IN, PRICE_OUT = 0.50, 10.0          # USD per 1M text tokens / 1M audio tokens

# id -> (visual, caption). visual "slide:N" is a rendered slide, "clip:name" a dashboard recording,
# "card:name" one of the cards drawn below.
SEGMENTS = [
    ("S1", "slide:01", None),
    ("S2", "slide:03", None),
    ("S3", "slide:04", None),
    ("S4", "slide:05", None),
    ("S5", "slide:06", None),
    ("S6", "slide:07", None),
    ("S7", "slide:08", None),
    ("D1", "clip:dash_a_overview", "Overview \u2014 agents_test"),
    ("D2", "clip:dash_b_plans", "Trade plans \u2014 BHARTIARTL 29 Oct 2025"),
    ("D3", "clip:dash_c_trace", "Agent trace \u2014 BHARTIARTL 29 Oct 2025"),
    ("D4", "clip:dash_d_timeline", "Event timeline \u2014 BHARTIARTL Sep\u2013Nov 2025"),
    ("D5", "clip:dash_e_eval", "Calibration and ablation"),
    ("D6", "clip:dash_f_status", "Data status"),
    ("R1", "slide:11", None),
    ("R2", "slide:12", None),
    ("R3", "slide:13", None),
    ("R4", "slide:14", None),
    ("H1", "card:howto", None),
    ("C1", "slide:16", None),
    ("C2", "card:closing", None),
]

# where in each dashboard recording the interesting part starts (seconds from the clip's own start)
CLIP_START = {"dash_a_overview": 2.0, "dash_b_plans": 12.0, "dash_c_trace": 22.0,
              "dash_d_timeline": 20.0, "dash_e_eval": 4.0, "dash_f_status": 4.0}


# ---------------------------------------------------------------- helpers
def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if proc.returncode:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-25:])
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd[:6])} ...\n{tail}")
    return proc


def duration(path: Path) -> float:
    out = run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
               "-of", "csv=p=0", str(path)]).stdout.strip()
    return float(out)


def parse_narration() -> list[dict]:
    text = NARRATION.read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.MULTILINE)[1:]
    out = []
    for part in parts:
        head, body = part.split("\n", 1)
        sid, _, title = head.partition("\u2014")
        spoken = " ".join(line.strip() for line in body.strip().splitlines() if line.strip())
        out.append({"id": sid.strip(), "title": title.strip() or sid.strip(), "text": spoken})
    known = [s[0] for s in SEGMENTS]
    got = [s["id"] for s in out]
    assert got == known, f"narration sections {got} do not match segments {known}"
    return out


# ---------------------------------------------------------------- text to speech
def _wav_from_pcm(pcm: bytes, rate: int = 24000) -> bytes:
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _mime_rate(mime: str) -> int:
    m = re.search(r"rate=(\d+)", mime or "")
    return int(m.group(1)) if m else 24000


def synth(text: str, out: Path) -> dict:
    """One clip per segment, cached by hash(text, model). Returns the meta (cost included)."""
    from google.genai import types

    from src.config import Config
    from src.llm.client import LLM

    cfg = Config.load()
    llm = LLM(cfg)
    key = hashlib.sha256((TTS_MODEL + "\n" + VOICE + "\n" + text).encode()).hexdigest()[:20]
    wav_path = TTS_DIR / f"{key}.wav"
    meta_path = TTS_DIR / f"{key}.json"
    if wav_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        shutil.copyfile(wav_path, out)
        meta["cached"] = True
        return meta

    if llm.usage()["spent_inr"] > 1000:
        raise SystemExit("LLM spend is already past Rs 1,000; refusing to make more TTS calls")

    conf = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE))))
    last = None
    for model, is_fallback in ((TTS_MODEL, False), (TTS_FALLBACK, True)):
        for attempt in range(2):
            try:
                r = llm.client.models.generate_content(model=model, contents=STYLE + "\n" + text,
                                                       config=conf)
                part = r.candidates[0].content.parts[0]
                blob = part.inline_data.data
                mime = getattr(part.inline_data, "mime_type", "") or ""
                if mime.startswith("audio/wav") or blob[:4] == b"RIFF":
                    data = blob
                else:
                    data = _wav_from_pcm(blob, _mime_rate(mime))
                u = getattr(r, "usage_metadata", None)
                in_tok = int(getattr(u, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(u, "candidates_token_count", 0) or 0)
                cost = (in_tok * PRICE_IN + out_tok * PRICE_OUT) / 1e6
                llm.record_external("tts", cost, model=model)
                wav_path.write_bytes(data)
                meta = {"model": model, "fallback": is_fallback, "in_tok": in_tok, "out_tok": out_tok,
                        "cost_usd": round(cost, 6), "cached": False, "chars": len(text)}
                meta_path.write_text(json.dumps(meta, indent=1))
                shutil.copyfile(wav_path, out)
                return meta
            except Exception as exc:  # noqa: BLE001  retry once per model, then fall back
                last = exc
                print(f"    {model} attempt {attempt + 1} failed: {exc}")
    raise SystemExit(f"TTS failed for {out.name}: {last}")


def make_audio(narration: list[dict]) -> dict[str, dict]:
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    spent = 0.0
    for seg in narration:
        out = BUILD / f"audio_{seg['id']}.wav"
        m = synth(seg["text"], out)
        meta[seg["id"]] = {**m, "path": str(out), "seconds": duration(out)}
        if not m.get("cached"):
            spent += m["cost_usd"]
        cost = "" if m.get("cached") else "  ${:.4f}".format(m["cost_usd"])
        print(f"  {seg['id']}: {meta[seg['id']]['seconds']:5.1f}s  {m['model']}"
              f"{' (cached)' if m.get('cached') else cost}")
    (BUILD / "audio_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"  new TTS spend this run: ${spent:.4f} (Rs {spent * 88:.2f})")
    return meta


# ---------------------------------------------------------------- cards
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def card_howto() -> Path:
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    d.text((96, 110), "HOW TO RUN", font=_font(CALIBRI_B, 24), fill=GREY)
    d.text((96, 152), "Six commands from the README", font=_font(GEORGIA, 64), fill=NAVY)
    d.rectangle([96, 250, 300, 256], fill=NAVY)
    box = [96, 320, W - 96, 860]
    d.rectangle(box, fill=(24, 30, 40))
    d.rectangle([box[0], box[1], box[0] + 48, box[3]], fill=(31, 42, 56))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([box[0] + 14, box[1] + 20 + i * 26, box[0] + 26, box[1] + 32 + i * 26], fill=c)
    commands = [
        "python -m src.ingest views",
        "python -m src.models prepare",
        "python -m src.models train --model all",
        "python -m src.run range --window test --run-id agents_test",
        "python -m src.run backtest --run-id agents_test",
        "streamlit run src/dashboard/app.py",
    ]
    mono = _font(MENLO, 30)
    y = box[1] + 40
    for cmd in commands:
        d.text((box[0] + 76, y), "$", font=mono, fill=(122, 200, 140))
        d.text((box[0] + 106, y), cmd, font=mono, fill=(226, 232, 240))
        y += 74
    d.text((96, 900), "Each step reads what the one before it wrote; cached runs replay at no cost.",
           font=_font(CALIBRI, 30), fill=INK)
    d.text((96, H - 70), "Agentic Swing-Trade Intelligence  \u00b7  Capstone Project, Group 5",
           font=_font(CALIBRI, 22), fill=GREY)
    path = CARD_DIR / "howto.png"
    img.save(path)
    return path


def card_closing() -> Path:
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    d.text((120, 300), "Thank you", font=_font(GEORGIA, 110), fill=NAVY)
    d.rectangle([124, 470, 420, 477], fill=NAVY)
    d.text((120, 520), "Code, data and every evaluation table:", font=_font(CALIBRI, 34), fill=INK)
    d.text((120, 572), "github.com/RudreshNarwal/agentic-swing-trade-nse",
           font=_font(MENLO, 34), fill=NAVY)
    names = "Jithu Tagore  \u00b7  Rudresh Narwal  \u00b7  Sruthi Narayanan  \u00b7  Mridul Shan  \u00b7  " \
            "Reventh Noel  \u00b7  Guru Raghavendran"
    d.text((120, 700), names, font=_font(CALIBRI, 30), fill=INK)
    d.text((120, 760), "Capstone Project, Group 5  \u00b7  30 November 2026", font=_font(CALIBRI, 26),
           fill=GREY)
    path = CARD_DIR / "closing.png"
    img.save(path)
    return path


# ---------------------------------------------------------------- segment video
def still_segment(image: Path, secs: float, out: Path) -> None:
    frames = max(2, int(round(secs * FPS)))
    zoom = f"min(1+0.02*on/{frames},1.02)"
    vf = (f"scale=2400:-2,fps={FPS},"
          f"zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS},"
          "format=yuv420p")
    run([FFMPEG, "-y", "-v", "error", "-loop", "1", "-i", str(image), "-t", f"{secs:.3f}",
         "-vf", vf, "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
         "-an", str(out)])


def caption_png(text: str) -> Path:
    """Lower-third strip: navy box with the segment title, drawn once per dashboard scene."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    box = [64, 930, W - 64, 1018]
    d.rounded_rectangle(box, radius=8, fill=(31, 58, 95, 230))
    d.text((96, 956), text, font=_font(CALIBRI_B, 36), fill=(255, 255, 255, 255))
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower())[:40].strip("_")
    path = CARD_DIR / f"cap_{slug}.png"
    img.save(path)
    return path


def clip_segment(name: str, secs: float, out: Path, caption: str | None) -> None:
    src = CLIPS / f"{name}.webm"
    total = duration(src)
    start = min(CLIP_START.get(name, 0.0), max(0.0, total - 2.0))
    available = max(1.0, total - start)
    slow = min(max(secs / available, 1.0), 1.35) if secs > available else 1.0
    filters = []
    if slow > 1.001:
        filters.append(f"setpts=(PTS-STARTPTS)*{slow:.4f}")
    filters += [f"fps={FPS}", f"scale={W}:{H}:force_original_aspect_ratio=decrease",
                "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=white", "format=yuv420p"]
    cmd = [FFMPEG, "-y", "-v", "error", "-stream_loop", "-1", "-ss", f"{start:.2f}", "-i", str(src)]
    if caption:
        cap = caption_png(caption)
        cmd += ["-loop", "1", "-i", str(cap)]
        graph = ",".join(filters) + "[bg];[bg][1:v]overlay=0:0:" \
                f"enable='between(t,0.7,{secs - 0.7:.2f})'[v]"
        cmd += ["-t", f"{secs:.3f}", "-filter_complex", graph, "-map", "[v]"]
    else:
        cmd += ["-t", f"{secs:.3f}", "-vf", ",".join(filters)]
    cmd += ["-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-an", str(out)]
    run(cmd)


# ---------------------------------------------------------------- assembly
def build_srt(narration: list[dict], meta: dict, starts: list[float]) -> None:
    def ts(t: float) -> str:
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    lines, n = [], 1
    for seg, start in zip(narration, starts):
        words = seg["text"].split()
        chunks, cur = [], []
        for word in words:
            cur.append(word)
            if len(cur) >= 11 and word.endswith((".", ",", ";", ":")) or len(cur) >= 16:
                chunks.append(" ".join(cur))
                cur = []
        if cur:
            chunks.append(" ".join(cur))
        d = meta[seg["id"]].get("speech", meta[seg["id"]]["seconds"])
        chars = sum(len(c) for c in chunks) or 1
        t = start
        for c in chunks:
            span = d * len(c) / chars
            lines.append(f"{n}\n{ts(t)} --> {ts(t + span)}\n{c}\n")
            n += 1
            t += span
    SRT.write_text("\n".join(lines), encoding="utf-8")


TRIM_AF = ("silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB,"
           "silenceremove=stop_periods=-1:stop_duration=0.45:stop_silence=0.30:stop_threshold=-40dB,"
           "areverse,silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB,areverse")


# shortest acceptable on-screen time per segment: slides 20 s, dashboard scenes 25 s
MIN_SECONDS = {sid: (25.0 if sid.startswith("D") else 20.0) for sid, _, _ in SEGMENTS}
MIN_SECONDS["C2"] = 10.0


def prepare_audio(narration: list[dict], meta: dict, target: float = 455.0) -> float:
    """Trim edge silence and long pauses, then pick one tempo so the whole talk lands near `target` seconds."""
    total = 0.0
    for seg in narration:
        src = Path(meta[seg["id"]]["path"])
        out = BUILD / f"audio_trim_{seg['id']}.wav"
        run([FFMPEG, "-y", "-v", "error", "-i", str(src), "-af", TRIM_AF, "-ac", "1",
             "-ar", "24000", str(out)])
        meta[seg["id"]]["trimmed"] = str(out)
        meta[seg["id"]]["trim_seconds"] = duration(out)
        total += meta[seg["id"]]["trim_seconds"]
    factor = min(max(total / target, 1.0), 1.25)
    for seg in narration:
        speech = meta[seg["id"]]["trim_seconds"] / factor
        meta[seg["id"]]["speech"] = speech
        meta[seg["id"]]["seconds"] = max(speech, MIN_SECONDS.get(seg["id"], 0.0))
    print(f"  trimmed speech {total:.1f}s -> tempo {factor:.3f} -> {total / factor:.1f}s")
    return factor


def assemble(narration: list[dict], meta: dict, tempo: float = 1.0) -> float:
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    howto, closing = card_howto(), card_closing()

    videos, durs = [], []
    for (sid, visual, caption), seg in zip(SEGMENTS, narration):
        d = meta[sid]["seconds"]
        secs = d + LEAD + TAIL
        out = SEG_DIR / f"{sid}.mp4"
        kind, _, name = visual.partition(":")
        if kind == "slide":
            still_segment(SLIDES / f"slide_{name}.png", secs, out)
        elif kind == "card":
            still_segment(howto if name == "howto" else closing, secs, out)
        else:
            clip_segment(name, secs, out, caption)
        videos.append(out)
        durs.append(secs)
        print(f"  {sid}: {secs:5.2f}s  {visual}")

    # xfade offsets and audio start times
    offsets, starts = [], []
    t = 0.0
    for i, v in enumerate(durs):
        starts.append(t + LEAD)
        if i < len(durs) - 1:
            offsets.append(t + v - CROSS)
        t += v - CROSS
    total = t

    parts = []
    last = "[0:v]"
    for i in range(1, len(videos)):
        parts.append(f"{last}[{i}:v]xfade=transition=fade:duration={CROSS}:offset={offsets[i - 1]:.3f}[v{i}]")
        last = f"[v{i}]"
    n = len(videos)
    for i, seg in enumerate(narration):
        delay = int(round(starts[i] * 1000))
        tempo_f = f"atempo={tempo:.4f}," if tempo > 1.0001 else ""
        parts.append(f"[{n + i}:a]{tempo_f}aresample=48000,adelay={delay}:all=1[a{i}]")
    mix_in = "".join(f"[a{i}]" for i in range(n))
    parts.append(f"{mix_in}amix=inputs={n}:normalize=0:dropout_transition=0,volume=0.85,"
                 f"alimiter=limit=0.95,apad=whole_dur={total:.3f}[aout]")
    script = BUILD / "filter.txt"
    script.write_text(";\n".join(parts))

    cmd = [FFMPEG, "-y", "-v", "error"]
    for v in videos:
        cmd += ["-i", str(v)]
    for seg in narration:
        cmd += ["-i", meta[seg["id"]].get("trimmed", meta[seg["id"]]["path"])]
    cmd += ["-filter_complex", script.read_text(), "-map", last, "-map", "[aout]",
            "-t", f"{total:.3f}", "-r", str(FPS), "-c:v", "libx264", "-preset", "medium",
            "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
            "-movflags", "+faststart", str(FINAL)]
    print("  encoding final ...")
    run(cmd)
    build_srt(narration, meta, starts)
    DESKTOP.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FINAL, DESKTOP)
    return total


def main() -> int:
    args = sys.argv[1:]
    BUILD.mkdir(parents=True, exist_ok=True)
    narration = parse_narration()
    meta_path = BUILD / "audio_meta.json"
    if "--tts-only" in args or not meta_path.exists():
        print("TTS:")
        meta = make_audio(narration)
    else:
        meta = json.loads(meta_path.read_text())
    if "--tts-only" in args:
        return 0
    if "--assemble-only" not in args and any(seg["id"] not in meta for seg in narration):
        meta = make_audio(narration)
    tempo = prepare_audio(narration, meta)
    total_audio = sum(meta[s["id"]]["seconds"] for s in narration)
    print(f"audio total {total_audio:.1f}s ({total_audio / 60:.2f} min)")
    print("segments:")
    total = assemble(narration, meta, tempo)
    print(f"video {total:.1f}s ({total / 60:.2f} min) -> {FINAL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
