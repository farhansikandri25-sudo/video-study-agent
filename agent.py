#!/usr/bin/env python3
"""
Video Study Agent — paste a video link, get structured study notes,
slides and a quiz. Built for Farhan Sikandri, following CS329Z
"Engineering AI Agents" principles:

  * TOOL USE    — yt-dlp (metadata/captions), faster-whisper (speech
                  to text when a video has no captions), ffmpeg
                  (key frames), Gemini (synthesis).
  * MEMORY      — every study is saved under studies/<slug>/ and
                  indexed in index.json (`agent.py list`).
  * EVALUATION  — after synthesis, every quote and timestamp is
                  checked against the real transcript. Ungrounded
                  items are flagged in the notes, never hidden.

Usage:
  python3 agent.py <video-url>     study one video
  python3 agent.py list            list past studies (memory)
  python3 agent.py serve [port]    web UI (default: $PORT or 8765)

Environment (used by the Hugging Face Spaces deployment in
deploy/huggingface/; all optional locally):
  GEMINI_API_KEY   plain Gemini API key. If unset, the Muse
                   Google-Gemini connector is tried; if neither is
                   available, notes fall back to an extractive
                   summary (labelled as such) and style/prompt
                   modes are skipped.
  GEMINI_MODEL     override the Gemini model name.
  APP_PASSWORD     if set, the API requires this password
                   (X-App-Password header or ?pw= query).
                   This is the OWNER (teacher) password: full
                   access to all modes.
  STUDENT_PASSWORD optional second password for students:
                   student mode + follow-up questions only;
                   creator-style and AI-prompt modes are
                   rejected server-side for this role.
  VSA_DATA_DIR     where studies/ + index.json live (memory).
                   On Hugging Face (SPACE_ID set) /data is used
                   when writable; otherwise next to this file.
  PORT             port for `serve` when no argument is given.
"""
import hmac
import html
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent


def _data_dir():
    """Memory location: explicit env, else HF persistent /data, else local."""
    env = os.environ.get("VSA_DATA_DIR")
    if env:
        return Path(env)
    if os.environ.get("SPACE_ID") and os.access("/data", os.W_OK):
        return Path("/data")
    return BASE


DATA = _data_dir()
STUDIES = DATA / "studies"
INDEX = DATA / "index.json"
# vendored yt-dlp + user site-packages (faster-whisper, pymupdf);
# both absent in the Docker deployment, where pip provides them.
for p in (BASE / "vendor", Path.home() / ".local/lib/python3.12/site-packages"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_KEY = (os.environ.get("GEMINI_API_KEY")
                  or os.environ.get("GOOGLE_API_KEY") or "")
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
STUDENT_PASSWORD = os.environ.get("STUDENT_PASSWORD", "")
WHISPER_MODEL = os.environ.get("VSA_WHISPER_MODEL", "base")


def gemini_available():
    """True if synthesis can run: API key, or the Muse connector."""
    if GEMINI_API_KEY:
        return True
    return Path("/opt/muse/skills/custom-connector-setup/bin"
                "/dynamic_credentials.py").exists()


# ---------------------------------------------------------------- tools
def run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def ytdlp(*args, timeout=600):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(BASE / "vendor"), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    return subprocess.run(
        [sys.executable, "-m", "yt_dlp", "--no-warnings", *args],
        capture_output=True, text=True, timeout=timeout, env=env)


def slugify(text, fallback="video"):
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60].strip("-")
    return s or fallback


def fmt_ts(sec):
    sec = max(0, int(sec or 0))
    h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fetch_metadata(url):
    r = ytdlp("-J", "--no-playlist", url, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"yt-dlp could not read this link:\n{r.stderr.strip()[-800:]}")
    d = json.loads(r.stdout)
    return {
        "url": url,
        "id": d.get("id", ""),
        "title": d.get("title") or "Untitled video",
        "uploader": d.get("uploader") or d.get("channel") or "",
        "duration": d.get("duration") or 0,
        "description": (d.get("description") or "")[:2000],
        "thumbnail": d.get("thumbnail") or "",
        "extractor": d.get("extractor_key") or d.get("extractor") or "",
        "upload_date": d.get("upload_date") or "",
    }


def parse_vtt(path):
    """VTT -> [(start_sec, text)] with rolling-caption duplicates removed."""
    segs, cur_start, buf = [], None, []
    ts_re = re.compile(r"(\d+):(\d+):(\d+)[.,](\d+)\s*-->")

    def flush():
        if cur_start is not None and buf:
            text = re.sub(r"<[^>]+>", "", " ".join(buf))
            text = html.unescape(re.sub(r"\s+", " ", text)).strip()
            if text:
                segs.append((cur_start, text))

    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = ts_re.match(line.strip())
        if m:
            flush()
            cur_start = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
            buf = []
        elif line.strip() and not line.startswith(("WEBVTT", "Kind:", "Language:")):
            buf.append(line.strip())
    flush()
    # auto-captions repeat lines as they roll; keep only growing text
    out = []
    for start, text in segs:
        if out and (text in out[-1][1] or out[-1][1] in text):
            if len(text) > len(out[-1][1]):
                out[-1] = (out[-1][0], text)
            continue
        out.append((start, text))
    return out


def fetch_captions(url, workdir):
    """Try manual then auto captions (English first, then any)."""
    for langs in ("en.*,en", ".*"):
        r = ytdlp("--skip-download", "--no-playlist",
                  "--write-subs", "--write-auto-subs",
                  "--sub-langs", langs, "--sub-format", "vtt",
                  "-o", str(workdir / "cap.%(ext)s"), url, timeout=300)
        vtts = sorted(workdir.glob("cap*.vtt"))
        if vtts:
            # prefer the largest file (usually the fullest track)
            best = max(vtts, key=lambda p: p.stat().st_size)
            segs = parse_vtt(best)
            if len(segs) >= 3:
                return segs, f"captions ({best.name})"
    return None, None


def transcribe_audio(url, workdir):
    """Fallback: download audio, transcribe locally with faster-whisper."""
    r = ytdlp("-f", "bestaudio/best", "--no-playlist",
              "-x", "--audio-format", "mp3",
              "-o", str(workdir / "audio.%(ext)s"), url, timeout=900)
    audio = next(iter(sorted(workdir.glob("audio.*"))), None)
    if r.returncode != 0 or audio is None:
        raise RuntimeError(f"Audio download failed:\n{r.stderr.strip()[-800:]}")
    # decode to 16kHz mono WAV with ffmpeg and feed whisper a numpy
    # array directly (avoids PyAV version clashes in its own decoder)
    wav = workdir / "audio16k.wav"
    rr = run(["ffmpeg", "-y", "-i", str(audio), "-ar", "16000", "-ac", "1",
              str(wav)], timeout=300)
    if rr.returncode != 0:
        raise RuntimeError(f"ffmpeg audio decode failed:\n{rr.stderr[-500:]}")
    import wave as wave_mod
    import numpy as np
    with wave_mod.open(str(wav)) as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    samples = pcm.astype(np.float32) / 32768.0
    from faster_whisper import WhisperModel
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    segments, info = model.transcribe(samples, vad_filter=True)
    segs = [(int(s.start), s.text.strip()) for s in segments if s.text.strip()]
    return segs, f"faster-whisper '{WHISPER_MODEL}' (language: {info.language})"


def extract_frames(url, workdir, duration):
    """Best-effort: 4 key frames from a low-res copy. Never fatal."""
    if not duration or duration > 3600:
        return []
    r = ytdlp("-f", "bestvideo[height<=480]/best[height<=480]/best",
              "--no-playlist",
              "-o", str(workdir / "video.%(ext)s"), url, timeout=900)
    video = next(iter(p for p in sorted(workdir.glob("video.*"))
                      if p.suffix not in (".part", ".ytdl")), None)
    if r.returncode != 0 or video is None:
        return []
    frames = []
    for i, frac in enumerate((0.08, 0.35, 0.62, 0.9)):
        out = workdir / f"frame_{i+1}.jpg"
        rr = run(["ffmpeg", "-y", "-ss", str(duration * frac), "-i", str(video),
                  "-frames:v", "1", "-q:v", "4", str(out)], timeout=120)
        if rr.returncode == 0 and out.exists():
            frames.append(out.name)
    video.unlink(missing_ok=True)
    return frames


# ------------------------------------------------------------ synthesis
def gemini_json(prompt, image_paths=()):
    """One Gemini call returning parsed JSON. Images = key frames.

    Auth, in order: GEMINI_API_KEY env var (Hugging Face deployment),
    else the Muse Google-Gemini connector (local VM). The key is only
    ever read from the environment — never stored in a file.
    """
    import base64

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            raise RuntimeError("redirect refused, verify the endpoint")

    parts = [{"text": prompt}]
    for p in image_paths:
        parts.append({"inlineData": {
            "mimeType": "image/jpeg",
            "data": base64.b64encode(Path(p).read_bytes()).decode()}})
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{GEMINI_MODEL}:generateContent")
    body = {"contents": [{"parts": parts}],
            "generationConfig": {"responseMimeType": "application/json",
                                 "temperature": 0.3}}
    headers = {"Content-Type": "application/json"}
    if GEMINI_API_KEY:
        headers["x-goog-api-key"] = GEMINI_API_KEY
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers=headers, method="POST")
    if GEMINI_API_KEY:
        with urllib.request.build_opener(NoRedirect()).open(
                req, timeout=240) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    else:
        try:
            sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
            from dynamic_credentials import (add_surrogate_to_request,
                                             read_json_response)
        except ImportError:
            raise RuntimeError(
                "Gemini is not configured: set the GEMINI_API_KEY "
                "environment variable (on Hugging Face: Settings -> "
                "Variables and secrets).")
        add_surrogate_to_request(
            req, "custom.google-gemini",
            allowed_hosts=["generativelanguage.googleapis.com"])
        with urllib.request.build_opener(NoRedirect()).open(
                req, timeout=240) as resp:
            data = read_json_response(resp)
    return json.loads(data["candidates"][0]["content"]["parts"][0]["text"])


def gemini_synthesize(meta, transcript_lines):
    prompt = f"""You are a study-notes agent for STUDENTS. Use simple, clear English a school student can follow. Study this video transcript and return ONLY valid JSON (no markdown fences) with exactly this shape:
{{
 "summary": "5-8 sentence summary in simple English",
 "key_points": [{{"point": "...", "timestamp_sec": 0}}],
 "sections": [{{"title": "...", "start_sec": 0, "notes": "2-4 sentences"}}],
 "quotes": [{{"text": "EXACT words copied from the transcript", "timestamp_sec": 0}}],
 "action_items": ["practical things the viewer should do or remember"],
 "quiz": [{{"question": "...", "options": ["A","B","C","D"], "answer_index": 0}}],
 "flashcards": [{{"front": "question or term", "back": "short answer"}}],
 "learning_plan": ["step 1 ...", "step 2 ..."]
}}
Rules: 6-10 key_points, 3-6 sections, 3-5 quotes copied EXACTLY word-for-word from the transcript IN THE TRANSCRIPT'S OWN LANGUAGE, 5 quiz questions with 4 options each, 8 flashcards, 3-5 learning_plan steps. Timestamps must come from the [m:ss] markers and must never exceed the video duration. Do not invent facts not in the transcript.

Video title: {meta['title']}
Uploader: {meta['uploader']}
Duration: {fmt_ts(meta['duration'])}

Transcript:
{transcript_lines[:110000]}"""
    return gemini_json(prompt)


def creator_style_analysis(meta, transcript_lines, frame_paths, words_per_min):
    """Mode 2 — CONTENT CREATORS: why this video works, as a formula."""
    prompt = f"""You are a video-strategy analyst for content creators. Analyse this video's STYLE (not just its topic). The attached images are key frames from the video. Return ONLY valid JSON:
{{
 "hook": {{"first_10_seconds": "what happens/said", "hook_type": "curiosity gap / shock / question / promise / story / other", "why_it_works": "..."}},
 "structure": [{{"beat": "...", "start_sec": 0, "purpose": "..."}}],
 "pacing": {{"assessment": "...", "retention_devices": ["open loops, pattern interrupts, re-hooks..."]}},
 "visuals": {{"style": "...", "camera_and_editing": "...", "text_and_graphics": "..."}},
 "title_thumbnail": {{"title_analysis": "...", "thumbnail_or_first_frame": "...", "search_words": ["..."]}},
 "why_it_works": ["..."],
 "reusable_formula": ["step-by-step formula another creator can copy"],
 "improvements": ["honest weaknesses and fixes"]
}}
Rules: every start_sec MUST come from the transcript [m:ss] markers and must NEVER exceed the video duration ({meta['duration']} seconds); the final beat starts before the end, not after it. Be specific to THIS video (quote its actual words/images), never generic advice.
Measured narration speed: {words_per_min:.0f} words/minute. Video title: {meta['title']} | Uploader: {meta['uploader']} | Duration: {fmt_ts(meta['duration'])}
Transcript:
{transcript_lines[:60000]}"""
    return gemini_json(prompt, frame_paths)


def prompt_reverse_engineer(meta, transcript_lines, frame_paths):
    """Mode 3 — AI-VIDEO PROMPT reverse-engineering from key frames."""
    prompt = f"""You are an AI-video prompt engineer. The attached images are key frames from a video. Judge whether it looks AI-generated, then write the likely generation PROMPT(S) that created it, ready to reuse in tools like Veo/Runway/Kling.
Calibration rules (important): clean 2D vector animation, cartoons, motion graphics, stock footage and polished editing are NOT evidence of AI generation — most educational animation is human-made. Rate "high" ONLY with concrete artifacts (extra/melted fingers, garbled text, morphing faces/objects, impossible physics, inconsistent characters between frames). If frames show consistent hand-drawn/vector style with no artifacts, rate "low" and say it looks human-made, while still giving a prompt to recreate the look. Evidence must describe what is actually visible in the frames, and the prompt's style MUST match the frames exactly (2D vector stays 2D vector — never upgrade it to 3D/photoreal).
Return ONLY valid JSON:
{{
 "ai_generated_likelihood": "high / medium / low",
 "evidence": ["visual clues: hands, text, physics, skin, consistency..."],
 "main_prompt": "one complete ready-to-paste prompt covering subject, action, setting, camera movement, lighting, style, mood",
 "negative_prompt": "things to exclude",
 "technical": {{"aspect_ratio": "...", "duration_guess": "...", "camera": "...", "lighting": "...", "style_tags": ["..."], "audio_cues": "voice/music/ASMR description from transcript"}},
 "scene_prompts": [{{"scene": "...", "prompt": "..."}}],
 "reuse_tips": ["how to adapt this prompt for a new video"]
}}
Video title: {meta['title']} | Duration: {fmt_ts(meta['duration'])}
Transcript (for audio/voice cues):
{transcript_lines[:20000]}"""
    return gemini_json(prompt, frame_paths)


def ask_about_study(slug, question):
    """Follow-up Q&A grounded in a past study's transcript (memory)."""
    workdir = STUDIES / slug
    transcript = (workdir / "transcript.txt").read_text(encoding="utf-8")
    meta = json.loads((workdir / "meta.json").read_text(encoding="utf-8"))
    prompt = f"""Answer the user's question using ONLY this video transcript. Cite [m:ss] timestamps. If the answer is not in the video, say so plainly. Answer in simple English (or the language of the question). Return ONLY valid JSON: {{"answer": "...", "timestamps": ["0:42"]}}
Video: {meta['title']}
Transcript:
{transcript[:110000]}

Question: {question}"""
    return gemini_json(prompt)


def extractive_synthesize(meta, segs):
    """No-LLM fallback: frequency-scored sentences, honestly labelled."""
    full = " ".join(t for _, t in segs)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", full) if len(s) > 40]
    freq = {}
    for w in re.findall(r"[a-z]{4,}", full.lower()):
        freq[w] = freq.get(w, 0) + 1
    scored = sorted(sentences,
                    key=lambda s: sum(freq.get(w, 0) for w in re.findall(r"[a-z]{4,}", s.lower())),
                    reverse=True)
    top = scored[:8]
    return {
        "summary": " ".join(top[:3]),
        "key_points": [{"point": s, "timestamp_sec": 0} for s in top],
        "sections": [], "quotes": [{"text": s, "timestamp_sec": 0} for s in top[:3]],
        "action_items": [], "quiz": [], "learning_plan": [],
        "_fallback": True,
    }


# ------------------------------------------------------------ evaluation
def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def evaluate(notes, segs, duration):
    """CS329Z-style check: is every claim grounded in the transcript?"""
    transcript_norm = " ".join(" ".join(norm(t)) for _, t in segs)
    checks = []
    for q in notes.get("quotes", []):
        words = norm(q.get("text", ""))
        probe = " ".join(words[:8])
        ok = bool(probe) and probe in transcript_norm
        checks.append({"type": "quote", "item": q.get("text", "")[:90],
                       "grounded": ok})
    for coll in ("key_points", "sections"):
        for item in notes.get(coll, []):
            ts = item.get("timestamp_sec", item.get("start_sec", 0)) or 0
            ok = 0 <= ts <= max(duration, 0) + 5
            label = item.get("point") or item.get("title") or ""
            checks.append({"type": f"{coll[:-1]}_timestamp",
                           "item": f"[{fmt_ts(ts)}] {label[:70]}",
                           "grounded": ok})
    for kp in notes.get("key_points", []):
        words = [w for w in norm(kp.get("point", "")) if len(w) > 4]
        if words:
            hit = sum(1 for w in words if w in transcript_norm) / len(words)
            checks.append({"type": "key_point_overlap",
                           "item": kp.get("point", "")[:70],
                           "grounded": hit >= 0.35,
                           "detail": f"{hit:.0%} of content words in transcript"})
    passed = sum(1 for c in checks if c["grounded"])
    return {"checks": checks, "passed": passed, "total": len(checks),
            "verdict": "PASS" if checks and passed == len(checks)
                       else ("PARTIAL" if passed else "FAIL")}


# ------------------------------------------------------------- rendering
def render_notes_md(meta, notes, ev, transcript_source, frames):
    L = [f"# Study Notes — {meta['title']}", "",
         f"- **Source:** {meta['url']}",
         f"- **Uploader:** {meta['uploader'] or 'unknown'} · "
         f"**Duration:** {fmt_ts(meta['duration'])} · "
         f"**Transcript:** {transcript_source}",
         f"- **Studied:** {datetime.now().strftime('%d %b %Y, %H:%M')}",
         f"- **Evaluation check:** {ev['verdict']} "
         f"({ev['passed']}/{ev['total']} items grounded in transcript)", ""]
    if notes.get("_fallback"):
        L += ["> ⚠️ Gemini synthesis was unavailable; these notes are an "
              "extractive summary (top sentences), not AI-written.", ""]
    L += ["## Summary", "", notes.get("summary", ""), "", "## Key points", ""]
    for kp in notes.get("key_points", []):
        L.append(f"- **[{fmt_ts(kp.get('timestamp_sec', 0))}]** {kp['point']}")
    if notes.get("sections"):
        L += ["", "## Sections", ""]
        for s in notes["sections"]:
            L += [f"### [{fmt_ts(s.get('start_sec', 0))}] {s['title']}", "",
                  s.get("notes", ""), ""]
    if notes.get("quotes"):
        L += ["## Notable quotes", ""]
        for q in notes["quotes"]:
            L.append(f"> \"{q['text']}\" — [{fmt_ts(q.get('timestamp_sec', 0))}]")
        L.append("")
    if notes.get("action_items"):
        L += ["## Action items / teachings", ""]
        L += [f"- {a}" for a in notes["action_items"]] + [""]
    if frames:
        L += ["## Key frames", ""]
        L += [f"![frame]({f})" for f in frames] + [""]
    if notes.get("learning_plan"):
        L += ["## Learning plan", ""]
        L += [f"{i}. {s}" for i, s in enumerate(notes["learning_plan"], 1)] + [""]
    if notes.get("quiz"):
        L += ["## Quiz (answers at the end)", ""]
        for i, q in enumerate(notes["quiz"], 1):
            L.append(f"**Q{i}. {q['question']}**")
            L += [f"   {chr(65+j)}. {o}" for j, o in enumerate(q["options"])]
            L.append("")
        L.append("**Answers:** " + ", ".join(
            f"Q{i}={chr(65+q['answer_index'])}"
            for i, q in enumerate(notes["quiz"], 1)))
        L.append("")
    if notes.get("flashcards"):
        L += ["## Flashcards", ""]
        for i, f in enumerate(notes["flashcards"], 1):
            L.append(f"{i}. **Q:** {f['front']}  \n   **A:** {f['back']}")
        L.append("")
    flagged = [c for c in ev["checks"] if not c["grounded"]]
    if flagged:
        L += ["## ⚠️ Evaluation flags (not grounded in transcript)", ""]
        L += [f"- [{c['type']}] {c['item']}" for c in flagged] + [""]
    return "\n".join(L)


def render_slides_html(meta, notes, frames):
    def esc(s):
        return html.escape(str(s))

    slides = [f"<section class='slide title'><h1>{esc(meta['title'])}</h1>"
              f"<p class='sub'>{esc(meta['uploader'])} · "
              f"{fmt_ts(meta['duration'])} · studied by Video Study Agent</p>"
              + (f"<img src='{frames[0]}'>" if frames else "") + "</section>"]
    slides.append(f"<section class='slide'><h2>Summary</h2>"
                  f"<p class='big'>{esc(notes.get('summary',''))}</p></section>")
    kps = notes.get("key_points", [])
    for i in range(0, len(kps), 4):
        items = "".join(
            f"<li><span class='ts'>[{fmt_ts(k.get('timestamp_sec',0))}]</span> "
            f"{esc(k['point'])}</li>" for k in kps[i:i+4])
        slides.append(f"<section class='slide'><h2>Key points</h2>"
                      f"<ul>{items}</ul></section>")
    for idx, s in enumerate(notes.get("sections", [])):
        img = (f"<img src='{frames[idx % len(frames)]}'>" if frames else "")
        slides.append(
            f"<section class='slide'><h2><span class='ts'>"
            f"[{fmt_ts(s.get('start_sec',0))}]</span> {esc(s['title'])}</h2>"
            f"<p class='big'>{esc(s.get('notes',''))}</p>{img}</section>")
    if notes.get("quotes"):
        qs = "".join(f"<blockquote>“{esc(q['text'])}”"
                     f"<footer>[{fmt_ts(q.get('timestamp_sec',0))}]</footer>"
                     f"</blockquote>" for q in notes["quotes"][:3])
        slides.append(f"<section class='slide'><h2>Notable quotes</h2>{qs}</section>")
    if notes.get("action_items"):
        items = "".join(f"<li>{esc(a)}</li>" for a in notes["action_items"])
        slides.append(f"<section class='slide'><h2>Action items</h2>"
                      f"<ul>{items}</ul></section>")
    if notes.get("quiz"):
        for i, q in enumerate(notes["quiz"], 1):
            opts = "".join(f"<li>{chr(65+j)}. {esc(o)}</li>"
                           for j, o in enumerate(q["options"]))
            slides.append(
                f"<section class='slide'><h2>Quiz Q{i}</h2>"
                f"<p class='big'>{esc(q['question'])}</p><ul>{opts}</ul>"
                f"<p class='answer'>Answer: {chr(65+q['answer_index'])}</p>"
                f"</section>")
    body = "\n".join(slides)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{esc(meta['title'])} — Slides</title><style>
body{{margin:0;font-family:'Noto Sans',system-ui,sans-serif;background:#0f1b2d;color:#eef3fa}}
.slide{{min-height:100vh;box-sizing:border-box;padding:6vh 8vw;display:flex;
flex-direction:column;justify-content:center;border-bottom:4px solid #d4a017}}
h1{{font-size:2.6rem;line-height:1.2}} h2{{font-size:2rem;color:#f2c94c}}
.big{{font-size:1.35rem;line-height:1.6}} li{{font-size:1.25rem;line-height:1.55;margin:.6em 0}}
.ts{{color:#8ecae6;font-weight:700}} .sub{{color:#b8c7dd;font-size:1.2rem}}
img{{max-width:640px;width:100%;border-radius:12px;margin-top:1.2rem}}
blockquote{{font-size:1.4rem;font-style:italic;border-left:5px solid #d4a017;
margin:1em 0;padding-left:1em}} blockquote footer{{font-size:1rem;color:#8ecae6}}
.answer{{color:#7ee2a0;font-weight:700}}
@media print{{.slide{{min-height:auto;page-break-after:always;background:#fff;color:#111}}
h2{{color:#8a6d00}} .ts{{color:#005f8f}}}}
</style></head><body>{body}
<script>let s=[...document.querySelectorAll('.slide')],i=0;
addEventListener('keydown',e=>{{if(e.key=='ArrowRight'||e.key==' ')i=Math.min(i+1,s.length-1);
if(e.key=='ArrowLeft')i=Math.max(i-1,0);s[i].scrollIntoView({{behavior:'smooth'}})}});
</script></body></html>"""


def render_notes_pdf(md_text, out_path):
    """Simple, clean PDF from the markdown notes via PyMuPDF."""
    import fitz
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4
    y = 56
    for raw in md_text.splitlines():
        line = raw.rstrip()
        if line.startswith("!["):
            continue
        size, bold = 11, False
        if line.startswith("# "):
            line, size, bold = line[2:], 18, True
        elif line.startswith("## "):
            line, size, bold = line[3:], 14, True
        elif line.startswith("### "):
            line, size, bold = line[4:], 12, True
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line).replace("`", "")
        if not line.strip():
            y += 8
            continue
        # wrap to page width
        words, cur = line.split(), ""
        wrapped = []
        for w in words:
            trial = f"{cur} {w}".strip()
            if fitz.get_text_length(trial, fontname="hebo" if bold else "helv",
                                    fontsize=size) > 483 and cur:
                wrapped.append(cur)
                cur = w
            else:
                cur = trial
        wrapped.append(cur)
        for wl in wrapped:
            if y > 786:
                page = doc.new_page(width=595, height=842)
                y = 56
            page.insert_text((56, y), wl, fontsize=size,
                             fontname="hebo" if bold else "helv",
                             color=(0.06, 0.11, 0.18))
            y += size * 1.45
    doc.save(out_path)
    doc.close()


def render_style_md(meta, st, words_per_min):
    h = st.get("hook", {})
    L = [f"# Creator Style Breakdown — {meta['title']}", "",
         f"- **Source:** {meta['url']} · **Duration:** {fmt_ts(meta['duration'])}"
         f" · **Narration speed:** {words_per_min:.0f} words/min", "",
         "## The hook (first 10 seconds)", "",
         f"- **What happens:** {h.get('first_10_seconds','')}",
         f"- **Hook type:** {h.get('hook_type','')}",
         f"- **Why it works:** {h.get('why_it_works','')}", "",
         "## Structure", ""]
    for b in st.get("structure", []):
        L.append(f"- **[{fmt_ts(b.get('start_sec',0))}] {b.get('beat','')}**"
                 f" — {b.get('purpose','')}")
    p = st.get("pacing", {})
    L += ["", "## Pacing", "", p.get("assessment", ""), "",
          "**Retention devices:** " + "; ".join(p.get("retention_devices", [])), ""]
    v = st.get("visuals", {})
    L += ["## Visuals", "", f"- **Style:** {v.get('style','')}",
          f"- **Camera/editing:** {v.get('camera_and_editing','')}",
          f"- **Text/graphics:** {v.get('text_and_graphics','')}", ""]
    t = st.get("title_thumbnail", {})
    L += ["## Title & thumbnail", "", f"- **Title:** {t.get('title_analysis','')}",
          f"- **Thumbnail/first frame:** {t.get('thumbnail_or_first_frame','')}",
          f"- **Search words:** {', '.join(t.get('search_words', []))}", "",
          "## Why it works", ""]
    L += [f"- {w}" for w in st.get("why_it_works", [])]
    L += ["", "## Reusable formula", ""]
    L += [f"{i}. {s}" for i, s in enumerate(st.get("reusable_formula", []), 1)]
    L += ["", "## Honest improvements", ""]
    L += [f"- {s}" for s in st.get("improvements", [])] + [""]
    return "\n".join(L)


def render_prompt_md(meta, pr):
    tech = pr.get("technical", {})
    L = [f"# Reverse-Engineered AI Prompt — {meta['title']}", "",
         f"- **Source:** {meta['url']}",
         f"- **Looks AI-generated?** {pr.get('ai_generated_likelihood','')}",
         "- **Evidence:** " + "; ".join(pr.get("evidence", [])), "",
         "## Main prompt (ready to paste)", "", "```",
         pr.get("main_prompt", ""), "```", "",
         "## Negative prompt", "", "```", pr.get("negative_prompt", ""),
         "```", "", "## Technical settings", "",
         f"- **Aspect ratio:** {tech.get('aspect_ratio','')}",
         f"- **Duration guess:** {tech.get('duration_guess','')}",
         f"- **Camera:** {tech.get('camera','')}",
         f"- **Lighting:** {tech.get('lighting','')}",
         f"- **Style tags:** {', '.join(tech.get('style_tags', []))}",
         f"- **Audio cues:** {tech.get('audio_cues','')}", ""]
    if pr.get("scene_prompts"):
        L += ["## Scene-by-scene prompts", ""]
        for s in pr["scene_prompts"]:
            L += [f"### {s.get('scene','')}", "", "```",
                  s.get("prompt", ""), "```", ""]
    L += ["## Reuse tips", ""]
    L += [f"- {t}" for t in pr.get("reuse_tips", [])] + [""]
    return "\n".join(L)


# ---------------------------------------------------------------- memory
def load_index():
    if INDEX.exists():
        try:
            return json.loads(INDEX.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return []


def save_index(entries):
    INDEX.write_text(json.dumps(entries, indent=2, ensure_ascii=False),
                     encoding="utf-8")


# ----------------------------------------------------------------- study
MODES = ("student", "creator", "prompt")


def study(url, modes=("student",), log=print):
    modes = tuple(m for m in modes if m in MODES) or ("student",)
    t0 = time.time()
    log(f"[tool] yt-dlp: reading metadata for {url}")
    meta = fetch_metadata(url)
    log(f"       title: {meta['title']} ({fmt_ts(meta['duration'])})")
    slug = slugify(meta["title"]) + "-" + (meta["id"] or slugify(url)[-8:])
    workdir = STUDIES / slug
    workdir.mkdir(parents=True, exist_ok=True)

    log("[tool] yt-dlp: looking for captions…")
    segs, source = fetch_captions(url, workdir)
    if not segs:
        log("[tool] no captions — downloading audio for faster-whisper…")
        segs, source = transcribe_audio(url, workdir)
    log(f"       transcript: {len(segs)} segments via {source}")
    transcript_lines = "\n".join(f"[{fmt_ts(s)}] {t}" for s, t in segs)
    (workdir / "transcript.txt").write_text(transcript_lines, encoding="utf-8")

    log("[tool] ffmpeg: extracting key frames…")
    frames = extract_frames(url, workdir, meta["duration"])
    log(f"       frames: {len(frames)}")

    log(f"[tool] Gemini ({GEMINI_MODEL}): synthesizing notes/slides/quiz…")
    synthesis = "gemini"
    try:
        notes = gemini_synthesize(meta, transcript_lines)
    except Exception as e:  # quota/offline -> honest extractive fallback
        log(f"       Gemini unavailable ({e}); extractive fallback")
        notes = extractive_synthesize(meta, segs)
        synthesis = "extractive-fallback"

    log("[eval] checking every quote/timestamp against the transcript…")
    ev = evaluate(notes, segs, meta["duration"])
    log(f"       {ev['verdict']}: {ev['passed']}/{ev['total']} grounded")

    md = render_notes_md(meta, notes, ev, source, frames)
    (workdir / "notes.md").write_text(md, encoding="utf-8")
    try:
        render_notes_pdf(md, workdir / "notes.pdf")
    except Exception as e:
        log(f"       PDF failed ({e}); notes.md still saved")
    (workdir / "slides.html").write_text(
        render_slides_html(meta, notes, frames), encoding="utf-8")

    frame_paths = [workdir / f for f in frames]
    words = sum(len(t.split()) for _, t in segs)
    wpm = words / max(meta["duration"] / 60, 0.1)
    extras = {}
    if "creator" in modes:
        log("[tool] Gemini: creator style analysis (with key frames)…")
        try:
            st = creator_style_analysis(meta, transcript_lines, frame_paths, wpm)
            (workdir / "style.md").write_text(
                render_style_md(meta, st, wpm), encoding="utf-8")
            extras["style"] = st
        except Exception as e:
            log(f"       style analysis failed: {e}")
    if "prompt" in modes:
        log("[tool] Gemini: reverse-engineering AI prompt (key frames)…")
        try:
            pr = prompt_reverse_engineer(meta, transcript_lines, frame_paths)
            (workdir / "prompt.md").write_text(
                render_prompt_md(meta, pr), encoding="utf-8")
            extras["prompt"] = pr
        except Exception as e:
            log(f"       prompt reverse-engineering failed: {e}")
    for junk in ("audio.mp3", "audio16k.wav"):
        (workdir / junk).unlink(missing_ok=True)

    record = {**meta, "slug": slug, "transcript_source": source,
              "synthesis": synthesis, "evaluation": ev, "modes": list(modes),
              "notes": notes, "extras": extras, "frames": frames,
              "studied_at": datetime.now(timezone.utc).isoformat(),
              "seconds_taken": round(time.time() - t0, 1)}
    (workdir / "meta.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    entries = [e for e in load_index() if e.get("slug") != slug]
    entries.append({k: record[k] for k in
                    ("slug", "title", "url", "uploader", "duration",
                     "studied_at", "synthesis")})
    entries[-1]["eval_verdict"] = ev["verdict"]
    save_index(entries)
    log(f"[done] {workdir}  ({record['seconds_taken']}s)")
    return record, workdir


def cmd_list():
    entries = load_index()
    if not entries:
        print("No studies yet. Run: python3 agent.py <video-url>")
        return
    for e in entries:
        print(f"- {e['title']}\n  {e['url']}\n  studied {e['studied_at'][:10]}"
              f" · eval {e.get('eval_verdict','?')} · studies/{e['slug']}/")


# ------------------------------------------------- shared chat core
# One core for every front-end: web chat UI, Android app (WebView),
# and later a WhatsApp Business adapter (adapters/whatsapp.py).
def process_message(text, modes=("student",), current_slug=None):
    """Handle one chat message. Returns (reply_dict, new_current_slug)."""
    text = (text or "").strip()
    if text.startswith("http"):
        record, _ = study(text, modes=modes)
        notes = record.get("notes", {})
        for kp in notes.get("key_points", []):
            kp["ts"] = fmt_ts(kp.get("timestamp_sec", 0))
        reply = {"type": "study", "slug": record["slug"],
                 "title": record["title"], "uploader": record["uploader"],
                 "duration_fmt": fmt_ts(record["duration"]),
                 "evaluation": {k: record["evaluation"][k]
                                for k in ("verdict", "passed", "total")},
                 "notes": notes,
                 "style": record.get("extras", {}).get("style"),
                 "prompt": record.get("extras", {}).get("prompt")}
        return reply, record["slug"]
    if current_slug:
        try:
            ans = ask_about_study(current_slug, text)
        except Exception as e:
            ans = {"answer": f"I cannot answer questions right now "
                             f"({e}). The study notes themselves are "
                             f"still saved in memory.",
                   "timestamps": []}
        return {"type": "answer", **ans}, current_slug
    return {"type": "answer",
            "answer": "Paste a video link first, then I can answer "
                      "questions about it.", "timestamps": []}, current_slug


# ---------------------------------------------------------------- web UI
def serve(port=8765, host="0.0.0.0"):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, unquote, urlsplit

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_bytes(self, data, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers",
                             "Content-Type, X-App-Password")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, obj, code=200):
            self.send_bytes(json.dumps(obj, ensure_ascii=False).encode(),
                            "application/json; charset=utf-8", code)

        def role(self, query):
            """Two-password gate. APP_PASSWORD = owner (teacher,
            full access); STUDENT_PASSWORD = student (student mode
            + follow-up questions only). Accepts the X-App-Password
            header (app) or ?pw= (file links opened in a browser).
            Returns "owner", "student", or None (rejected). When no
            APP_PASSWORD is set (local use) everyone is owner, as
            before."""
            if not APP_PASSWORD:
                return "owner"
            given = (self.headers.get("X-App-Password")
                     or (query.get("pw") or [""])[0])
            if given and hmac.compare_digest(given, APP_PASSWORD):
                return "owner"
            if (STUDENT_PASSWORD and given
                    and hmac.compare_digest(given, STUDENT_PASSWORD)):
                return "student"
            return None

        def authorized(self, query):
            return self.role(query) is not None

        def deny(self):
            self.send_json(
                {"error": "Password required. Open ⚙ Server in the "
                          "app and enter the app password."}, 401)

        def do_OPTIONS(self):
            self.send_bytes(b"", "text/plain")

        def do_GET(self):
            split = urlsplit(self.path)
            path, query = split.path, parse_qs(split.query)
            if path in ("/", "/index.html", "/app.html"):
                self.send_bytes((BASE / "app.html").read_bytes(),
                                "text/html; charset=utf-8")
            elif path == "/api/health":
                self.send_json({
                    "ok": True, "service": "video-study-agent",
                    "gemini_configured": gemini_available(),
                    "gemini_model": GEMINI_MODEL,
                    "password_required": bool(APP_PASSWORD),
                    "student_version_available": bool(STUDENT_PASSWORD),
                    "studies_in_memory": len(load_index())})
            elif path == "/api/whoami":
                role = self.role(query)
                if role is None:
                    return self.deny()
                self.send_json({
                    "role": role,
                    "student_version_available": bool(STUDENT_PASSWORD)})
            elif path == "/api/studies":
                if not self.authorized(query):
                    return self.deny()
                self.send_json(load_index())
            elif path.startswith("/study/"):
                if not self.authorized(query):
                    return self.deny()
                rel = unquote(path[len("/study/"):])
                target = (STUDIES / rel).resolve()
                if STUDIES.resolve() in target.parents and target.is_file():
                    ctype = {".html": "text/html", ".md": "text/plain",
                             ".pdf": "application/pdf",
                             ".jpg": "image/jpeg"}.get(
                                 target.suffix, "application/octet-stream")
                    self.send_bytes(target.read_bytes(),
                                    ctype + "; charset=utf-8")
                else:
                    self.send_json({"error": "not found"}, 404)
            else:
                self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            try:
                split = urlsplit(self.path)
                role = self.role(parse_qs(split.query))
                if role is None:
                    return self.deny()
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                if split.path == "/api/study":
                    modes = body.get("modes") or (
                        [body["mode"]] if body.get("mode") else ["student"])
                    if isinstance(modes, str):
                        modes = [modes]
                    if "all" in modes:
                        modes = list(MODES)
                    modes = [m for m in modes if m in MODES] or ["student"]
                    if role == "student":
                        if "student" not in modes:
                            return self.send_json(
                                {"error": "This mode is for the "
                                          "teacher version. Student "
                                          "notes are available — "
                                          "paste a link with 📚 "
                                          "Student notes selected."},
                                403)
                        modes = ["student"]
                    reply, _ = process_message(
                        body.get("url", ""), modes=tuple(modes))
                    reply["role"] = role
                    self.send_json(reply)
                elif split.path == "/api/ask":
                    reply, _ = process_message(
                        body.get("question", ""),
                        current_slug=body.get("slug"))
                    self.send_json(reply)
                else:
                    self.send_json({"error": "not found"}, 404)
            except Exception as e:
                self.send_json({"error": str(e)}, 500)

    print(f"Video Study Agent: http://localhost:{port}  (Ctrl+C to stop)")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    arg = sys.argv[1]
    if arg == "list":
        cmd_list()
    elif arg == "serve":
        serve(int(sys.argv[2]) if len(sys.argv) > 2
              else int(os.environ.get("PORT", "8765")))
    elif arg == "ask" and len(sys.argv) >= 4:
        print(ask_about_study(sys.argv[2], " ".join(sys.argv[3:]))["answer"])
    elif arg.startswith("http"):
        modes = ("student", "creator", "prompt")
        if "--mode" in sys.argv:
            m = sys.argv[sys.argv.index("--mode") + 1]
            modes = MODES if m == "all" else tuple(m.split(","))
        try:
            study(arg, modes=modes)
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
