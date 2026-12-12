
# 🎓 Video Study Agent

Paste any public video link (YouTube, Facebook reel, …) in the chat.
The agent studies the video and replies with:

1. **📚 Student notes** — summary, key points with timestamps,
   sections, quotes, action items, learning plan, quiz, flashcards,
   slides deck and PDF, in simple English.
2. **🎬 Creator style** — hook analysis, structure, pacing,
   visuals, title/thumbnail analysis, why it works, reusable formula.
3. **🤖 AI prompt** — if the video looks AI-generated, the likely
   generation prompt, ready to reuse.

After studying, ask follow-up questions — answers come from the
video's transcript with timestamps. Every quote and timestamp is
checked against the real transcript (evaluation); ungrounded items
are flagged, never hidden.

## Configuration (environment variables — never put these in files)

Set under **your host's environment settings (e.g. Render → Environment)**:

| Name | Required | What it is |
|---|---|---|
| `GEMINI_API_KEY` | Yes, for full quality | Gemini API key from Google AI Studio. Without it, notes fall back to a labelled extractive summary and the style/prompt modes are skipped. |
| `APP_PASSWORD` | Strongly recommended | Password the app must send. A free Space is public — without this, anyone who finds the URL can use your Gemini quota and read past studies. |
| `GEMINI_MODEL` | No | Override the Gemini model name if the default is unavailable on your key. |
| `VSA_WHISPER_MODEL` | No | `small` = better Urdu transcription, slower. Default `base`. |

## Honest free-tier behaviour

- **Sleep/wake:** a free Space sleeps after a period of inactivity
  (about 48 hours). The first visit after sleep takes roughly
  30 seconds to 2 minutes to wake and rebuild — the app may show an
  error once; wait and send again.
- **Memory is temporary:** past studies are stored on the Space's
  disk, which is wiped on every rebuild/restart on the free tier
  (persistent storage is a paid add-on). Download notes/PDFs you
  want to keep. If `/data` persistent storage is ever attached, the
  agent uses it automatically.
- **Public links only:** the agent never signs into any account.
  Some YouTube videos refuse datacenter IPs ("Sign in to confirm
  you're not a bot") — those links will fail here even though they
  work at home. Facebook reels usually work.
- **Speed:** free CPU is shared and slow. A captioned short video
  takes ~1 minute; transcribing a 10-minute video without captions
  can take several minutes.

## Android app

The companion APK (`VideoStudyAgent.apk`) is a chat front-end for
this service. In the app: **⚙ Server** → enter
`https://<hf-username>-video-study-agent.hf.space` and the
`APP_PASSWORD` value.
