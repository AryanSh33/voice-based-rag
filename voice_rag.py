"""Voice RAG: transcribe(audio) -> retrieve(query) -> answer(query, chunks) -> speak(text).

STT follows FreeFlow (github.com/zachlatta/freeflow): Groq Whisper large-v3.
Keys: GROQ_API_KEY, GEMINI_API_KEY, SARVAM_API_KEY (optional, voice), read from .env or the environment.
"""
import base64
import io
import os
import re
import sys
import wave
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from google import genai

from ingest import retrieve

load_dotenv(Path(__file__).parent / ".env")  # real env vars still win over .env

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
STT_MODEL = "whisper-large-v3"
ANSWER_MODEL = "gemini-3.5-flash-lite"
TTS_MODEL = "gemini-3.8-flash-lite-tts"
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
SARVAM_MODEL = "bulbul:v3"
SARVAM_MAX_CHARS = 2500
OUT_WAV = Path(__file__).parent / "answer.wav"
MIC_WAV = Path(__file__).parent / "question.wav"


# The only languages the app supports. Whisper is told the language instead of guessing,
# because it often hears spoken Hindi as Urdu.
LANGUAGES = {"English": "en", "Hindi": "hi", "Marathi": "mr", "Kannada": "kn", "Telugu": "te"}


def transcribe(audio_path, language="English"):
    """Speech -> (text, language) with Groq Whisper, the same call FreeFlow makes, in one of LANGUAGES."""
    path = Path(audio_path)
    with path.open("rb") as f:
        r = httpx.post(
            GROQ_STT_URL,
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            data={"model": STT_MODEL, "language": LANGUAGES[language]},
            files={"file": (path.name, f)},  # Groq accepts wav/mp3/m4a/ogg/webm/flac, max 25 MB on free tier
            timeout=60,
        )
    if r.status_code != 200:
        raise RuntimeError(f"Groq STT {r.status_code}: {r.text}")
    return r.json()["text"].strip(), language


def to_english(query, language):
    """The Chroma index uses an English-only embedding model, so search with an English query."""
    if language.lower() in ("english", "en"):
        return query
    client = genai.Client()  # keep a reference: a throwaway client gets closed mid-request
    resp = client.models.generate_content(
        model=ANSWER_MODEL,
        contents=f"Translate this {language} question to English. Output only the translation.\n\n{query}",
    )
    return resp.text.strip()


def answer(query, chunks, language="english"):
    """Answer the query with Gemini, grounded only in the retrieved chunks, in the speaker's language."""
    context = "\n\n".join(f"[{c['source']} p.{c['page']}]\n{c['text']}" for c in chunks)
    prompt = (
        "Answer the question using only the context below, which comes from a PDF and may be a table or index: "
        "use whatever relevant facts it has, even if partial. Say you don't know only if nothing in it is relevant. "
        "Keep it short and conversational: it will be read aloud, so no markdown, lists or citations. "
        f"The user spoke {language}: reply in {language}, in its native script, even though the context is English. "
        "Keep scheme names, numbers and amounts exact.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    client = genai.Client()
    resp = client.models.generate_content(model=ANSWER_MODEL, contents=prompt)
    return resp.text


def _sarvam_tts(text, language, out_path):
    """Sarvam Bulbul TTS (natural Indian voices). One request takes at most 2,500 characters, so long
    answers are sent in sentence-sized pieces and the WAVs joined."""
    pieces, cur = [], ""
    for sentence in re.split(r"(?<=[.!?।])\s+", text.strip()):
        if cur and len(cur) + len(sentence) + 1 > SARVAM_MAX_CHARS:
            pieces.append(cur)
            cur = ""
        cur = f"{cur} {sentence}".strip()
    pieces.append(cur)
    pieces = [p[i:i + SARVAM_MAX_CHARS] for p in pieces for i in range(0, len(p), SARVAM_MAX_CHARS)]  # one huge sentence
    out = None
    try:
        for piece in pieces:
            r = httpx.post(
                SARVAM_TTS_URL,
                headers={"api-subscription-key": os.environ["SARVAM_API_KEY"]},
                json={"text": piece, "language_code": f"{LANGUAGES[language]}-IN", "model": SARVAM_MODEL},
                timeout=60,
            )
            if r.status_code != 200:
                raise RuntimeError(f"Sarvam TTS {r.status_code}: {r.text}")
            with wave.open(io.BytesIO(base64.b64decode("".join(r.json()["audios"])))) as w:
                if out is None:
                    out = wave.open(str(out_path), "wb")
                    out.setparams(w.getparams())
                out.writeframes(w.readframes(w.getnframes()))
    finally:
        if out is not None:
            out.close()


def _gemini_tts(text, out_path):
    # No SDK retries: on a 429 (free tier: 10 voice answers a day) it otherwise retries silently for hours.
    client = genai.Client(http_options={"api_version": "v1beta", "timeout": 60_000, "retry_options": {"attempts": 1}})
    interaction = client.interactions.create(
        model=TTS_MODEL,
        input=[{"type": "user_input", "content": [{"type": "text", "text": text}]}],
        response_format={"type": "audio"},
        generation_config={"speech_config": [{"voice": "Kore"}]},
    )
    Path(out_path).write_bytes(base64.b64decode(interaction.output_audio.data))  # already WAV with header


def speak(text, out_path=OUT_WAV, play=True, language="English"):
    """Text -> speech; saves a WAV and plays it (play=False just saves it, e.g. for the web UI).

    Tries Sarvam first (when SARVAM_API_KEY is set), then Gemini (free tier: 10 answers a day).
    If both fail it raises; the web UI then reads the answer with the browser's own voice.
    """
    errors = []
    for name, tts in (("Sarvam", lambda: _sarvam_tts(text, language, out_path)), ("Gemini", lambda: _gemini_tts(text, out_path))):
        if name == "Sarvam" and not os.environ.get("SARVAM_API_KEY"):
            continue
        try:
            tts()
            break
        except Exception as e:
            errors.append(f"{name}: {e}")
    else:
        raise RuntimeError(" | ".join(errors))
    if play:
        import winsound  # terminal use on Windows only; the web app passes play=False
        winsound.PlaySound(str(out_path), winsound.SND_FILENAME)
    return out_path


def record(out_path=MIC_WAV, rate=16000):
    """Record from the default mic between two Enter presses; saves a 16 kHz mono WAV."""
    import sounddevice as sd  # needs a local mic; imported here so servers without audio libraries can still run the app
    frames = []
    input("Press Enter and ask your question...")
    with sd.InputStream(samplerate=rate, channels=1, dtype="int16", callback=lambda d, *_: frames.append(d.copy())):
        input("Recording. Press Enter to stop.")
    if not frames:
        raise RuntimeError("no audio captured; check the mic in Windows sound settings")
    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(np.concatenate(frames).tobytes())
    return out_path


def ask(audio_path, language="English", k=4):
    query, language = transcribe(audio_path, language)
    print(f"Q ({language}):", query)
    text = answer(query, retrieve(to_english(query, language), k=k), language)
    print("A:", text)
    speak(text, language=language)
    return text


if __name__ == "__main__":
    # Usage: python voice_rag.py [audio_file] [English|Hindi|Marathi|Kannada|Telugu]; no file records from the mic.
    args = sys.argv[1:]
    lang = next((a.title() for a in args if a.title() in LANGUAGES), "English")
    files = [a for a in args if a.title() not in LANGUAGES]
    ask(files[0] if files else record(), lang)
