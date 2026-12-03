"""Voice RAG: transcribe(audio) -> retrieve(query) -> answer(query, chunks) -> speak(text).

STT follows FreeFlow (github.com/zachlatta/freeflow): Groq Whisper large-v3.
Keys: GROQ_API_KEY, GEMINI_API_KEY, read from .env or the environment.
"""
import base64
import os
import sys
import wave
import winsound
from pathlib import Path

import httpx
import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from google import genai

from ingest import retrieve

load_dotenv(Path(__file__).parent / ".env")  # real env vars still win over .env

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
STT_MODEL = "whisper-large-v3"
ANSWER_MODEL = "gemini-3.5-flash-lite"
TTS_MODEL = "gemini-3.8-flash-lite-tts"
OUT_WAV = Path(__file__).parent / "answer.wav"
MIC_WAV = Path(__file__).parent / "question.wav"


def transcribe(audio_path):
    """Speech -> (text, language) with Groq Whisper, the same call FreeFlow makes. Language is auto-detected."""
    path = Path(audio_path)
    with path.open("rb") as f:
        r = httpx.post(
            GROQ_STT_URL,
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            data={"model": STT_MODEL, "response_format": "verbose_json"},  # verbose_json adds "language"
            files={"file": (path.name, f)},  # Groq accepts wav/mp3/m4a/ogg/webm/flac, max 25 MB on free tier
            timeout=60,
        )
    if r.status_code != 200:
        raise RuntimeError(f"Groq STT {r.status_code}: {r.text}")
    body = r.json()
    return body["text"].strip(), body.get("language", "english")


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


def speak(text, out_path=OUT_WAV, play=True):
    """Text -> speech with Gemini TTS; saves a WAV and plays it (play=False just saves it, e.g. for the web UI)."""
    client = genai.Client(http_options={"api_version": "v1beta"})
    interaction = client.interactions.create(
        model=TTS_MODEL,
        input=[{"type": "user_input", "content": [{"type": "text", "text": text}]}],
        response_format={"type": "audio"},
        generation_config={"speech_config": [{"voice": "Kore"}]},
    )
    Path(out_path).write_bytes(base64.b64decode(interaction.output_audio.data))  # already WAV with header
    if play:
        winsound.PlaySound(str(out_path), winsound.SND_FILENAME)
    return out_path


def record(out_path=MIC_WAV, rate=16000):
    """Record from the default mic between two Enter presses; saves a 16 kHz mono WAV."""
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


def ask(audio_path, k=4):
    query, language = transcribe(audio_path)
    print(f"Q ({language}):", query)
    text = answer(query, retrieve(to_english(query, language), k=k), language)
    print("A:", text)
    speak(text)
    return text


if __name__ == "__main__":
    # A file path still works; with no argument, record from the mic.
    ask(sys.argv[1] if len(sys.argv) > 1 else record())
