# Architecture

Voice question in, spoken answer out, grounded in your PDFs. Five languages: English, Hindi, Marathi, Kannada, Telugu.

## Question workflow

```mermaid
flowchart TD
    U([User picks a language, then holds Space<br/>or presses the voice button]) --> REC[Record question<br/>browser mic, WebM/Ogg/MP4]
    TYPE([Or types it: press / or click the bar]) --> LANG
    REC --> STT[Speech to text<br/>Groq Whisper large-v3<br/>language forced to the picked one]
    STT -->|empty or error| ERR1[/Error: couldn't understand the recording/]
    STT --> LANG{English?}
    LANG -->|no| TR[Translate question to English<br/>Gemini]
    LANG -->|yes| RET
    TR --> RET[Search the PDFs<br/>Chroma, top 4 chunks]
    RET -->|no documents| ERR2[/Error: add a PDF first/]
    RET --> ANS[Write the answer<br/>Gemini, only from the chunks,<br/>in the user's language]
    ANS -->|error| ERR3[/Error: couldn't answer/]
    ANS --> SHOW[Show the answer card]
    SHOW -->|voice on| V1
    SHOW -->|voice off| NEXT

    subgraph VOICE [Voice: first one that works]
        V1[1. Sarvam Bulbul v3<br/>natural Indian voices]
        V2[2. Gemini TTS<br/>free tier: 10 answers a day]
        V3[3. Browser voice<br/>Microsoft Edge has all five languages]
        V1 -->|fails or no key| V2
        V2 -->|fails or 60 s timeout| V3
    end

    V1 -->|ok| PLAY[Play the answer]
    V2 -->|ok| PLAY
    V3 --> PLAY
    PLAY --> NEXT([Ready for the next question])
```

## Document workflow

```mermaid
flowchart LR
    ADD([Add a PDF in the sidebar]) --> SAVE["Save to data/"]
    SAVE --> CHUNK[Extract text per page<br/>pypdfium2, 1000-char chunks,<br/>200-char overlap]
    CHUNK -->|no text, e.g. scanned| WARN[/Warning: nothing to read, file removed/]
    CHUNK --> EMB[Embed and store<br/>Chroma in chroma_db/<br/>old chunks of that file replaced]
    DEL([Delete a PDF]) --> CONF{Confirm dialog}
    CONF -->|Delete| RM["Remove its chunks from Chroma<br/>and the file from data/"]
    CONF -->|Keep it| KEEP([Nothing changes])
```

## Pieces

| Step | Service / library | Where |
|---|---|---|
| Page and pipeline steps | Streamlit; one step per rerun, so each stage shows and can be cancelled | `app.py` (`run_step`) |
| Voice button, flow bar, answer card | Streamlit component, plain HTML/CSS/JS | `flowbar/` |
| Speech to text | Groq Whisper `whisper-large-v3` (same call as FreeFlow) | `voice_rag.transcribe` |
| Translate question to English | Gemini `gemini-3.5-flash-lite` | `voice_rag.to_english` |
| Search | Chroma, default English embedding model | `ingest.retrieve` |
| Answer | Gemini `gemini-3.5-flash-lite` | `voice_rag.answer` |
| Voice 1 | Sarvam `bulbul:v3` | `voice_rag._sarvam_tts` |
| Voice 2 | Gemini `gemini-3.8-flash-lite-tts` | `voice_rag._gemini_tts` |
| Voice 3 | Browser `speechSynthesis` | `flowbar/flowbar.mjs`; `app.browser_speech` for older answers |
| Add / delete PDFs | pypdfium2 + Chroma | `ingest.ingest_pdf`, `ingest.delete_document` |

Why the question is translated: the embedding model only understands English, so a Hindi question would match the wrong pages.
Why the language is picked, not detected: Whisper often hears spoken Hindi as Urdu.

## Keys (`.env`)

| Key | Needed for | Required |
|---|---|---|
| `GROQ_API_KEY` | Speech to text | Yes |
| `GEMINI_API_KEY` | Translation, answers, voice 2 | Yes |
| `SARVAM_API_KEY` | Voice 1 | No: without it voice starts at Gemini |

## Run

```powershell
pip install -r requirements.txt
python ingest.py                         # index the PDFs in data/ once
python -m streamlit run app.py           # web UI
node --test tests/flowbar.test.mjs       # flow bar state tests
python -m unittest tests.test_app       # pipeline tests, fake backend
python voice_rag.py question.wav Hindi   # terminal: file + language (no file = record from mic)
```
