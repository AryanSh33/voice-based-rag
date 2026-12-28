"""Web UI: manage PDFs in the sidebar, ask questions by voice in the main area.

Run: streamlit run app.py
"""
import base64
import hmac
import json
import os
import re
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import streamlit as st

from flowbar import flow_bar
from ingest import DATA_DIR, delete_document, ingest_pdf, retrieve
from voice_rag import LANGUAGES, answer, speak, to_english, transcribe

st.set_page_config(page_title="Ask your documents", page_icon=":material/mic:")

ss = st.session_state
ss.setdefault("history", [])  # one dict per answered question
ss.setdefault("job", None)  # the question being worked on; each rerun does one step of it
ss.setdefault("reply", None)  # what the flow bar should show for the last question
ss.setdefault("upload_turn", 0)
ss.setdefault("flash", None)  # one-shot toast after a rerun
ss.setdefault("pool", ThreadPoolExecutor(max_workers=8))  # room for calls that stall after a cancel
TTS_TIMEOUT = 60

# .ux-profile.md wants 44x44px targets; Streamlit's buttons are 40px, with no setting for it.
st.html("""<style>
.st-key-language button, .st-key-docs button, .st-key-sign_out button, [class*="st-key-say_"] button { min-width: 44px; min-height: 44px; }
/* The theme fades captions to about 3.5:1 on grey; AA needs 4.5:1. */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #505050; opacity: 1; }
.st-key-language button[aria-checked="true"] { background: #141414 !important; }
.st-key-language button[aria-checked="true"] * { color: #fff; }
</style>""")


MAX_FAILURES, LOCKOUT_SECONDS = 5, 300


@st.cache_resource
def sign_in_failures():
    """One counter for the whole server, so opening more browser tabs doesn't give more guesses."""
    return {"count": 0, "locked_until": 0.0, "lock": threading.Lock()}


def sign_in_page():
    """Centered sign-in card. Credentials come from APP_USERNAME / APP_PASSWORD in .env."""
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.title("Sign in")
        st.caption("Sign in to ask questions about your documents.")
        user, pw = os.environ.get("APP_USERNAME"), os.environ.get("APP_PASSWORD")
        if not user or not pw:
            # Fail closed: no credentials configured means nobody gets in.
            st.error("Add APP_USERNAME and APP_PASSWORD to the .env file, then restart the app.",
                     title="Sign-in isn't set up yet")
            return
        with st.form("sign_in"):
            name = st.text_input("Username", autocomplete="username")
            secret = st.text_input("Password", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
        if submitted:
            fails = sign_in_failures()
            with fails["lock"]:
                wait = fails["locked_until"] - time.time()
                # compare_digest keeps the check constant-time, so timing doesn't leak how much matched.
                ok = hmac.compare_digest(name.strip().encode(), user.encode()) & hmac.compare_digest(secret.encode(), pw.encode())
                if wait <= 0 and ok:
                    fails["count"] = 0
                elif wait <= 0:
                    fails["count"] += 1
                    if fails["count"] >= MAX_FAILURES:
                        # shortcut: anyone who can reach the app can lock you out for 5 minutes; fine while it's localhost-only
                        fails["count"], fails["locked_until"] = 0, time.time() + LOCKOUT_SECONDS
                        wait = LOCKOUT_SECONDS
            if wait > 0:
                st.error(f"Too many wrong tries. Wait {int(wait // 60) + 1} min, then sign in again.",
                         title="Sign-in is paused", icon=":material/lock_clock:")
                return
            if ok:
                ss.signed_in = True
                st.rerun()
            time.sleep(1)
            st.error("That username or password doesn't match. Check them and try again.", icon=":material/error:")


ss.setdefault("signed_in", False)
if not ss.signed_in:
    sign_in_page()
    st.stop()



def friendly(err):
    """Turn a raw exception into one line a person can act on."""
    if isinstance(err, KeyError) and "API_KEY" in str(err):
        return f"The {err.args[0]} is missing. Add it to the .env file and restart the app."
    if "429" in str(err) or "rate limit" in str(err).lower():
        return ("The voice service's quota is used up for now (Gemini's free voice allows 10 answers a day)."
                " It resets daily, or you can upgrade at ai.dev/rate-limit.")
    if "UNAVAILABLE" in str(err):
        return "Gemini is too busy right now. This usually passes quickly, so try again in a moment."
    if isinstance(err, OSError) and "connect" in str(err).lower():
        return "I couldn't reach the internet. Check your connection and try again."
    return str(err)


def plain(text):
    """Escape markdown so model text shows literally. A PDF could steer the model into writing an image link that
    the browser would load on its own, sending the conversation to someone else's server."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!<>|~$:])", r"\\\1", text)


def browser_speech(text, language):
    """HTML that reads text aloud with the browser's own voice (free, no quota), used when Gemini's voice fails."""
    lang = f"{LANGUAGES[language]}-IN"
    # json.dumps makes a safe JS string; escaping "<" stops the answer text from closing the <script> tag.
    js_text = json.dumps(text).replace("<", "\\u003c")
    return f"""<script>
(() => {{
  const synth = window.speechSynthesis, text = {js_text}, lang = "{lang}";
  if (!synth) return;
  const say = () => {{
    const voices = synth.getVoices(), code = lang.slice(0, 2);
    const voice = voices.find(v => v.lang.replace("_", "-") === lang) || voices.find(v => v.lang.startsWith(code));
    const u = new SpeechSynthesisUtterance(text);
    u.lang = lang;
    if (voice) u.voice = voice;
    synth.cancel();
    synth.speak(u);
  }};
  synth.getVoices().length ? say() : synth.addEventListener("voiceschanged", say, {{ once: true }});
}})();
// {uuid.uuid4().hex} (new content each time, so the browser runs it again)
</script>"""


if ss.flash:
    st.toast(ss.flash, icon=":material/check_circle:")
    ss.flash = None


@st.dialog("Delete this document?", icon=":material/delete:")
def confirm_delete(name):
    st.markdown(f"**{name}** will be removed from your documents and from search. You can't undo this.")
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Keep it"):
            st.rerun()
        if st.button("Delete", type="primary", icon=":material/delete:"):
            try:
                delete_document(name)
            except Exception as e:
                st.error(friendly(e), title="I couldn't delete that document")
            else:
                ss.flash = f"Deleted {name}"
                st.rerun()


# ---- Sidebar: documents ----
with st.sidebar:
    st.header("Documents")
    docs = sorted(DATA_DIR.glob("*.pdf"))
    docs_box = st.container(key="docs")
    with docs_box.container(border=True):
        if not docs:
            st.caption("No documents yet. Add a PDF below to start asking questions.")
        for p in docs:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f":material/description: {p.name}", width="stretch")
                if st.button("Delete", key=f"del_{p.name}", type="tertiary", icon=":material/delete:",
                             disabled=bool(ss.job),  # the reruns between steps would close the confirm dialog
                             help=f"Delete {p.name}"):
                    confirm_delete(p.name)

    uploaded = docs_box.file_uploader("Add a document (PDF)", type="pdf", key=f"upload_{ss.upload_turn}")
    if uploaded:
        dest = DATA_DIR / Path(uploaded.name).name  # .name strips any path parts from the browser
        try:
            with st.spinner(f"Reading {dest.name}…"):
                DATA_DIR.mkdir(exist_ok=True)
                dest.write_bytes(uploaded.getvalue())
                chunks = ingest_pdf(dest)
        except Exception as e:
            dest.unlink(missing_ok=True)
            st.error(friendly(e), title=f"I couldn't add {dest.name}")
        else:
            if chunks == 0:
                delete_document(dest.name)
                st.warning("This PDF has no readable text, it may be a scanned image. Try a text-based PDF.",
                           title=f"Nothing to read in {dest.name}")
            else:
                ss.flash = f"Added {dest.name}"
                ss.upload_turn += 1
                st.rerun()

    st.divider()
    if st.button("Sign out", icon=":material/logout:", key="sign_out"):
        ss.pool.shutdown(wait=False, cancel_futures=True)
        ss.clear()  # drop the conversation too, so the next person starts clean
        st.rerun()


# ---- Main: voice conversation ----
MAX_QUESTION, MAX_AUDIO = 500, 10 * 1024 * 1024
# shortcut: counted per sign-in, so signing in again gives 5 more; count per server and day to really cap API costs
QUESTION_LIMIT = 5
LIMIT_REACHED = {"title": f"You've used all {QUESTION_LIMIT} questions", "detail": "Sign out and sign in again to ask more.",
                 "works": "You can open your past answers on this page and play them again."}
AUDIO_SUFFIX = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a"}  # what browsers record; Groq reads the suffix
STAGES = {"transcribe": "Transcribing", "search": "Searching your documents", "answer": "Writing the answer"}


def on_ask():
    """The flow bar sent a recording or a typed question. Replaces whatever was running."""
    req = ss.flow.ask
    if not isinstance(req, dict):
        return
    question = str(req.get("question") or "").strip()[:MAX_QUESTION]
    ss.job = {"id": str(req.get("id"))[:40], "language": ss.language, "voice": bool(req.get("voice")),
              "question": question, "audio": req.get("audio"), "mime": str(req.get("mime")),
              "step": "search" if question else "transcribe"}
    ss.reply = None


def on_cancel():
    ss.job = None


def fail(job, title, detail, retry=False, works=None):
    ss.reply = {"id": job["id"], "question": job["question"],
                "error": {"title": title, "detail": detail, "retry": retry, "works": works}}
    ss.job = None


def hear(job):
    """Recording -> text."""
    audio = base64.b64decode(str(job["audio"] or ""), validate=True)
    if len(audio) > MAX_AUDIO:
        raise ValueError("That recording is too long. Try a shorter question.")
    suffix = AUDIO_SUFFIX.get(job["mime"].split(";")[0])
    if not suffix:
        raise ValueError("Your browser recorded in a format I can't read. Try Chrome, Edge, Firefox or Safari.")
    if len(audio) < 1024:
        return ""
    # Own file per question, so two people asking at once can't swap recordings.
    path = Path(tempfile.gettempdir()) / f"question_{uuid.uuid4().hex}{suffix}"
    try:
        path.write_bytes(audio)
        return transcribe(path, job["language"])[0]
    finally:
        path.unlink(missing_ok=True)


def spoken_wav(text, language):
    """Text -> WAV bytes."""
    path = Path(tempfile.gettempdir()) / f"answer_{uuid.uuid4().hex}.wav"  # own file: a late, timed-out call can't overwrite it
    try:
        speak(text, path, False, language)
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


def once(job, fn, *args, timeout=None):
    """Run fn in the background and wait. If the page reruns mid-step (say, a new language is picked), the step
    starts over but waits for the call already running, so no API is paid for twice."""
    if not job.get("call"):
        job["call"] = ss.pool.submit(fn, *args)
    return job["call"].result(timeout=timeout)


def run_step(job):
    """Do one step, then rerun: the bar shows each stage, and a cancel or a new question lands between steps.
    A cancelled run can't write its late result, because Streamlit stops a replaced run at its next session access."""
    if job["step"] in ("transcribe", "search") and len(ss.history) >= QUESTION_LIMIT:
        return fail(job, **LIMIT_REACHED)
    if job["step"] == "transcribe":
        try:
            question = once(job, hear, job)
        except Exception as e:
            return fail(job, "I couldn't transcribe that", friendly(e))
        if question:
            ss.job = {**job, "question": question, "audio": None, "step": "search", "call": None}
        else:
            ss.reply, ss.job = {"id": job["id"], "hint": "Didn't catch that"}, None
    elif job["step"] == "search":
        try:
            chunks = once(job, lambda: retrieve(to_english(job["question"], job["language"])))
        except Exception as e:
            return fail(job, "I couldn't search your documents", friendly(e), retry=True)
        if not chunks:
            return fail(job, "There are no documents yet", "Open the sidebar and add a PDF, then ask again.", retry=True,
                        works="Adding a PDF takes a few seconds.")
        ss.job = {**job, "chunks": chunks, "step": "answer", "call": None}
    elif job["step"] == "answer":
        try:
            reply = once(job, answer, job["question"], job["chunks"], job["language"])
            if not reply:
                raise ValueError("The answer came back empty. Try again, or ask it another way.")
        except Exception as e:
            return fail(job, "I couldn't answer that", friendly(e), retry=True)
        pages = {}
        for c in job["chunks"]:
            pages.setdefault(c["source"], set()).add(c["page"])
        source = "; ".join(f"{name}, p. {', '.join(map(str, sorted(p)))}" for name, p in pages.items())
        if not any(t["id"] == job["id"] for t in ss.history):  # this step can run twice, see once()
            ss.history.append({"id": job["id"], "question": job["question"], "language": job["language"], "answer": reply,
                               "source": f"Looked in {source}", "audio": None})
        ss.reply = {"id": job["id"], "question": job["question"], "result": {
            "answer": reply, "language": job["language"], "lang": f"{LANGUAGES[job['language']]}-IN",
            "source": f"Looked in {source}", "voice": "pending" if job["voice"] else "off"}}
        ss.job = {**job, "step": "voice", "call": None} if job["voice"] else None
    else:
        result = ss.reply["result"]
        audio = note = None
        try:
            # The TTS request has no timeout of its own and can stall for minutes, so cap the wait.
            audio = once(job, spoken_wav, result["answer"], job["language"], timeout=TTS_TIMEOUT)
        except TimeoutError:
            note = f"The voice service didn't respond within {TTS_TIMEOUT} seconds."
        except Exception as e:
            note = friendly(e)
        next(t for t in ss.history if t["id"] == job["id"])["audio"] = audio
        ss.reply = {**ss.reply, "result": {
            **result, "voice": "audio" if audio else "browser", "audio": base64.b64encode(audio).decode() if audio else None,
            "note": note and f"{note} Using your browser's voice instead."}}
        ss.job = None


st.title("Ask your documents")
st.caption("Pick your language, then ask. I'll answer from your PDFs in that language.")
st.segmented_control("Language", list(LANGUAGES), default="English", required=True, key="language")

job = ss.job
stage = STAGES.get(job["step"]) if job else None
flow_bar(
    key="flow",
    data={**({"id": job["id"], "question": job["question"], "stage": stage} if stage else ss.reply or {}),
          "starters": bool(docs) and not ss.history,
          "limit": LIMIT_REACHED if len(ss.history) >= QUESTION_LIMIT else None},
    on_ask_change=on_ask,
    on_cancel_change=on_cancel,
)

if ss.history:
    st.subheader("Your questions")
    st.caption(f"{QUESTION_LIMIT - len(ss.history)} of {QUESTION_LIMIT} questions left")
for i, turn in reversed(list(enumerate(ss.history))):
    with st.expander(plain(turn["question"]), key=f"turn_{turn['id']}"):
        st.markdown(plain(turn["answer"]))
        if turn["audio"]:
            st.audio(turn["audio"], alt="Spoken answer")
        elif st.button("Read aloud", key=f"say_{i}", icon=":material/volume_up:"):
            st.html(browser_speech(turn["answer"], turn["language"]), unsafe_allow_javascript=True)
            st.caption(f"If you hear nothing, your browser has no {turn['language']} voice; "
                       "Microsoft Edge has all five languages.")
        st.caption(plain(f"Asked in {turn['language']}. {turn['source']}"))

if job:
    run_step(job)
    st.rerun()
