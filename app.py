"""Web UI: manage PDFs in the sidebar, ask questions by voice in the main area.

Run: streamlit run app.py
"""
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

from ingest import DATA_DIR, delete_document, ingest_pdf, retrieve
from voice_rag import LANGUAGES, answer, speak, to_english, transcribe

st.set_page_config(page_title="Ask your documents", page_icon=":material/mic:")

ss = st.session_state
ss.setdefault("history", [])  # one dict per answered question
ss.setdefault("mic_turn", 0)  # bumping it gives a fresh, empty mic widget
ss.setdefault("upload_turn", 0)
ss.setdefault("error", None)  # (title, detail) shown above the mic
ss.setdefault("flash", None)  # one-shot toast after a rerun
ss.setdefault("autoplay", False)
ss.setdefault("tts_pool", ThreadPoolExecutor(max_workers=2))
TTS_TIMEOUT = 60

# .ux-profile.md wants 44x44px targets; Streamlit's mic button is 20px and buttons are 40px, with no setting for it.
st.html("""<style>
.st-key-mic button, .st-key-docs button, .st-key-sign_out button, [class*="st-key-say_"] button { min-width: 44px; min-height: 44px; }
.st-key-mic [data-testid="stAudioInput"] button svg { width: 28px; height: 28px; }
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
        ss.tts_pool.shutdown(wait=False, cancel_futures=True)
        ss.clear()  # drop the conversation too, so the next person starts clean
        st.rerun()


# ---- Main: voice conversation ----
st.title("Ask your documents")
st.caption("Pick your language, then ask. I'll answer from your PDFs in that language.")
language_choice = st.segmented_control("Language", list(LANGUAGES), default="English", required=True, key="language")

for i, turn in enumerate(ss.history):
    with st.chat_message("user"):
        st.markdown(plain(turn["question"]))
        st.caption(f"Asked in {turn['language']}")
    with st.chat_message("assistant"):
        st.markdown(plain(turn["answer"]))
        last = i == len(ss.history) - 1
        if turn["audio"]:
            st.audio(turn["audio"], autoplay=last and ss.autoplay, alt="Spoken answer")
        else:
            clicked = st.button("Read aloud", key=f"say_{i}", icon=":material/volume_up:")
            if clicked or (last and ss.autoplay):
                st.html(browser_speech(turn["answer"], turn["language"]), unsafe_allow_javascript=True)
            st.caption(f"{turn['voice_note']} Using your browser's voice instead. If you hear nothing, your "
                       f"browser has no {turn['language']} voice; Microsoft Edge has all five languages.")
ss.autoplay = False

if ss.error:
    title, detail = ss.error
    st.error(detail, title=title, icon=":material/error:")

recording = st.container(key="mic").audio_input(
    "Click the mic to start, click again to stop" if not ss.history else "Ask another question",
    key=f"mic_{ss.mic_turn}",
)

if recording:
    ss.error = None
    ss.mic_turn += 1  # next run shows a fresh mic, whatever happens below
    # Own file per question, so two people asking at once can't swap recordings.
    mic_wav = Path(tempfile.gettempdir()) / f"question_{uuid.uuid4().hex}.wav"
    mic_wav.write_bytes(recording.getvalue())
    with st.status("Working on it…", expanded=True) as status:
        try:
            st.write("Listening to your question…")
            question, language = transcribe(mic_wav, language_choice)
            if not question:
                raise ValueError("I didn't catch anything. Check your microphone and try again.")
        except Exception as e:
            ss.error = ("I couldn't understand the recording", friendly(e))
            st.rerun()
        finally:
            mic_wav.unlink(missing_ok=True)
        try:
            st.write("Searching your documents…")
            chunks = retrieve(to_english(question, language))
            if not chunks:
                raise ValueError("There are no documents yet. Add a PDF in the sidebar first.")
            st.write("Writing the answer…")
            reply = answer(question, chunks, language)
            st.markdown(plain(reply))  # show the text now; the voice can take a while
        except Exception as e:
            ss.error = ("I couldn't answer that", friendly(e))
            st.rerun()
        voice_note = None
        st.write("Recording the spoken answer…")
        out = Path(tempfile.gettempdir()) / f"answer_{uuid.uuid4().hex}.wav"  # own file: a late, timed-out call can't overwrite it
        job = ss.tts_pool.submit(speak, reply, out, False, language)
        try:
            # The TTS request has no timeout of its own and can stall for minutes, so cap the wait.
            job.result(timeout=TTS_TIMEOUT)
            audio = out.read_bytes()
        except TimeoutError:
            audio = None  # the browser's voice reads it instead
            voice_note = f"The voice service didn't respond within {TTS_TIMEOUT} seconds."
        except Exception as e:
            audio = None
            voice_note = friendly(e)
        finally:
            # Runs now if the job is done, or when a timed-out job finally finishes, so no WAV is left behind.
            job.add_done_callback(lambda _: out.unlink(missing_ok=True))
    ss.history.append({"question": question, "language": language, "answer": reply, "audio": audio,
                       "voice_note": voice_note})
    ss.autoplay = True
    st.rerun()
