"""Web UI: manage PDFs in the sidebar, ask questions by voice in the main area.

Run: streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from ingest import DATA_DIR, delete_document, ingest_pdf, retrieve
from voice_rag import MIC_WAV, answer, speak, to_english, transcribe

st.set_page_config(page_title="Ask your documents", page_icon=":material/mic:")

ss = st.session_state
ss.setdefault("history", [])  # one dict per answered question
ss.setdefault("mic_turn", 0)  # bumping it gives a fresh, empty mic widget
ss.setdefault("upload_turn", 0)
ss.setdefault("error", None)  # (title, detail) shown above the mic
ss.setdefault("flash", None)  # one-shot toast after a rerun
ss.setdefault("autoplay", False)

# .ux-profile.md wants 44x44px targets; Streamlit's mic button is 20px and buttons are 40px, with no setting for it.
st.html("""<style>
.st-key-mic button, .st-key-docs button { min-width: 44px; min-height: 44px; }
.st-key-mic [data-testid="stAudioInput"] button svg { width: 28px; height: 28px; }
</style>""")


def friendly(err):
    """Turn a raw exception into one line a person can act on."""
    if isinstance(err, KeyError) and "API_KEY" in str(err):
        return f"The {err.args[0]} is missing. Add it to the .env file and restart the app."
    if isinstance(err, OSError) and "connect" in str(err).lower():
        return "I couldn't reach the internet. Check your connection and try again."
    return str(err)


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


# ---- Main: voice conversation ----
st.title("Ask your documents")
st.caption("Speak in any language. I'll answer from your PDFs, in the language you used.")

for i, turn in enumerate(ss.history):
    with st.chat_message("user"):
        st.markdown(turn["question"])
        st.caption(f"Heard in {turn['language'].title()}")
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        if turn["audio"]:
            last = i == len(ss.history) - 1
            st.audio(turn["audio"], autoplay=last and ss.autoplay, alt="Spoken answer")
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
    MIC_WAV.write_bytes(recording.getvalue())
    with st.status("Working on it…", expanded=True) as status:
        try:
            st.write("Listening to your question…")
            question, language = transcribe(MIC_WAV)
            if not question:
                raise ValueError("I didn't catch anything. Check your microphone and try again.")
        except Exception as e:
            ss.error = ("I couldn't understand the recording", friendly(e))
            st.rerun()
        try:
            st.write("Searching your documents…")
            chunks = retrieve(to_english(question, language))
            if not chunks:
                raise ValueError("There are no documents yet. Add a PDF in the sidebar first.")
            st.write("Writing the answer…")
            reply = answer(question, chunks, language)
        except Exception as e:
            ss.error = ("I couldn't answer that", friendly(e))
            st.rerun()
        try:
            st.write("Recording the spoken answer…")
            audio = Path(speak(reply, play=False)).read_bytes()
        except Exception as e:
            audio = None  # keep the written answer even if the voice fails
            ss.error = ("I wrote the answer but couldn't read it aloud", friendly(e))
    ss.history.append({"question": question, "language": language, "answer": reply, "audio": audio})
    ss.autoplay = True
    st.rerun()
