"""Flow bar: the voice button, the capsule at the bottom of the page and the answer card (Streamlit component)."""
from pathlib import Path

import streamlit as st

_here = Path(__file__).parent
flow_bar = st.components.v2.component(
    "flow_bar",
    html=(_here / "flowbar.html").read_text(encoding="utf-8"),
    css=(_here / "flowbar.css").read_text(encoding="utf-8"),
    js=(_here / "flowbar.mjs").read_text(encoding="utf-8"),
)
