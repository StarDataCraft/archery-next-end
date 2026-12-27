# app.py
import sys

import streamlit as st

import src

# Streamlit Cloud replaces the files under a running app. Without this, the new
# page would be combined with modules that were loaded before the update.
if not hasattr(src, "newest_file") or src.newest_file() != src.LOADED:
    for name in [name for name in sys.modules if name == "src" or name.startswith("src.")]:
        del sys.modules[name]

from src.components import browser_store
from src.state import LANGUAGES, hydrate, init_state, store_data
from src.ui import end, history, settings
from src.ui.common import bound, tr

st.set_page_config(page_title="Next End", page_icon="🎯", layout="centered")


def main() -> None:
    init_state()
    # Streamlit reserves 6rem above the page; on a phone that is an eighth of it.
    st.html("<style>.stMainBlockContainer{padding-top:3.75rem;padding-bottom:3rem}</style>")
    end.take_edits()
    store = browser_store(store_data())
    if store.loaded and not st.session_state["hydrated"]:
        hydrate(store.loaded)
        st.session_state["store_ok"] = bool(store.loaded.get("ok"))
        st.rerun()

    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.title(tr("app_title"), anchor=False, width="content")
        with st.popover(LANGUAGES[st.session_state["settings"]["language"]], icon=":material/language:"):
            bound(st.radio, "language", "Language", options=list(LANGUAGES), format_func=LANGUAGES.get,
                  label_visibility="collapsed")
    if store.failed or st.session_state.get("store_ok") is False:
        st.warning(tr("store_failed"))

    end_tab, history_tab, settings_tab = st.tabs([tr("tab_end"), tr("tab_history"), tr("tab_settings")])
    with end_tab:
        end.render()
    with history_tab:
        history.render()
    with settings_tab:
        settings.render()


main()
