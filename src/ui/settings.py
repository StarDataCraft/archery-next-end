"""Archer and equipment settings."""
from __future__ import annotations

import streamlit as st

from ..coach import FOCUS_CARDS
from ..state import BOWS, NUMBER_LIMITS
from . import common
from .common import bound, names, settings, tr


def _leave_model() -> None:
    settings()["coach_mode"] = st.session_state["w_plain_mode"]


def render() -> None:
    bound(st.radio, "bow", tr("bow"), options=BOWS, format_func=names(BOWS, lambda key: tr(f"bow_{key}")), horizontal=True)
    bound(st.radio, "handedness", tr("handedness"), options=["right", "left"],
          format_func=names(["right", "left"], tr))
    low, high = NUMBER_LIMITS["shaft_mm"]
    bound(st.number_input, "shaft_mm", tr("shaft"), min_value=low, max_value=high, step=0.1, format="%.1f",
          help=tr("shaft_help"))
    if settings()["bow"] != "barebow":
        low, high = NUMBER_LIMITS["sight_cm"]
        bound(st.number_input, "sight_cm", tr("sight"), min_value=low, max_value=high, step=1, help=tr("sight_help"))
    bound(st.multiselect, "focus", tr("focus"), options=list(FOCUS_CARDS),
          format_func=names(FOCUS_CARDS, lambda key: tr(f"focus_{key}")), help=tr("focus_help"), placeholder=tr("focus_placeholder"))
    model = common.model_config()
    modes = ["ai", "book", "rules"] if model else ["book", "rules"]
    chosen = settings()["coach_mode"]
    if chosen not in modes:
        # Shown as "book" while no model is configured, but the wish is kept.
        st.radio(tr("coach_mode"), modes, format_func=names(modes, lambda key: tr(f"coach_{key}")), key="w_plain_mode",
                 on_change=_leave_model)
        st.caption(tr("coach_book_caption"))
        return
    bound(st.radio, "coach_mode", tr("coach_mode"), options=modes,
          format_func=names(modes, lambda key: tr(f"coach_{key}")))
    if chosen == "ai":
        st.caption(tr("coach_ai_caption", provider=model.provider))
    elif chosen == "book":
        st.caption(tr("coach_book_caption"))
