"""Signing in, and everything about the account."""
from __future__ import annotations

import time
from typing import Any, Callable

import streamlit as st

from .. import sync
from ..cloud import MIN_PASSWORD, Cloud, CloudError
from . import common
from .common import names, tr

WAYS = ("sign_in", "sign_up", "recover")


def _finish(cloud: Cloud, account: Any, token: str, recovery: str | None = None) -> None:
    added = sync.attach(cloud, account, token)
    sync.push(cloud, now=True)
    state = st.session_state
    state["new_recovery"] = recovery
    # Shown for a while, because photos on their way may redraw the page at once.
    state["welcome"] = (account.name, added, time.monotonic() + 12)
    st.rerun()


def _attempt(action: Callable[[], None]) -> None:
    """Run a form and explain what went wrong under it."""
    try:
        with st.spinner(tr("acc_working")):
            action()
    except CloudError as exc:
        st.error(tr(exc.args[0], count=MIN_PASSWORD) if exc.args[0] == "acc_password_short" else tr(exc.args[0]))


def _name() -> str:
    return st.text_input(tr("acc_name"), max_chars=40, autocomplete="username")


def _new_password(label: str = "acc_password_new") -> str:
    return st.text_input(
        tr(label), type="password", max_chars=200, autocomplete="new-password",
        help=tr("acc_password_help", count=MIN_PASSWORD),
    )


def _password(label: str = "acc_password") -> str:
    return st.text_input(tr(label), type="password", max_chars=200, autocomplete="current-password")


def _signed_out(cloud: Cloud) -> None:
    st.markdown(tr("acc_why"))
    way = st.segmented_control(
        tr("account"), WAYS, default=WAYS[0], format_func=names(WAYS, lambda key: tr(f"acc_{key}")), key="account_way",
        label_visibility="collapsed", width="stretch",
    ) or WAYS[0]
    with st.form(f"account_{way}", border=False):
        name = _name()
        if way == "sign_in":
            password = _password()
            if st.form_submit_button(tr("acc_sign_in"), type="primary", width="stretch"):
                _attempt(lambda: _finish(cloud, *cloud.sign_in(name, password)))
        elif way == "sign_up":
            password = _new_password("acc_password")
            invite = st.text_input(tr("acc_invite"), max_chars=80) if cloud.needs_invite else ""
            if st.form_submit_button(tr("acc_sign_up"), type="primary", width="stretch"):
                _attempt(lambda: _finish(cloud, *cloud.sign_up(name, password, invite)))
            st.caption(tr("acc_sign_up_note"))
        else:
            code = st.text_input(tr("acc_recovery"), max_chars=60, autocomplete="off", placeholder="ABCDE-FGHJK-MNPQR-STVWX")
            password = _new_password()
            if st.form_submit_button(tr("acc_set_password"), type="primary", width="stretch"):
                _attempt(lambda: _finish(cloud, *cloud.recover(name, code, password)))


def _sign_out(cloud: Cloud) -> None:
    sync.push(cloud, now=True)
    if sync.unsent():
        raise CloudError("acc_unsent")
    cloud.sign_out(st.session_state["login"])
    sync.detach()
    st.rerun()


def _change_password(cloud: Cloud, current: str, new: str) -> None:
    state = st.session_state
    state["login"] = cloud.change_password(state["account"]["id"], current, new)
    state["account_notice"] = "acc_password_changed"
    st.rerun()


def _renew(cloud: Cloud, password: str) -> None:
    st.session_state["new_recovery"] = cloud.renew_recovery(st.session_state["account"]["id"], password)
    st.rerun()


def _delete(cloud: Cloud, password: str) -> None:
    cloud.delete_account(st.session_state["account"]["id"], password)
    sync.detach()
    st.session_state["account_notice"] = "acc_deleted"
    st.rerun()


def _signed_in(cloud: Cloud) -> None:
    state = st.session_state
    st.markdown(f"**{state['account']['name']}**")
    waiting, photos = sync.unsent(), len(sync.photos_wanted()) + len(state["photo_outbox"])
    if waiting:
        st.caption(tr("acc_waiting", count=waiting))
    elif photos:
        st.caption(tr("acc_photos_waiting", count=photos))
    else:
        st.caption(tr("acc_all_safe", ends=len(state["log"]), photos=len(state["cloud_photos"])))
    if st.button(tr("acc_sign_out"), width="stretch"):
        _attempt(lambda: _sign_out(cloud))
    with st.expander(tr("acc_change_password")), st.form("change_password", border=False):
        current, new = _password("acc_password_current"), _new_password()
        if st.form_submit_button(tr("acc_change_password")):
            _attempt(lambda: _change_password(cloud, current, new))
    with st.expander(tr("acc_new_recovery")), st.form("new_recovery_form", border=False):
        st.caption(tr("acc_new_recovery_note"))
        password = _password("acc_password_current")
        if st.form_submit_button(tr("acc_new_recovery")):
            _attempt(lambda: _renew(cloud, password))
    with st.expander(tr("acc_delete")), st.form("delete_account", border=False):
        st.caption(tr("acc_delete_note"))
        password = _password("acc_password_current")
        if st.form_submit_button(tr("acc_delete")):
            _attempt(lambda: _delete(cloud, password))


def menu() -> None:
    """The account button in the page header."""
    cloud, state = common.cloud(), st.session_state
    if not cloud:
        return
    account = state["account"]
    # A key of its own for each account closes the menu after signing in or out.
    with st.popover(
        tr("account") if account else tr("acc_sign_in"), icon=":material/account_circle:",
        type="secondary" if account or state["login"] else "primary", key=f"account_menu_{account['id'] if account else ''}",
    ):
        _signed_in(cloud) if account else _signed_out(cloud)


def _code_kept() -> None:
    st.session_state["new_recovery"] = None


def notices() -> None:
    """What the archer has to know about the account, above the page."""
    state = st.session_state
    name, added, until = state.get("welcome") or ("", 0, 0.0)
    if state["account"] and time.monotonic() < until:
        st.success(tr("acc_welcome", name=name) + (tr("acc_added", count=added) if added else ""))
    if state["new_recovery"]:
        with st.container(border=True):
            st.markdown(f"**{tr('acc_recovery_title')}**  \n{tr('acc_recovery_keep')}")
            st.code(state["new_recovery"], language=None)
            st.button(tr("acc_recovery_kept"), type="primary", on_click=_code_kept)
    notice = state["account_notice"]
    state["account_notice"] = None
    if notice:
        (st.warning if notice == "acc_expired" else st.success)(tr(notice))
    if state["waiting_login"] or state["cloud_problem"]:
        st.warning(tr(state["cloud_problem"] or "cloud_down"), icon=":material/cloud_off:")
