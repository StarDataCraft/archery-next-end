"""Keeps the signed-in archer's history the same here and in the account.

The browser copy stays as a cache and as a safety net: what could not be sent
is still there next time and is sent then. This module only touches the
session state; ``cloud`` does the talking to the database.
"""
from __future__ import annotations

import base64
import binascii
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import streamlit as st

from .cloud import KINDS, Account, Cloud, CloudDown, CloudError
from .photo import PhotoError, history_copies
from .state import blank_end, clean_settings
from .storage import clean_log, clean_reviews, merge_logs, new_id

logger = logging.getLogger(__name__)
RETRY_S = 20
PHOTOS_AT_ONCE = 4  # asked of the browser at one time
SEND_S = 6.0  # the photos of a whole session are sent in one go, unless the connection is slow
_CLEAN = {"log": clean_log, "reviews": clean_reviews}


def _moment(item: Dict[str, Any]) -> float:
    for name in ("updated", "saved", "ts"):
        try:
            return datetime.fromisoformat(str(item.get(name))).timestamp()
        except ValueError:
            continue
    return 0.0


def _in_order(kind: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return merge_logs(items, [])[0] if kind == "log" else clean_reviews(items)


def _forget_history() -> None:
    """Empty this session and tell the browser to do the same."""
    st.session_state.update(
        log=[], reviews=[], stored_log={}, stored_reviews={}, seen_log=set(), seen_reviews=set(), skipped=[],
        draft=None, last_backup=None, batch=None, batch_saved=[], open_session=None, end=blank_end(), wipe=new_id(), thumbs={}, open_end=None, photo_outbox={},
    )


def attach(cloud: Cloud, account: Account, token: str) -> int:
    """Join this device with the account; returns how many ends it added."""
    state = st.session_state
    remote = cloud.load(account.id)
    if state["owner"] not in (None, account.id):
        _forget_history()  # another archer used this device: their ends are in their own account
    added = 0
    known: Dict[str, Dict[str, Any]] = {}
    for kind in KINDS:
        known[kind] = {item["id"]: item for item in _CLEAN[kind](remote[kind])}
        merged = dict(known[kind])
        gone = set(remote["deleted"][kind])
        for item in state[kind]:
            theirs = merged.get(item["id"])
            if theirs is None and item["id"] not in gone:
                merged[item["id"]] = item
                added += kind == "log"
            elif theirs is not None and _moment(item) > _moment(theirs):
                merged[item["id"]] = item
        state[kind] = _in_order(kind, list(merged.values()))
    if remote["settings"]:
        state["settings"] = clean_settings(remote["settings"])
    state.update(
        account={"id": account.id, "name": account.name}, login=token, owner=account.id, cloud_known=known,
        cloud_photos=set(remote["photos"]), cloud_settings=remote["settings"], cloud_problem=None, cloud_retry=0.0,
        photos_missing=set(), waiting_login=False,
    )
    return added


def detach() -> None:
    """Sign out on this device; the history stays in the account only."""
    _forget_history()
    st.session_state.update(
        account=None, login="", owner=None, cloud_known={kind: {} for kind in KINDS}, cloud_photos=set(),
        cloud_settings=None, cloud_problem=None,
    )


def resume(cloud: Cloud) -> None:
    """Sign in with the token this browser kept. Leaves local data alone on failure."""
    state = st.session_state
    if state["account"] or not state["login"] or time.monotonic() < state["cloud_retry"]:
        return
    try:
        account = cloud.resume(state["login"])
        if account:
            attach(cloud, account, state["login"])
        else:
            state.update(login="", waiting_login=False, account_notice="acc_expired")
    except CloudDown:
        state.update(waiting_login=True, cloud_retry=time.monotonic() + RETRY_S)


def unsent() -> int:
    """Changes that are not in the account yet."""
    state = st.session_state
    if not state["account"]:
        return 0
    put, delete = _changes()
    return sum(map(len, put.values())) + sum(map(len, delete.values()))


def _changes() -> tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[str]]]:
    state = st.session_state
    put, delete = {}, {}
    for kind in KINDS:
        known, ids = state["cloud_known"][kind], {item["id"] for item in state[kind]}
        put[kind] = [item for item in state[kind] if known.get(item["id"]) != item]
        delete[kind] = [item_id for item_id in known if item_id not in ids]
    return put, delete


def push(cloud: Cloud, *, now: bool = False) -> None:
    """Send what changed. A failure is shown and tried again a little later."""
    state = st.session_state
    if not state["account"] or (not now and time.monotonic() < state["cloud_retry"]):
        return
    account = state["account"]["id"]
    put, delete = _changes()
    end_at = time.monotonic() + SEND_S
    settings = dict(state["settings"]) if state["settings"] != state["cloud_settings"] else None
    try:
        if any(put.values()) or any(delete.values()) or settings is not None:
            cloud.save(account, put=put, delete=delete, settings=settings)
            for kind in KINDS:
                state["cloud_known"][kind] = {item["id"]: item for item in state[kind]}
            if settings is not None:
                state["cloud_settings"] = settings
            state["cloud_photos"] -= set(delete["log"])
        for item_id, copies in list(state["photo_outbox"].items()):
            if time.monotonic() > end_at:
                break
            _send_photo(cloud, account, item_id, copies)
        if state["cloud_problem"] != "cloud_full":
            state["cloud_problem"] = None
    except CloudDown as exc:
        state.update(cloud_problem=exc.args[0], cloud_retry=time.monotonic() + RETRY_S)
    except CloudError as exc:
        state["cloud_problem"] = exc.args[0]


def _send_photo(cloud: Cloud, account: str, item_id: str, copies: tuple[bytes, bytes]) -> None:
    state = st.session_state
    try:
        cloud.save_photo(account, item_id, *copies)
        state["cloud_photos"].add(item_id)
    except CloudDown:
        raise
    except CloudError as exc:
        state["photos_missing"].add(item_id)
        if exc.args[0] == "cloud_full":
            state["cloud_problem"] = "cloud_full"
    state["photo_outbox"].pop(item_id, None)


def photos_wanted() -> List[str]:
    """Photos of stored ends that only this browser may have."""
    state = st.session_state
    if not state["account"] or state["cloud_problem"]:
        return []
    stored = state["cloud_known"]["log"]
    have = state["cloud_photos"] | state["photos_missing"] | set(state["photo_outbox"])
    return [entry["id"] for entry in reversed(state["log"]) if entry["id"] in stored and entry["id"] not in have]


def take_photos(cloud: Cloud, sent: Any) -> None:
    """Photos the browser found for ``photos_wanted``."""
    state = st.session_state
    wanted = set(photos_wanted())
    for item in sent if isinstance(sent, list) else []:
        item_id = item.get("id") if isinstance(item, dict) else None
        if item_id not in wanted:
            continue
        copies = None
        if item.get("data"):
            try:
                copies = history_copies(base64.b64decode(str(item["data"]).partition(",")[2], validate=True))
            except (PhotoError, binascii.Error):
                pass
        if copies:
            state["photo_outbox"][item_id] = copies
        else:
            state["photos_missing"].add(item_id)
    push(cloud)


def keep_photo(item_id: str, data_url: Optional[str]) -> None:
    """Remember the photo of the end being saved until it is in the account."""
    state = st.session_state
    if not state["account"] or not data_url or item_id in state["cloud_photos"]:
        return
    try:
        state["photo_outbox"][item_id] = history_copies(base64.b64decode(data_url.partition(",")[2]))
    except (PhotoError, binascii.Error):
        logger.warning("Photo of an end could not be kept")
