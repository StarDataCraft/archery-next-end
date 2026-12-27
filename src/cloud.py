"""Accounts and permanent storage in a Postgres database.

Every query is limited to the account id that the server found for a password
or login token; ids sent by the browser are never trusted. Passwords are kept
as salted scrypt hashes, login tokens and recovery codes only as hashes.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import threading
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout

logger = logging.getLogger(__name__)

MIN_PASSWORD, MAX_PASSWORD = 8, 200
LOGIN_DAYS = 365
FAILED_LOGINS = 10  # per account and quarter of an hour
SIGN_UPS_PER_HOUR = 30
MAX_ACCOUNTS = 300
ACCOUNT_BYTES = 400 * 1024 * 1024  # photos of one account
DATABASE_BYTES = 900 * 1024 * 1024  # stop taking photos before the free gigabyte is full
MAX_PHOTO_BYTES = 600_000
KINDS = ("log", "reviews")
_ALPHABET = "ABCDEFGHJKMNPQRSTVWXYZ23456789"  # no characters that look alike

_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id uuid PRIMARY KEY,
    name text NOT NULL,
    name_key text NOT NULL UNIQUE,
    password text NOT NULL,
    recovery text NOT NULL,
    settings jsonb,
    created timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS logins (
    token text PRIMARY KEY,
    account uuid NOT NULL REFERENCES accounts ON DELETE CASCADE,
    expires timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS logins_account ON logins (account);
CREATE TABLE IF NOT EXISTS items (
    account uuid NOT NULL REFERENCES accounts ON DELETE CASCADE,
    kind text NOT NULL,
    id text NOT NULL,
    data jsonb,
    updated timestamptz NOT NULL,
    PRIMARY KEY (account, kind, id)
);
CREATE TABLE IF NOT EXISTS photos (
    account uuid NOT NULL REFERENCES accounts ON DELETE CASCADE,
    id text NOT NULL,
    image bytea NOT NULL,
    thumb bytea NOT NULL,
    PRIMARY KEY (account, id)
);
CREATE TABLE IF NOT EXISTS attempts (
    what text NOT NULL,
    at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS attempts_what ON attempts (what, at);
"""


class CloudError(RuntimeError):
    """``args[0]`` is the text key that explains the problem to the archer."""


class CloudDown(CloudError):
    """The database cannot be reached; nothing was lost, try again later."""


@dataclass(frozen=True)
class Account:
    id: str
    name: str


@dataclass(frozen=True)
class CloudConfig:
    url: str
    invite: str = ""

    def __repr__(self) -> str:  # the address contains the database password
        return "CloudConfig(...)"


def load_config(secrets_: Mapping[str, Any]) -> Optional[CloudConfig]:
    """Read the ``[database]`` section of the app secrets, if there is one."""
    section = secrets_.get("database") or {}
    url = str(section.get("url") or "").strip().strip("'\"")
    if url.startswith("psql "):  # copied together with the command line
        url = url[5:].strip().strip("'\"")
    if not url.startswith(("postgresql://", "postgres://")):
        return None
    return CloudConfig(url, str(section.get("invite") or "").strip())


# ---- secrets of the archer

_hashing = threading.Semaphore(2)  # each hash takes 32 MB


def _scrypt(password: str, salt: bytes) -> bytes:
    text = unicodedata.normalize("NFKC", password).encode("utf-8")
    with _hashing:
        return hashlib.scrypt(text, salt=salt, n=2**15, r=8, p=3, maxmem=80 * 1024 * 1024, dklen=32)


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt-15-8-3${salt.hex()}${_scrypt(password, salt).hex()}"


def _password_fits(password: str, stored: Optional[str]) -> bool:
    # An unknown name takes as long as a wrong password.
    _, salt, digest = (stored or f"x${'00' * 16}${'00' * 32}").split("$")
    same = hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)), bytes.fromhex(digest))
    return same and stored is not None


def _digest(text: str) -> str:
    """Enough for random values with 80 bits and more."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _new_recovery() -> str:
    letters = "".join(secrets.choice(_ALPHABET) for _ in range(20))
    return "-".join(letters[i:i + 5] for i in range(0, 20, 5))


def _recovery_digest(code: str) -> str:
    return _digest("".join(c for c in unicodedata.normalize("NFKC", code).upper() if c.isalnum()))


def _name_key(name: str) -> str:
    return unicodedata.normalize("NFKC", name).strip().casefold()


def _check_password(password: str, name: str = "") -> None:
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise CloudError("acc_password_short")
    simple = _name_key(password)
    if len(set(simple)) < 4 or simple in _COMMON or (name and simple == _name_key(name)):
        raise CloudError("acc_password_weak")


_COMMON = {
    "password", "password1", "passw0rd", "12345678", "123456789", "1234567890", "qwertyui", "qwerty123", "iloveyou",
    "11223344", "abcd1234", "abc12345", "1q2w3e4r", "asdfghjkl", "87654321", "archery1", "archery123",
}


class Cloud:
    def __init__(self, config: CloudConfig) -> None:
        self._config = config
        self._ready = False
        self._lock = threading.Lock()
        # No connection is kept for long: a free database goes to sleep when
        # it is idle. Statements are not prepared, which poolers cannot handle.
        self._pool = ConnectionPool(
            config.url, min_size=0, max_size=6, max_idle=60, timeout=12, open=False,
            check=ConnectionPool.check_connection,
            kwargs={"prepare_threshold": None, "connect_timeout": 10, "application_name": "next-end"},
        )

    @property
    def needs_invite(self) -> bool:
        return bool(self._config.invite)

    def close(self) -> None:
        self._pool.close()

    @contextmanager
    def _db(self) -> Iterator[psycopg.Connection]:
        """One transaction. Connection problems become ``CloudDown``."""
        try:
            with self._lock:
                if self._pool.closed:
                    self._pool.open()
                if not self._ready:
                    with self._pool.connection() as db:
                        db.execute("SELECT pg_advisory_xact_lock(814402)")  # two servers may start at once
                        db.execute(_SCHEMA)
                    self._ready = True
            with self._pool.connection() as db:
                yield db
        except (psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
            logger.warning("Database not reachable: %s", type(exc).__name__)  # the message may contain the address
            raise CloudDown("cloud_down") from None

    # ---- accounts

    def _throttle(self, db: psycopg.Connection, what: str, limit: int, minutes: int) -> None:
        since = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        count = db.execute("SELECT count(*) FROM attempts WHERE what = %s AND at > %s", (what, since)).fetchone()[0]
        if count >= limit:
            raise CloudError("acc_too_many")

    def _note_attempt(self, what: str) -> None:
        # A transaction of its own: the failed login itself is rolled back.
        with self._db() as db:
            db.execute("INSERT INTO attempts (what) VALUES (%s)", (what,))
            db.execute("DELETE FROM attempts WHERE at < now() - interval '1 day'")

    def _open_login(self, db: psycopg.Connection, account: str) -> str:
        token = secrets.token_urlsafe(32)
        db.execute(
            "INSERT INTO logins (token, account, expires) VALUES (%s, %s, now() + make_interval(days => %s))",
            (_digest(token), account, LOGIN_DAYS),
        )
        db.execute("DELETE FROM logins WHERE expires < now()")
        return token

    def sign_up(self, name: str, password: str, invite: str = "") -> Tuple[Account, str, str]:
        """Returns the account, a login token and the recovery code."""
        name = unicodedata.normalize("NFKC", name).strip()
        if not 2 <= len(name) <= 40 or not name.isprintable():
            raise CloudError("acc_name_bad")
        _check_password(password, name)
        if self._config.invite and not hmac.compare_digest(invite.strip().encode(), self._config.invite.encode()):
            self._note_attempt("sign_up")
            raise CloudError("acc_invite_wrong")
        with self._db() as db:
            self._throttle(db, "sign_up", SIGN_UPS_PER_HOUR, 60)
            if db.execute("SELECT count(*) FROM accounts").fetchone()[0] >= MAX_ACCOUNTS:
                raise CloudError("acc_full")
        hashed, recovery, account = _hash_password(password), _new_recovery(), str(uuid.uuid4())
        with self._db() as db:
            made = db.execute(
                "INSERT INTO accounts (id, name, name_key, password, recovery) VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (name_key) DO NOTHING RETURNING id",
                (account, name, _name_key(name), hashed, _recovery_digest(recovery)),
            ).fetchone()
            if made is None:
                raise CloudError("acc_name_taken")
            db.execute("INSERT INTO attempts (what) VALUES ('sign_up')")
            return Account(account, name), self._open_login(db, account), recovery

    def sign_in(self, name: str, password: str) -> Tuple[Account, str]:
        key = _name_key(name)
        what = f"login:{_digest(key)}"
        with self._db() as db:
            self._throttle(db, what, FAILED_LOGINS, 15)
            row = db.execute("SELECT id, name, password FROM accounts WHERE name_key = %s", (key,)).fetchone()
        if not _password_fits(password[:MAX_PASSWORD], row[2] if row else None):
            self._note_attempt(what)
            raise CloudError("acc_wrong")
        with self._db() as db:
            return Account(str(row[0]), row[1]), self._open_login(db, str(row[0]))

    def resume(self, token: str) -> Optional[Account]:
        """The account of a login token, which stays valid while it is used."""
        with self._db() as db:
            row = db.execute(
                "SELECT a.id, a.name, l.expires FROM logins l JOIN accounts a ON a.id = l.account "
                "WHERE l.token = %s AND l.expires > now()", (_digest(str(token)),)
            ).fetchone()
            if row is None:
                return None
            if row[2] < datetime.now(timezone.utc) + timedelta(days=LOGIN_DAYS - 7):
                db.execute("UPDATE logins SET expires = now() + make_interval(days => %s) WHERE token = %s",
                           (LOGIN_DAYS, _digest(str(token))))
            return Account(str(row[0]), row[1])

    def sign_out(self, token: str) -> None:
        with self._db() as db:
            db.execute("DELETE FROM logins WHERE token = %s", (_digest(token),))

    def _confirm(self, account: str, password: str) -> None:
        what = f"login:{account}"
        with self._db() as db:
            self._throttle(db, what, FAILED_LOGINS, 15)
            row = db.execute("SELECT password FROM accounts WHERE id = %s", (account,)).fetchone()
        if not _password_fits(password[:MAX_PASSWORD], row[0] if row else None):
            self._note_attempt(what)
            raise CloudError("acc_password_wrong")

    def change_password(self, account: str, current: str, new: str) -> str:
        """Signs out every device and returns a new login token for this one."""
        _check_password(new)
        self._confirm(account, current)
        hashed = _hash_password(new)
        with self._db() as db:
            db.execute("UPDATE accounts SET password = %s WHERE id = %s", (hashed, account))
            db.execute("DELETE FROM logins WHERE account = %s", (account,))
            return self._open_login(db, account)

    def recover(self, name: str, code: str, new: str) -> Tuple[Account, str, str]:
        """Set a new password with the recovery code, which is used up by this."""
        _check_password(new, name)
        key = _name_key(name)
        what = f"recover:{_digest(key)}"
        with self._db() as db:
            self._throttle(db, what, FAILED_LOGINS, 60)
            row = db.execute("SELECT id, name, recovery FROM accounts WHERE name_key = %s", (key,)).fetchone()
        if not hmac.compare_digest(_recovery_digest(code), row[2] if row else "0" * 64) or row is None:
            self._note_attempt(what)
            raise CloudError("acc_recovery_wrong")
        hashed, recovery, account = _hash_password(new), _new_recovery(), str(row[0])
        with self._db() as db:
            changed = db.execute(
                "UPDATE accounts SET password = %s, recovery = %s WHERE id = %s AND recovery = %s RETURNING id",
                (hashed, _recovery_digest(recovery), account, row[2]),
            ).fetchone()
            if changed is None:  # the code was used a moment ago
                raise CloudError("acc_recovery_wrong")
            db.execute("DELETE FROM logins WHERE account = %s", (account,))
            return Account(account, row[1]), self._open_login(db, account), recovery

    def renew_recovery(self, account: str, password: str) -> str:
        self._confirm(account, password)
        recovery = _new_recovery()
        with self._db() as db:
            db.execute("UPDATE accounts SET recovery = %s WHERE id = %s", (_recovery_digest(recovery), account))
        return recovery

    def delete_account(self, account: str, password: str) -> None:
        """Removes the account with everything in it."""
        self._confirm(account, password)
        with self._db() as db:
            db.execute("DELETE FROM accounts WHERE id = %s", (account,))

    # ---- training data

    def load(self, account: str) -> Dict[str, Any]:
        with self._db() as db:
            settings = db.execute("SELECT settings FROM accounts WHERE id = %s", (account,)).fetchone()
            if settings is None:
                raise CloudError("acc_wrong")
            found: Dict[str, Any] = {"settings": settings[0], "deleted": {kind: [] for kind in KINDS}}
            found.update({kind: [] for kind in KINDS})
            for kind, item_id, data in db.execute("SELECT kind, id, data FROM items WHERE account = %s", (account,)):
                if kind not in KINDS:
                    continue
                if data is None:
                    found["deleted"][kind].append(item_id)
                else:
                    found[kind].append(data)
            found["photos"] = [row[0] for row in db.execute("SELECT id FROM photos WHERE account = %s", (account,))]
        return found

    def save(
        self,
        account: str,
        *,
        put: Mapping[str, Sequence[Dict[str, Any]]],
        delete: Mapping[str, Iterable[str]],
        settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store changes all at once. A newer version from another device wins."""
        now = datetime.now(timezone.utc)
        with self._db() as db, db.cursor() as cursor:
            for kind in KINDS:
                rows = [(account, kind, item["id"], Jsonb(item), _changed_at(item, now)) for item in put.get(kind, ())]
                if rows:
                    cursor.executemany(
                        "INSERT INTO items (account, kind, id, data, updated) VALUES (%s, %s, %s, %s, %s) "
                        "ON CONFLICT (account, kind, id) DO UPDATE SET data = excluded.data, updated = excluded.updated "
                        "WHERE items.updated <= excluded.updated", rows,
                    )
                for item_id in delete.get(kind, ()):
                    # The empty row tells other devices to drop their copy.
                    cursor.execute(
                        "INSERT INTO items (account, kind, id, data, updated) VALUES (%s, %s, %s, NULL, %s) "
                        "ON CONFLICT (account, kind, id) DO UPDATE SET data = NULL, updated = excluded.updated",
                        (account, kind, item_id, now),
                    )
                    if kind == "log":
                        cursor.execute("DELETE FROM photos WHERE account = %s AND id = %s", (account, item_id))
            if settings is not None:
                cursor.execute("UPDATE accounts SET settings = %s WHERE id = %s", (Jsonb(settings), account))

    def save_photo(self, account: str, item_id: str, image: bytes, thumb: bytes) -> None:
        """Only for an end that is stored; raises ``CloudError`` when there is no room."""
        if len(image) > MAX_PHOTO_BYTES or len(thumb) > MAX_PHOTO_BYTES:
            raise CloudError("cloud_photo_large")
        with self._db() as db:
            used, whole = db.execute(
                "SELECT (SELECT coalesce(sum(octet_length(image) + octet_length(thumb)), 0) FROM photos WHERE account = %s), "
                "pg_database_size(current_database())", (account,)
            ).fetchone()
            if used + len(image) > ACCOUNT_BYTES or whole > DATABASE_BYTES:
                raise CloudError("cloud_full")
            db.execute(
                "INSERT INTO photos (account, id, image, thumb) "
                "SELECT %s, id, %s, %s FROM items WHERE account = %s AND kind = 'log' AND id = %s AND data IS NOT NULL "
                "ON CONFLICT (account, id) DO UPDATE SET image = excluded.image, thumb = excluded.thumb",
                (account, image, thumb, account, item_id),
            )

    def thumbs(self, account: str, ids: Sequence[str]) -> Dict[str, bytes]:
        if not ids:
            return {}
        with self._db() as db:
            rows = db.execute("SELECT id, thumb FROM photos WHERE account = %s AND id = ANY(%s)", (account, list(ids)))
            return {item_id: bytes(thumb) for item_id, thumb in rows}

    def photo(self, account: str, item_id: str) -> Optional[bytes]:
        with self._db() as db:
            row = db.execute("SELECT image FROM photos WHERE account = %s AND id = %s", (account, item_id)).fetchone()
        return bytes(row[0]) if row else None

    def all_photos(self, account: str) -> List[Tuple[str, bytes]]:
        with self._db() as db:
            rows = db.execute("SELECT id, image FROM photos WHERE account = %s ORDER BY id", (account,))
            return [(item_id, bytes(image)) for item_id, image in rows]


def _changed_at(item: Mapping[str, Any], now: datetime) -> datetime:
    """When an item was last edited, never in the future."""
    for name in ("updated", "saved", "ts"):
        try:
            stamp = datetime.fromisoformat(str(item.get(name)))
        except ValueError:
            continue
        return min(stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc), now)
    return now
