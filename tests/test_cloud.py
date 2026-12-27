"""Accounts and storage against a real Postgres (set TEST_DATABASE_URL to run)."""
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from src import cloud
from src.cloud import Cloud, CloudConfig, CloudDown, CloudError

URL = os.environ.get("TEST_DATABASE_URL", "")
PASSWORD = "correct horse 7"


def item(item_id, minutes=0, **extra):
    stamp = (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()
    return {"id": item_id, "ts": stamp, "updated": stamp, **extra}


@unittest.skipUnless(URL, "no test database")
class CloudTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cloud = Cloud(CloudConfig(URL))
        cls.addClassCleanup(cls.cloud.close)

    def setUp(self):
        with self.cloud._db() as db:
            db.execute("TRUNCATE accounts, attempts CASCADE")

    def _key(self, expected, call, *args, **options):
        with self.assertRaises(CloudError) as caught:
            call(*args, **options)
        self.assertEqual(caught.exception.args[0], expected)

    def _account(self, name="Ling"):
        return self.cloud.sign_up(name, PASSWORD)[0].id

    def test_sign_up_and_sign_in(self):
        account, token, recovery = self.cloud.sign_up(" 射手Ａ ", PASSWORD)
        self.assertEqual(account.name, "射手A")
        self.assertEqual(self.cloud.resume(token), account)
        self.assertEqual(self.cloud.sign_in("射手a", PASSWORD)[0], account)
        self._key("acc_wrong", self.cloud.sign_in, "射手a", "wrong password")
        self._key("acc_wrong", self.cloud.sign_in, "nobody", PASSWORD)
        self._key("acc_name_taken", self.cloud.sign_up, "射手a", PASSWORD)
        self.assertRegex(recovery, r"^([A-Z2-9]{5}-){3}[A-Z2-9]{5}$")

    def test_bad_names_and_passwords(self):
        for name in ("", "x", "a" * 41, "a\nb"):
            self._key("acc_name_bad", self.cloud.sign_up, name, PASSWORD)
        self._key("acc_password_short", self.cloud.sign_up, "Ling", "a1b2c3")
        for password in ("aaaaaaaaaa", "Password1", "lingling archer"):
            self._key("acc_password_weak", self.cloud.sign_up, "lingling archer", password)

    def test_nothing_readable_is_stored(self):
        _, token, recovery = self.cloud.sign_up("Ling", PASSWORD)
        with self.cloud._db() as db:
            text = str(db.execute("SELECT * FROM accounts").fetchall()) + str(db.execute("SELECT * FROM logins").fetchall())
        for secret in (PASSWORD, token, recovery, recovery.replace("-", "")):
            self.assertNotIn(secret, text)
        self.assertNotIn("postgres", repr(CloudConfig(URL)).lower())

    def test_guessing_is_stopped(self):
        self._account()
        with patch.object(cloud, "_scrypt", return_value=b"x" * 32), patch.object(cloud, "FAILED_LOGINS", 4):
            for _ in range(4):
                self._key("acc_wrong", self.cloud.sign_in, "Ling", "wrong password")
            self._key("acc_too_many", self.cloud.sign_in, "LING", PASSWORD)
            for _ in range(4):
                self._key("acc_recovery_wrong", self.cloud.recover, "Ling", "AAAAA", PASSWORD)
            self._key("acc_too_many", self.cloud.recover, "Ling", "AAAAA", PASSWORD)
        with patch.object(cloud, "SIGN_UPS_PER_HOUR", 1):
            self._key("acc_too_many", self.cloud.sign_up, "Someone", PASSWORD)
        with patch.object(cloud, "MAX_ACCOUNTS", 1):
            self._key("acc_full", self.cloud.sign_up, "Someone", PASSWORD)

    def test_forgotten_password(self):
        account, old_token, recovery = self.cloud.sign_up("Ling", PASSWORD)
        typed = recovery.lower().replace("-", " ")
        again, token, new_code = self.cloud.recover("ling", typed, "another good 1")
        self.assertEqual(again, account)
        self.assertIsNone(self.cloud.resume(old_token))
        self.assertEqual(self.cloud.resume(token), account)
        self._key("acc_wrong", self.cloud.sign_in, "Ling", PASSWORD)
        self._key("acc_recovery_wrong", self.cloud.recover, "Ling", recovery, PASSWORD)  # works once
        self.cloud.recover("Ling", new_code, PASSWORD)

    def test_changing_the_password_signs_out_other_devices(self):
        account, phone, _ = self.cloud.sign_up("Ling", PASSWORD)
        _, laptop = self.cloud.sign_in("Ling", PASSWORD)
        self._key("acc_password_wrong", self.cloud.change_password, account.id, "nope nope", "another good 1")
        token = self.cloud.change_password(account.id, PASSWORD, "another good 1")
        self.assertEqual([self.cloud.resume(t) for t in (phone, laptop, token)], [None, None, account])
        self.cloud.sign_out(token)
        self.assertIsNone(self.cloud.resume(token))

    def test_invite(self):
        closed = Cloud(CloudConfig(URL, invite="club-2027"))
        self.addCleanup(closed.close)
        self._key("acc_invite_wrong", closed.sign_up, "Ling", PASSWORD, "guess")
        closed.sign_up("Ling", PASSWORD, " club-2027 ")

    def test_data_comes_back_and_stays_apart(self):
        mine, other = self._account("mine"), self._account("other")
        self.cloud.save(mine, put={"log": [item("a", note="手往外弹")], "reviews": [item("r")]}, delete={},
                        settings={"language": "zh"})
        self.cloud.save_photo(mine, "a", b"photo", b"thumb")
        found = self.cloud.load(mine)
        self.assertEqual((found["log"][0]["note"], found["reviews"][0]["id"]), ("手往外弹", "r"))
        self.assertEqual((found["settings"], found["photos"]), ({"language": "zh"}, ["a"]))
        empty = self.cloud.load(other)
        self.assertEqual((empty["log"], empty["photos"], empty["settings"]), ([], [], None))
        self.assertIsNone(self.cloud.photo(other, "a"))
        self.assertEqual(self.cloud.thumbs(other, ["a"]), {})
        self.cloud.save(other, put={}, delete={"log": ["a"]})
        self.assertEqual(self.cloud.photo(mine, "a"), b"photo")

    def test_newer_version_wins_and_deleting_is_final(self):
        account = self._account()
        save = lambda **change: self.cloud.save(account, **{"put": {}, "delete": {}, **change})  # noqa: E731
        save(put={"log": [item("a", -5, note="new")]})
        save(put={"log": [item("a", -60, note="old copy on another phone")]})
        self.assertEqual(self.cloud.load(account)["log"][0]["note"], "new")
        self.cloud.save_photo(account, "a", b"photo", b"thumb")
        save(delete={"log": ["a"]})
        save(put={"log": [item("a", -1, note="still on another phone")]})
        found = self.cloud.load(account)
        self.assertEqual((found["log"], found["deleted"]["log"], found["photos"]), ([], ["a"], []))
        self.cloud.save_photo(account, "a", b"photo", b"thumb")  # no end, no photo
        self.assertEqual(self.cloud.load(account)["photos"], [])

    def test_photo_limits(self):
        account = self._account()
        self.cloud.save(account, put={"log": [item("a"), item("b")]}, delete={})
        self._key("cloud_photo_large", self.cloud.save_photo, account, "a", b"x" * 700_000, b"")
        with patch.object(cloud, "ACCOUNT_BYTES", 1000):
            self.cloud.save_photo(account, "a", b"x" * 900, b"t")
            self._key("cloud_full", self.cloud.save_photo, account, "b", b"x" * 900, b"t")

    def test_deleting_the_account_removes_everything(self):
        account, token, _ = self.cloud.sign_up("Ling", PASSWORD)
        self.cloud.save(account.id, put={"log": [item("a")]}, delete={})
        self.cloud.save_photo(account.id, "a", b"photo", b"thumb")
        self._key("acc_password_wrong", self.cloud.delete_account, account.id, "nope nope")
        self.cloud.delete_account(account.id, PASSWORD)
        self.assertIsNone(self.cloud.resume(token))
        with self.cloud._db() as db:
            for table in ("accounts", "logins", "items", "photos"):
                self.assertEqual(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0, table)


class ConfigTests(unittest.TestCase):
    def test_addresses(self):
        url = "postgresql://u:p@ep-x.neon.tech/db?sslmode=require"
        for text in (url, f" {url}\n", f"psql '{url}'", f'"{url}"'):
            self.assertEqual(cloud.load_config({"database": {"url": text}}).url, url)
        for wrong in ({}, {"database": {}}, {"database": {"url": "https://neon.tech"}}):
            self.assertIsNone(cloud.load_config(wrong))

    def test_unreachable_database(self):
        dead = Cloud(CloudConfig("postgresql://u:secret@127.0.0.1:9/db"))
        self.addCleanup(dead.close)
        dead._pool.timeout = 1
        with self.assertRaises(CloudDown) as caught:
            dead.resume("x")
        self.assertNotIn("secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
