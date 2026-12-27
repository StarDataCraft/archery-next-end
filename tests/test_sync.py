"""One archer, several devices and an unreliable connection."""
import base64
import io
import os
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src import state, sync
from src.cloud import Cloud, CloudConfig, CloudDown, CloudError
from src.storage import clean_log
from tests.test_insights import make_history

URL = os.environ.get("TEST_DATABASE_URL", "")
PASSWORD = "correct horse 7"


def picture(size=(900, 900)):
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (*size, 3), np.uint8)).save(buffer, "JPEG", quality=60)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def ends(count, first=0):
    log = make_history(np.random.default_rng(first), 1, count)
    for index, entry in enumerate(log):
        entry["id"] = f"{first + index:012x}"
        entry["scoring"]["scores"] = [8] * 6
    return clean_log(log)


@unittest.skipUnless(URL, "no test database")
class SyncTests(unittest.TestCase):
    def setUp(self):
        self.cloud = Cloud(CloudConfig(URL))
        self.addCleanup(self.cloud.close)
        with self.cloud._db() as db:
            db.execute("TRUNCATE accounts, attempts CASCADE")
        self.account, self.token, _ = self.cloud.sign_up("Ling", PASSWORD)

    def _device(self, log=(), sign_in=True, **found):
        """A browser that opens the app, with what it had stored."""
        session = {}
        patcher = patch.object(state.st, "session_state", session)
        patcher.start()
        self.addCleanup(patcher.stop)
        state.init_state()
        state.hydrate({"ok": True, "text": None, "log": list(log), "migrated": True, **found})
        if sign_in:
            session["added"] = sync.attach(self.cloud, self.account, self.token)
            sync.push(self.cloud)
        return session

    def _use(self, session):
        patcher = patch.object(state.st, "session_state", session)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_history_of_the_device_moves_into_the_account(self):
        phone = self._device(ends(3), text='{"settings": {"distance_m": 50}}')
        self.assertEqual((phone["added"], sync.unsent()), (3, 0))
        laptop = self._device()
        self.assertEqual([e["id"] for e in laptop["log"]], [e["id"] for e in phone["log"]])
        self.assertEqual(laptop["settings"]["distance_m"], 50)
        self.assertEqual(len(state.store_data()["log"]), 3)  # the laptop keeps a copy too

    def test_devices_add_edit_and_delete(self):
        self._device(ends(3))
        laptop = self._device()
        laptop["log"] = [*laptop["log"][1:], *ends(1, first=9)]
        laptop["log"][0] = {**laptop["log"][0], "note": "edited", "updated": "2026-12-27T10:00:00+09:00"}
        sync.push(self.cloud)
        again = self._device(ends(3))  # the phone still has its old copy
        self.assertEqual({e["id"][-1] for e in again["log"]}, {"1", "2", "9"})
        self.assertEqual(next(e for e in again["log"] if e["id"].endswith("1"))["note"], "edited")
        self.assertEqual(again["added"], 0)

    def test_an_interrupted_connection_loses_nothing(self):
        phone = self._device()
        phone["log"] = ends(2)
        with patch.object(self.cloud, "save", side_effect=CloudDown("cloud_down")):
            sync.push(self.cloud)
        self.assertEqual((phone["cloud_problem"], sync.unsent()), ("cloud_down", 2))
        sync.push(self.cloud)  # not again at once
        self.assertEqual(sync.unsent(), 2)
        phone["cloud_retry"] = 0.0
        sync.push(self.cloud)
        self.assertEqual((phone["cloud_problem"], sync.unsent()), (None, 0))

    def test_opening_the_app_without_a_connection(self):
        phone = self._device(ends(2), sign_in=False, login=self.token, owner=self.account.id)
        with patch.object(self.cloud, "resume", side_effect=CloudDown("cloud_down")):
            sync.resume(self.cloud)
        self.assertEqual((phone["account"], phone["waiting_login"], len(phone["log"])), (None, True, 2))
        phone["cloud_retry"] = 0.0
        sync.resume(self.cloud)
        sync.push(self.cloud)
        self.assertEqual((phone["account"]["name"], phone["waiting_login"]), ("Ling", False))
        self.assertEqual(len(self.cloud.load(self.account.id)["log"]), 2)

    def test_an_expired_login_keeps_the_local_history(self):
        phone = self._device(ends(2), sign_in=False, login="old token", owner=self.account.id)
        sync.resume(self.cloud)
        self.assertEqual((phone["account"], phone["login"], phone["account_notice"]), (None, "", "acc_expired"))
        self.assertEqual(len(phone["log"]), 2)

    def test_another_archer_on_the_same_device(self):
        other = self.cloud.sign_up("Mei", PASSWORD)[0]
        session = self._device(ends(2), owner=other.id)
        self.assertEqual((session["log"], session["added"]), ([], 0))
        self.assertTrue(state.store_data()["wipe"])
        self.assertEqual(self.cloud.load(self.account.id)["log"], [])

    def test_signing_out_clears_the_device_only(self):
        session = self._device(ends(2))
        sync.detach()
        data = state.store_data()
        self.assertEqual((session["log"], data["log"], data["login"], data["owner"]), ([], [], "", None))
        self.assertTrue(data["wipe"])
        self.assertEqual(len(self.cloud.load(self.account.id)["log"]), 2)

    def test_photos_go_into_the_account(self):
        phone = self._device(ends(3))
        wanted = sync.photos_wanted()
        self.assertEqual(len(wanted), 3)
        sync.keep_photo(wanted[0], picture())
        sync.take_photos(self.cloud, [
            {"id": wanted[1], "data": picture()}, {"id": wanted[2], "data": None}, {"id": "stranger", "data": picture()}, 7,
        ])
        self.assertEqual(sync.photos_wanted(), [])
        self.assertEqual(phone["cloud_photos"], {wanted[0], wanted[1]})
        stored = Image.open(io.BytesIO(self.cloud.photo(self.account.id, wanted[0])))
        thumb = Image.open(io.BytesIO(self.cloud.thumbs(self.account.id, wanted)[wanted[0]]))
        self.assertEqual((max(stored.size), max(thumb.size)), (720, 160))
        phone["log"] = [entry for entry in phone["log"] if entry["id"] != wanted[0]]
        sync.push(self.cloud)
        self.assertIsNone(self.cloud.photo(self.account.id, wanted[0]))

    def test_no_room_for_photos_still_saves_ends(self):
        phone = self._device(ends(2))
        with patch.object(self.cloud, "save_photo", side_effect=CloudError("cloud_full")):
            sync.take_photos(self.cloud, [{"id": item, "data": picture()} for item in sync.photos_wanted()])
        self.assertEqual((phone["cloud_problem"], sync.photos_wanted()), ("cloud_full", []))
        phone["log"] = [*phone["log"], *ends(1, first=9)]
        sync.push(self.cloud)
        self.assertEqual(len(self.cloud.load(self.account.id)["log"]), 3)


if __name__ == "__main__":
    unittest.main()
