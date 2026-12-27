"""An update under a running app must not mix old modules with new pages."""
import sys
import unittest

from streamlit.testing.v1 import AppTest

import src
from tests.test_app import APP


class UpdateTests(unittest.TestCase):
    def setUp(self):
        kept = {name: module for name, module in sys.modules.items() if name == "src" or name.startswith("src.")}
        self.addCleanup(sys.modules.update, kept)

    def test_modules_from_before_an_update_are_replaced(self):
        AppTest.from_file(APP, default_timeout=30).run()
        state = sys.modules["src.state"]
        kept = state.store_data
        self.addCleanup(setattr, state, "store_data", kept)
        self.addCleanup(setattr, src, "LOADED", src.LOADED)
        del state.store_data  # what the version before did not have
        src.LOADED = 0
        app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertIsNot(sys.modules["src.state"], state)

    def test_modules_stay_when_nothing_changed(self):
        AppTest.from_file(APP, default_timeout=30).run()
        state = sys.modules["src.state"]
        AppTest.from_file(APP, default_timeout=30).run()
        self.assertIs(sys.modules["src.state"], state)


if __name__ == "__main__":
    unittest.main()
