import re
import unittest
from pathlib import Path
from string import Formatter

from src.i18n import TEXT, t

SOURCE = Path(__file__).parent.parent


def fields(text):
    return {name for _, name, _, _ in Formatter().parse(text) if name}


class TranslationTests(unittest.TestCase):
    def test_every_text_has_three_languages_with_the_same_fields(self):
        for key, entry in TEXT.items():
            with self.subTest(key=key):
                self.assertEqual(set(entry), {"ja", "en", "zh"})
                self.assertTrue(all(entry.values()))
                self.assertEqual(fields(entry["ja"]), fields(entry["en"]))
                self.assertEqual(fields(entry["ja"]), fields(entry["zh"]))

    def test_every_key_used_in_the_pages_exists(self):
        code = "\n".join(path.read_text("utf-8") for path in [SOURCE / "app.py", *(SOURCE / "src/ui").glob("*.py")])
        for key in set(re.findall(r'\btr\("(\w+)"', code)):
            self.assertIn(key, TEXT)

    def test_fallback_and_formatting(self):
        self.assertEqual(t("found_shafts", "xx", count=5), TEXT["found_shafts"]["en"].format(count=5))


if __name__ == "__main__":
    unittest.main()
