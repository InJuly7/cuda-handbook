import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import catalog
import pmpp


class PmppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((catalog.ROOT / pmpp.MAP).read_text())
        _, cls.lessons = catalog.load()

    def test_full_pdf_mapping(self):
        groups, _ = pmpp.validate(self.data, self.lessons)
        pages = [page for group in groups for page in range(group["first"], group["last"] + 1)]
        self.assertEqual(pages, list(range(1, 556)))

    def test_gap_is_rejected(self):
        data = copy.deepcopy(self.data)
        data["groups"][1]["first"] += 1
        with self.assertRaisesRegex(ValueError, "gap/overlap"):
            pmpp.validate(data, self.lessons)

    def test_non_sm80_reference_is_rejected(self):
        data = copy.deepcopy(self.data)
        hopper = next(x["id"] for x in self.lessons if x["stage"] == "sm90")
        data["groups"][0]["lessons"].append(hopper)
        with self.assertRaisesRegex(ValueError, "Invalid PMPP lesson"):
            pmpp.validate(data, self.lessons)


if __name__ == "__main__":
    unittest.main()
