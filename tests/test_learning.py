import copy
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import catalog
import learning
import scan


class CatalogTests(unittest.TestCase):
    def test_repository_metadata_and_generated_navigation(self):
        curriculum, items = catalog.load()
        self.assertEqual({item["stage"] for item in items}, {"sm80", "sm90", "blackwell"})
        self.assertEqual({item["kind"] for item in items}, {"cuda", "ptx", "combination"})
        for path, expected in learning.outputs(curriculum, items, learning.times()).items():
            self.assertEqual(path.read_text(), expected)

    def test_learning_lists_share_curriculum_numbers(self):
        _, items = catalog.load()
        expected = [(f"{number:03d}", item["id"]) for number, item in enumerate(items, 1)]
        pattern = r"^- \[[ x]\] (\d+)\. .*?<!-- lesson: ([\w.]+) -->$"
        order = (catalog.ROOT / "LEARNING_ORDER.md").read_text()
        progress = (catalog.ROOT / "LEARNING.md").read_text()
        self.assertEqual(re.findall(pattern, order, re.MULTILINE), expected)
        self.assertCountEqual(re.findall(pattern, progress, re.MULTILINE), expected)

    def test_comment_filter_preserves_ptx(self):
        code = '/* cudaMalloc(x); */ asm("cp.async.commit_group;"); // cudaFree(x)'
        source = scan.COMMENTS.sub(lambda match: match[1] or " ", code)
        self.assertEqual(scan.PTX.findall(source), ["cp.async.commit_group"])
        self.assertEqual(scan.CALL.findall(source), [])


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        curriculum, items = catalog.load()
        self.items = copy.deepcopy(items[:2])
        curriculum["order"] = [item["id"] for item in self.items]
        (self.root / "curriculum.json").write_text(json.dumps(curriculum))
        for item in self.items:
            dest = self.root / item["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(catalog.ROOT / item["path"], dest)
        for module in (catalog, learning):
            patcher = patch.object(module, "ROOT", self.root)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(learning, "CACHE", self.root / "progress.json")
        patcher.start()
        self.addCleanup(patcher.stop)
        for item in self.items:
            catalog.set_learned(item, False)
        learning.write_outputs()

    def test_merge_progress_from_multiple_surfaces(self):
        first, second = self.items
        path = self.root / "LEARNING.md"
        path.write_text(path.read_text().replace("- [ ]", "- [x]", 1))
        catalog.set_learned(second, True)
        learning.progress()
        self.assertTrue(all(item["learned"] for item in catalog.load()[1]))
        self.assertEqual(set(learning.times()), {first["id"], second["id"]})
        order = self.root / "LEARNING_ORDER.md"
        self.assertIn("<details><summary>Ampere / SM80 (2 / 2)</summary>", order.read_text())
        learning.check()
        learning.reset([first["id"]])
        self.assertEqual([item["learned"] for item in catalog.load()[1]], [False, True])
        self.assertIn("<details><summary>Ampere / SM80 (1 / 2)</summary>", order.read_text())
        learning.check()

    def test_chinese_source_comments_are_allowed(self):
        path = self.root / self.items[0]["path"]
        original = path.read_text()
        path.write_text(original + "// 中文注释.\n")
        catalog.load()
        path.write_text(original + 'const char* text = "// 中文字符串";\n')
        with self.assertRaisesRegex(ValueError, "Chinese text in source"):
            catalog.load()

    def test_reset_validates_before_changing_anything(self):
        item = self.items[0]
        catalog.set_learned(item, True)
        with self.assertRaises(ValueError):
            learning.reset([item["id"], "missing"])
        self.assertTrue(catalog.load()[1][0]["learned"])


if __name__ == "__main__":
    unittest.main()
