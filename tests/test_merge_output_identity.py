"""Exercise the corpus CLI with a previous result present during discovery."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "merge_data.py"


class MergeOutputIdentityTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "source"
        self.src.mkdir()

    def run_cli(self, output):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--input", str(self.src), "--output",
             str(output), "--mode", "all"], cwd=self.root, capture_output=True, text=True,
        )

    def test_in_place_merge_consumes_only_original_shards_on_every_run(self):
        shard = self.src / "poetry.jsonl"
        item = '{"text":"山水"}\n'
        shard.write_text(item, encoding="utf-8")
        for run in range(3):
            with self.subTest(run=run):
                result = self.run_cli(self.src)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rows = (self.src / "merged.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(list(map(json.loads, rows)), [{"text": "山水"}])
                self.assertEqual(json.loads((self.src / "merge_summary.json").read_bytes())["total"], 1)
        self.assertEqual(shard.read_text(encoding="utf-8"), item)

    def test_stale_result_alone_is_not_treated_as_a_fresh_corpus(self):
        output = self.root / "alias"
        output.symlink_to(self.src, target_is_directory=True)
        data = self.src / "merged.jsonl"
        summary = self.src / "merge_summary.json"
        data.write_bytes(b'{"text":"last good result"}\n')
        summary.write_bytes(b'{"existing":true}\n')
        result = self.run_cli(output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(data.read_bytes(), b'{"text":"last good result"}\n')
        self.assertEqual(summary.read_bytes(), b'{"existing":true}\n')

    def test_different_directory_merged_named_shard_is_real_input(self):
        output = self.root / "elsewhere"
        shard = self.src / "merged.jsonl"
        shard.write_bytes(b'{"text":"source"}\n')
        result = self.run_cli(output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads((output / "merged.jsonl").read_bytes()), {"text": "source"})

    def test_output_linked_to_shard_refuses_to_modify_either_artifact(self):
        output = self.root / "elsewhere"
        output.mkdir()
        shard = self.src / "part.jsonl"
        original = b'{"text":"only copy"}\n'
        shard.write_bytes(original)
        os.link(shard, output / "merged.jsonl")
        (self.src / "other.jsonl").write_bytes(b'{"text":"other"}\n')
        summary = output / "merge_summary.json"
        summary.write_bytes(b'existing summary')
        result = self.run_cli(output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("part.jsonl", result.stdout + result.stderr)
        self.assertEqual(shard.read_bytes(), original)
        self.assertEqual((output / "merged.jsonl").read_bytes(), original)
        self.assertEqual(summary.read_bytes(), b'existing summary')


if __name__ == "__main__":
    unittest.main()
