import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "merge_data.py"


class MergeInvalidInputTest(unittest.TestCase):
    def check_input(self, invalid):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "inputs"
            output = root / "outputs"
            source.mkdir()
            output.mkdir()
            original = {"merged.jsonl": b'{"legacy":true}\n',
                        "merge_summary.json": b'{"total":1}\n'}
            for name, data in original.items():
                (output / name).write_bytes(data)
            valid = b'{"category":"example","text":"first"}\n'
            shard = source / "sample.jsonl"
            shard.write_bytes(valid + invalid)
            command = [sys.executable, str(SCRIPT), "--input", str(source),
                       "--output", str(output), "--mode", "all"]
            failed = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0, failed.stdout)
            self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, original)
            self.assertIn("sample.jsonl:2", failed.stdout + failed.stderr)
            shard.write_bytes(valid + b'\n{"category":"example","text":"second","meta":{"text":"separate object","scores":[-0.25,1e30]}}\n')
            succeeded = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(succeeded.returncode, 0, succeeded.stderr)
            saved = (output / "merged.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual({json.loads(line)["text"] for line in saved}, {"first", "second"})
            second = next(json.loads(line) for line in saved if "second" in line)
            self.assertEqual(second["meta"]["scores"], [-0.25, 1e30])
            self.assertEqual(second["meta"]["text"], "separate object")
            self.assertEqual(json.loads((output / "merge_summary.json").read_bytes())["total"], 2)

    def test_bad_json(self):
        self.check_input(b'{"text":\n')

    def test_duplicate_keys_preserve_corpus_and_summary(self):
        # Compare decoded names: an escaped spelling must not hide a duplicate.
        for row in (br'{"text":"keep","text":"overwrite"}',
                    br'{"meta":[{"score":1,"\u0073core":0}]}'):
            with self.subTest(row=row):
                self.check_input(row + b'\n')

    def test_nonfinite_number(self):
        for value in (b"NaN", b"Infinity", b"-Infinity", b"1e400", b"-1e400"):
            with self.subTest(value=value):
                # Nested metadata can leak into the merged corpus too.
                self.check_input(b'{"text":"second","meta":{"scores":[' + value + b']}}\n')

    def test_unpaired_surrogate_keeps_previous_corpus_and_summary(self):
        for row in (br'{"text":"\ud800"}', br'{"meta":[{"\uDFFF":"bad key"}]}'):
            with self.subTest(row=row):
                self.check_input(row + b'\n')

    def test_valid_surrogate_pair_and_literal_escape_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ok.jsonl").write_bytes(
                br'{"text":"\ud83c\udf3f","literal":"\\ud800"}' + b'\n')
            output = root / "output"
            result = subprocess.run([sys.executable, str(SCRIPT), "--input", str(root),
                                     "--output", str(output), "--mode", "all"],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((output / "merged.jsonl").read_bytes()),
                             {"text": "🌿", "literal": r"\ud800"})

    def test_non_object(self):
        self.check_input(b'["text"]\n')

    def test_invalid_utf8(self):
        self.check_input(b'\xff\n')


class MergeRatioOverrideTest(unittest.TestCase):
    """A bad manual selection must not replace yesterday's corpus and summary."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.src = self.root / "input"
        self.dst = self.root / "output"
        self.src.mkdir()
        self.dst.mkdir()
        (self.src / "a.jsonl").write_text(
            '{"category":"poetry","text":"甲"}\n{"category":"prose","text":"乙"}\n',
            encoding="utf-8",
        )

    def run_cli(self, *ratios):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--input", str(self.src), "--output",
             str(self.dst), "--ratios", *ratios],
            cwd=self.root, capture_output=True, text=True,
        )

    def test_invalid_manual_selections_preserve_both_outputs(self):
        old = {"merged.jsonl": b'{"text":"original"}\n', "merge_summary.json": b'{"total":1}\n'}
        for tokens in (
            ["poetry"], ["poetry:1", "prose"], [":1"], ["poetry:"], ["poetry:1:2"],
            ["poetry:x"], ["poetry:1", "poetry:0"], ["poetry:-1"], ["poetry:0"],
            ["poetry:nan"], ["poetry:inf"], ["poetry:1e308", "prose:1e308"],
            ["poerty:1"], ["poetry:0", "poerty:1"],
        ):
            with self.subTest(tokens=tokens):
                for name, contents in old.items():
                    (self.dst / name).write_bytes(contents)
                result = self.run_cli(*tokens)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("--ratios", result.stderr)
                self.assertEqual({p.name: p.read_bytes() for p in self.dst.iterdir()}, old)

    def test_valid_weight_and_zero_exclusion_still_merge(self):
        result = self.run_cli("poetry:2", "prose:0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.dst / "merged.jsonl").read_bytes())["text"], "甲")
        self.assertEqual(json.loads((self.dst / "merge_summary.json").read_bytes())["total"], 1)

    def run_config(self, contents, *extra):
        path = self.root / "weights.yaml"
        path.write_text(contents, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--input", str(self.src), "--output",
             str(self.dst), "--config", str(path), *extra],
            cwd=self.root, capture_output=True, text=True,
        )

    def test_invalid_config_cannot_replace_existing_dataset(self):
        old = {"merged.jsonl": b'{"text":"keep"}\n', "merge_summary.json": b'{"total":1}\n'}
        for config in (
            "other_setting: 1", "default_ratios: {}", "default_ratios: {poerty: 1}",
            "default_ratios: {poetry: 0, poerty: 1}", "default_ratios: {poetry: 0}",
            "default_ratios: {poetry: -1}", "default_ratios: {poetry: true}",
            "default_ratios: {poetry: .nan}", "default_ratios: {poetry: .inf}",
            "default_ratios: []", "[]", "default_ratios: [",
            "default_ratios: {poetry: 1.0e+308, prose: 1.0e+308}",
        ):
            with self.subTest(config=config):
                for name, contents in old.items():
                    (self.dst / name).write_bytes(contents)
                result = self.run_config(config)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("--config", result.stderr)
                self.assertEqual({p.name: p.read_bytes() for p in self.dst.iterdir()}, old)

    def test_only_implicit_missing_config_can_fall_back(self):
        (self.src / "a.jsonl").write_text(
            '{"category":"classical","text":"甲"}\n' * 10, encoding="utf-8")
        command = [sys.executable, str(SCRIPT), "--input", str(self.src), "--output", str(self.dst)]
        implicit = subprocess.run(command, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(implicit.returncode, 0, implicit.stderr)
        self.assertEqual(json.loads((self.dst / "merge_summary.json").read_bytes())["total"], 4)
        # Preserve even noncanonical archived outputs byte for byte on a typo.
        original = {"merged.jsonl": b'{"archived":1}\n', "merge_summary.json": b'{ "total": 1 }'}
        for name, data in original.items():
            (self.dst / name).write_bytes(data)
        explicit = subprocess.run([*command, "--config", "missing.yaml"], cwd=self.root,
                                  capture_output=True, text=True)
        self.assertEqual(explicit.returncode, 2, explicit.stderr)
        self.assertIn("missing.yaml", explicit.stderr)
        self.assertEqual({p.name: p.read_bytes() for p in self.dst.iterdir()}, original)

    def test_valid_config_and_manual_precedence(self):
        for config, extra, expected in (
            ("default_ratios: {poetry: 2, prose: 0}", [], "甲"),
            ("invalid: ignored", ["--ratios", "prose:1"], "乙"),
        ):
            with self.subTest(config=config):
                result = self.run_config(config, *extra)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads((self.dst / "merged.jsonl").read_bytes())["text"], expected)
                self.assertEqual(json.loads((self.dst / "merge_summary.json").read_bytes())["total"], 1)


if __name__ == "__main__":
    unittest.main()
