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
            self.assertIn("sample.jsonl:2", failed.stdout + failed.stderr)
            self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, original)
            shard.write_bytes(valid + b'\n{"category":"example","text":"second","meta":{"scores":[-0.25,1e30]}}\n')
            succeeded = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(succeeded.returncode, 0, succeeded.stderr)
            saved = (output / "merged.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual({json.loads(line)["text"] for line in saved}, {"first", "second"})
            second = next(json.loads(line) for line in saved if "second" in line)
            self.assertEqual(second["meta"]["scores"], [-0.25, 1e30])
            self.assertEqual(json.loads((output / "merge_summary.json").read_bytes())["total"], 2)

    def test_bad_json(self):
        self.check_input(b'{"text":\n')

    def test_nonfinite_number(self):
        for value in (b"NaN", b"Infinity", b"-Infinity", b"1e400", b"-1e400"):
            with self.subTest(value=value):
                # Nested metadata can leak into the merged corpus too.
                self.check_input(b'{"text":"second","meta":{"scores":[' + value + b']}}\n')

    def test_non_object(self):
        self.check_input(b'["text"]\n')

    def test_invalid_utf8(self):
        self.check_input(b'\xff\n')


if __name__ == "__main__":
    unittest.main()
