"""Pack both valid documents even when a corpus contains non-object records."""
import json
import tempfile
import unittest
from pathlib import Path

from src.data.packed_dataset import DynamicPackingDataset, PackedDataset


class PackedDatasetMixedRecordsTest(unittest.TestCase):
    def test_actual_corpus_entry_points(self):
        clean = [{"text": "甲" * 24}, {"content": "乙" * 24}]
        mixed = [clean[0], None, 42, "text", ["text"], True, {}, clean[1]]

        for dataset_class, options in (
            (PackedDataset, {}),
            (DynamicPackingDataset, {"shuffle_buffer": False}),
        ):
            for extension in (".json", ".jsonl"):
                with self.subTest(dataset=dataset_class.__name__, extension=extension):
                    with tempfile.TemporaryDirectory() as tmp:
                        def read_first(
                            records,
                            name,
                            ext=extension,
                            cls=dataset_class,
                            opts=options,
                        ):
                            path = Path(tmp) / (name + ext)
                            if ext == ".json":
                                serialized = json.dumps(records, ensure_ascii=False)
                            else:
                                serialized = "\n\n".join(
                                    json.dumps(item, ensure_ascii=False) for item in records
                                ) + "\n"
                            path.write_text(serialized, encoding="utf-8")
                            return cls(path, context_length=49, **opts)[0]

                        expected, actual = read_first(clean, "clean"), read_first(mixed, "mixed")
                        for key in ("input_ids", "labels", "attention_mask"):
                            self.assertEqual(list(actual[key]), list(expected[key]))
                        ids = list(actual["input_ids"])
                        self.assertEqual(ids[:24], [ord("甲") % 30000] * 24)
                        self.assertEqual(ids[-24:], [ord("乙") % 30000] * 24)
