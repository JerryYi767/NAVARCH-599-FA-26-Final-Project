import copy
import gzip
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rotation_project import data
from tests.test_protocol import protocol_config


class DatasetIntegrityTests(unittest.TestCase):
    def test_idx_reads_big_endian_header_and_exact_pixel_bytes(self):
        pixels = np.arange(2 * 28 * 28, dtype=np.uint8).reshape(2, 1, 28, 28)
        payload = struct.pack(">IIII", 2051, 2, 28, 28) + pixels.tobytes()
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "images.gz"
            file.write_bytes(gzip.compress(payload))
            actual = data._read_idx(file, image=True, expected_count=2)
            np.testing.assert_array_equal(actual, pixels)

    def test_malformed_idx_is_rejected(self):
        pixels = bytes(28 * 28)
        cases = [
            (struct.pack(">IIII", 2049, 1, 28, 28) + pixels, True, 1),
            (struct.pack(">IIII", 2051, 2, 28, 28) + pixels, True, 1),
            (struct.pack(">IIII", 2051, 1, 27, 28) + pixels, True, 1),
            (struct.pack(">IIII", 2051, 1, 28, 28) + pixels[:-1], True, 1),
            (struct.pack(">IIII", 2051, 1, 28, 28) + pixels + b"x", True, 1),
            (b"short", True, 1),
            (struct.pack(">II", 2049, 1) + bytes([10]), False, 1),
        ]
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "malformed.gz"
            for index, (payload, image, count) in enumerate(cases):
                with self.subTest(case=index):
                    file.write_bytes(gzip.compress(payload))
                    with self.assertRaises(ValueError):
                        data._read_idx(file, image=image, expected_count=count)

    def test_normalization_has_fixed_endpoints_without_modifying_pixels(self):
        raw = torch.tensor([0, 255], dtype=torch.uint8)
        actual = data.normalize_images(raw)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, torch.tensor([-1.0, 1.0])))
        self.assertTrue(torch.equal(raw, torch.tensor([0, 255], dtype=torch.uint8)))
        with self.assertRaises(ValueError):
            data.normalize_images(actual)

    def test_corrupt_cached_dataset_is_not_silently_downloaded_over(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            raw.mkdir()
            filename = next(iter(data.FASHION_FILES))
            cached = raw / filename
            cached.write_bytes(b"corrupt cached dataset")
            with patch.object(data.urllib.request, "urlopen") as network:
                with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                    data.download_fashion(directory)
                network.assert_not_called()
            self.assertEqual(cached.read_bytes(), b"corrupt cached dataset")


class SplitPersistenceTests(unittest.TestCase):
    def test_prepare_reuses_identical_manifest_and_refuses_protocol_mismatch(self):
        cfg = protocol_config()
        labels = torch.arange(10).repeat_interleave(6000)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(data, "load_raw", return_value=(None, labels)):
                original = data.prepare_splits("unused", directory, cfg, download=False)
                path = Path(directory) / "splits.json"
                original_bytes = path.read_bytes()
                again = data.prepare_splits("unused", directory, cfg, download=False)
                self.assertEqual(again, original)
                self.assertEqual(path.read_bytes(), original_bytes)
                changed = copy.deepcopy(cfg)
                changed["dataset_seed"] += 1
                with self.assertRaises(ValueError):
                    data.prepare_splits("unused", directory, changed, download=False)
                self.assertEqual(path.read_bytes(), original_bytes)

    def test_valid_hash_does_not_hide_overlap_or_duplicate_indices(self):
        labels = np.arange(10).repeat(100)
        original = data.make_splits(labels, [100, 500], 100, 1)
        for defect in ["overlap", "duplicate", "nonnested"]:
            with self.subTest(defect=defect):
                manifest = copy.deepcopy(original)
                if defect == "overlap":
                    # Both indices have class0; class balance alone cannot catch this.
                    manifest["train"]["100"][0] = manifest["validation"][0]
                elif defect == "duplicate":
                    manifest["train"]["100"][0] = manifest["train"]["100"][1]
                else:
                    used = set(manifest["train"]["500"]) | set(manifest["validation"])
                    replacement = next(index for index in range(100) if index not in used)
                    manifest["train"]["100"][0] = replacement
                payload = {key: value for key, value in manifest.items() if key != "split_sha256"}
                manifest["split_sha256"] = hashlib.sha256(
                    json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                with self.assertRaises(ValueError):
                    data.validate_splits(manifest, labels, [100, 500], 100, 1)


if __name__ == "__main__":
    unittest.main()
