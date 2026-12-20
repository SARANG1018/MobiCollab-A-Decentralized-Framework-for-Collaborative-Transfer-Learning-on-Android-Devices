import csv
import tempfile
import unittest
from pathlib import Path

from merge_phone_runs import MANIFEST_HEADER, merge_phone_runs


class MergePhoneRunsTest(unittest.TestCase):
    def test_merges_matching_exports_and_preserves_splits_and_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            client_0 = self.create_export(root / "client-0", "0")
            client_1 = self.create_export(root / "client-1", "1")
            output = root / "merged"

            merge_phone_runs(client_0, client_1, output)

            with (output / "manifest.tsv").open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                rows = list(reader)
                self.assertEqual(MANIFEST_HEADER, reader.fieldnames)
            self.assertEqual(24, len(rows))
            self.assertEqual({"0", "1"}, {row["client_id"] for row in rows})
            self.assertEqual(
                {"train": 8, "validation": 8, "test": 8},
                {
                    split: sum(row["split"] == split for row in rows)
                    for split in ("train", "validation", "test")
                },
            )
            for row in rows:
                self.assertTrue((output / row["relative_path"]).is_file())
                self.assertTrue((output / row["feature_path"]).is_file())

    def test_rejects_mismatched_run_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            client_0 = self.create_export(root / "client-0", "0")
            client_1 = self.create_export(root / "client-1", "1", split_seed=43)

            with self.assertRaisesRegex(ValueError, "split_seed"):
                merge_phone_runs(client_0, client_1, root / "merged")

    @staticmethod
    def create_export(root, client_id, split_seed=42):
        root.mkdir(parents=True)
        (root / "images").mkdir()
        (root / "features").mkdir()
        manifest_rows = []
        research_rows = []
        for split in ("train", "validation", "test"):
            for label_index in range(4):
                sample_id = f"{client_id}-{split}-{label_index}"
                image_relative = f"images/{sample_id}.jpg"
                feature_relative = f"features/{sample_id}.f32.gz"
                image_path = root / image_relative
                feature_path = root / feature_relative
                image_path.write_bytes(f"image:{sample_id}".encode())
                feature_path.write_bytes(f"feature:{sample_id}".encode())
                manifest_rows.append(
                    [
                        sample_id,
                        split,
                        "iid",
                        client_id,
                        str(label_index),
                        image_relative,
                        "0",
                        feature_relative,
                    ]
                )
                research_rows.append(
                    [
                        sample_id,
                        "run-42",
                        client_id,
                        split,
                        str(label_index),
                        image_relative,
                        feature_relative,
                        "0",
                        "2026-01-01T00:00:00Z",
                        sha256(image_path),
                        sha256(feature_path),
                    ]
                )
        write_tsv(
            root / "manifest.tsv",
            MANIFEST_HEADER,
            manifest_rows,
        )
        write_tsv(
            root / "research_manifest.tsv",
            [
                "sample_id",
                "run_id",
                "client_id",
                "split",
                "label_index",
                "image_path",
                "feature_path",
                "rotation_degrees",
                "captured_at_utc",
                "image_sha256",
                "feature_sha256",
            ],
            research_rows,
        )
        (root / "final_weights.ckpt").write_bytes(b"identical-final-phone-model")
        (root / "run_info.txt").write_text(
            "\n".join(
                (
                    "run_id=run-42",
                    f"client_id={client_id}",
                    f"split_seed={split_seed}",
                    "local_epochs_per_round=1",
                    "max_rounds=5",
                    "completed_rounds=5",
                    f"model_sha256={'a' * 64}",
                    "samples=12",
                    "train_samples=4",
                    "validation_samples=4",
                    "test_samples=4",
                )
            )
            + "\n",
            encoding="utf-8",
        )
        return root


def sha256(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
