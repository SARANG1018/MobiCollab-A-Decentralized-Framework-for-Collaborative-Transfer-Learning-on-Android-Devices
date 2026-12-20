import csv
import tempfile
import unittest
from pathlib import Path

from plot_results import (
    attach_shared_times,
    paired_phone_validation,
    plot_live_validation,
)


class PairedLiveMetricsTest(unittest.TestCase):
    def test_combines_disjoint_validation_sets_by_sample_count(self):
        rows_by_client = {
            "0": [
                self.validation_row("1", 10, 0.8, 0.5),
                self.validation_row("2", 10, 0.6, 0.4),
            ],
            "1": [
                self.validation_row("1", 30, 0.4, 1.0),
                self.validation_row("2", 30, 0.5, 0.8),
            ],
        }

        combined = paired_phone_validation(rows_by_client)
        combined = attach_shared_times(
            combined,
            [
                {"round": "1", "cumulative_active_ms": "1200.0"},
                {"round": "2", "cumulative_active_ms": "2400.0"},
            ],
        )

        self.assertAlmostEqual(0.5, float(combined[0]["validation_accuracy"]))
        self.assertAlmostEqual(0.875, float(combined[0]["validation_cross_entropy"]))
        self.assertEqual("1200.0", combined[0]["shared_elapsed_ms"])
        self.assertAlmostEqual(0.525, float(combined[1]["validation_accuracy"]))

    def test_rejects_mismatched_rounds(self):
        rows_by_client = {
            "0": [self.validation_row("1", 5, 0.6, 0.5)],
            "1": [self.validation_row("2", 5, 0.6, 0.5)],
        }
        with self.assertRaisesRegex(ValueError, "same rounds"):
            paired_phone_validation(rows_by_client)

    def test_plots_paired_phone_and_pooled_time_to_accuracy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            client_0 = self.write_live_file(root / "client-0.csv", "0", include_shared=True)
            client_1 = self.write_live_file(root / "client-1.csv", "1")
            output = root / "plots"
            output.mkdir()
            round_metrics = [
                {
                    "experiment": "pooled",
                    "seed": "42",
                    "round": str(round_number),
                    "cumulative_elapsed_ms": str(round_number * 1000),
                    "validation_accuracy": str(0.5 + round_number / 10),
                }
                for round_number in (1, 2)
            ]

            plot_live_validation(
                [client_0, client_1],
                output,
                0.6,
                round_metrics,
            )

            self.assertTrue((output / "paired_time_to_accuracy.png").is_file())
            with (output / "paired_time_to_target.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                targets = list(csv.DictReader(stream))
            phone_target = next(row for row in targets if row["condition"] == "two_phone_fedavg")
            pooled_target = next(row for row in targets if row["condition"] == "pooled_one_device")
            self.assertEqual("2", phone_target["round"])
            self.assertEqual("1200", phone_target["elapsed_ms"])
            self.assertEqual("1", pooled_target["round"])

    @staticmethod
    def validation_row(round_number, samples, accuracy, cross_entropy):
        return {
            "event": "validation",
            "round": round_number,
            "validation_samples": str(samples),
            "validation_accuracy": str(accuracy),
            "validation_cross_entropy": str(cross_entropy),
        }

    @staticmethod
    def write_live_file(path, client_id, include_shared=False):
        header = [
            "run_id",
            "client_id",
            "split_seed",
            "event",
            "round",
            "cumulative_active_ms",
            "validation_samples",
            "validation_accuracy",
            "validation_cross_entropy",
            "device_model",
        ]
        rows = []
        for round_number in (1, 2):
            rows.append(
                {
                    "run_id": "run-42",
                    "client_id": client_id,
                    "split_seed": "42",
                    "event": "validation",
                    "round": str(round_number),
                    "cumulative_active_ms": str(round_number * 500),
                    "validation_samples": "10",
                    "validation_accuracy": str(0.4 + round_number / 10),
                    "validation_cross_entropy": "0.5",
                    "device_model": f"phone-{client_id}",
                }
            )
            if include_shared:
                rows.append(
                    {
                        "run_id": "run-42",
                        "client_id": client_id,
                        "split_seed": "42",
                        "event": "shared_round_complete",
                        "round": str(round_number),
                        "cumulative_active_ms": str(round_number * 600),
                        "validation_samples": "",
                        "validation_accuracy": "",
                        "validation_cross_entropy": "",
                        "device_model": f"phone-{client_id}",
                    }
                )
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        return path


if __name__ == "__main__":
    unittest.main()
