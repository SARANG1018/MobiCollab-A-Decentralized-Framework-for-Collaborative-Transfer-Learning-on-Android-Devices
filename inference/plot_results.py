import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


EXPERIMENTS = ("untrained", "local_only", "fedavg", "pooled")
LABELS = {
    "untrained": "Untrained",
    "local_only": "Local-only",
    "fedavg": "FedAvg simulation",
    "pooled": "Pooled-data reference",
}
SUMMARY_METRICS = (
    "accuracy",
    "mean_cross_entropy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "latency_p50_ms",
    "latency_p95_ms",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def mean_and_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    return mean, math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def save_figure(figure: plt.Figure, output_root: Path, name: str) -> None:
    figure.savefig(output_root / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_root / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def values_by_seed(
    rows: list[dict[str, str]], experiment: str, column: str
) -> list[float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        if row["experiment"] == experiment:
            grouped[int(row["seed"])].append(float(row[column]))
    return [sum(grouped[seed]) / len(grouped[seed]) for seed in sorted(grouped)]


def plot_quality(rows: list[dict[str, str]], output_root: Path, seed_count: int) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, key, title, ylabel in (
        (axes[0], "accuracy", "Held-out accuracy", "Accuracy"),
        (axes[1], "mean_cross_entropy", "Held-out cross-entropy", "Cross-entropy"),
    ):
        means = []
        errors = []
        for experiment in EXPERIMENTS:
            values = values_by_seed(rows, experiment, key)
            mean, std = mean_and_std(values)
            means.append(mean)
            errors.append(std)
        axis.bar(range(len(EXPERIMENTS)), means, yerr=errors, capsize=4, color="#4472C4")
        axis.set_xticks(range(len(EXPERIMENTS)), [LABELS[name] for name in EXPERIMENTS], rotation=20)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(f"Held-out results across {seed_count} training seeds (mean ± SD)")
    figure.tight_layout()
    save_figure(figure, output_root, "quality_metrics")


def write_summary(
    rows: list[dict[str, str]],
    output_root: Path,
    dataset: str,
    partition: str,
    seed_count: int,
) -> None:
    fieldnames = ["dataset", "partition", "experiment", "training_seed_count"]
    for metric in SUMMARY_METRICS:
        fieldnames.extend([f"{metric}_mean", f"{metric}_sample_sd"])

    with (output_root / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for experiment in EXPERIMENTS:
            row: dict[str, str | int | float] = {
                "dataset": dataset,
                "partition": partition,
                "experiment": experiment,
                "training_seed_count": seed_count,
            }
            for metric in SUMMARY_METRICS:
                mean, std = mean_and_std(values_by_seed(rows, experiment, metric))
                row[f"{metric}_mean"] = f"{mean:.9f}"
                row[f"{metric}_sample_sd"] = f"{std:.9f}"
            writer.writerow(row)


def plot_latency(
    rows: list[dict[str, str]], output_root: Path, seed_count: int
) -> None:
    figure, axis = plt.subplots(figsize=(9, 4.5))
    width = 0.36
    positions = np.arange(len(EXPERIMENTS))
    for offset, key, label, color in (
        (-width / 2, "latency_p50_ms", "Median (p50)", "#4472C4"),
        (width / 2, "latency_p95_ms", "95th percentile (p95)", "#ED7D31"),
    ):
        values = [values_by_seed(rows, experiment, key) for experiment in EXPERIMENTS]
        means = [mean_and_std(group)[0] for group in values]
        errors = [mean_and_std(group)[1] for group in values]
        axis.bar(
            positions + offset,
            means,
            width,
            yerr=errors,
            capsize=3,
            label=label,
            color=color,
        )
    axis.set_xticks(positions, [LABELS[name] for name in EXPERIMENTS], rotation=20)
    axis.set_ylabel("Warm inference latency (ms)")
    axis.set_title(
        f"Warm inference latency across {seed_count} training seeds; " +
        "excludes image decoding and network transfer"
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    save_figure(figure, output_root, "inference_latency")


def read_confusion(path: Path) -> np.ndarray:
    matrix = np.zeros((4, 4), dtype=np.int64)
    for row in read_csv(path):
        matrix[int(row["true_class"]), int(row["predicted_class"])] += int(row["count"])
    return matrix


def confusion_matrices(
    run_directories: list[Path], seeds_by_directory: dict[Path, int]
) -> dict[str, dict[int, np.ndarray]]:
    matrices: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    for run_directory in run_directories:
        seed = seeds_by_directory[run_directory]
        for path in sorted(run_directory.glob("confusion-*.csv")):
            experiment = path.stem.removeprefix("confusion-").rsplit("-", 1)[0]
            current = matrices[experiment].get(seed, np.zeros((4, 4), dtype=np.int64))
            matrices[experiment][seed] = current + read_confusion(path)
    return matrices


def class_f1(matrix: np.ndarray) -> list[float]:
    scores = []
    for class_index in range(matrix.shape[0]):
        true_positive = matrix[class_index, class_index]
        predicted = matrix[:, class_index].sum()
        support = matrix[class_index, :].sum()
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return scores


def plot_class_results(
    matrices: dict[str, dict[int, np.ndarray]],
    metadata_path: Path | None,
    output_root: Path,
    seed_count: int,
) -> None:
    labels = [str(index) for index in range(4)]
    if metadata_path is not None and metadata_path.is_file():
        import json

        labels = json.loads(metadata_path.read_text(encoding="utf-8"))["class_names"]

    figure, axis = plt.subplots(figsize=(9, 4.5))
    positions = np.arange(4)
    width = 0.8 / len(EXPERIMENTS)
    for index, experiment in enumerate(EXPERIMENTS):
        per_seed = [class_f1(matrices[experiment][seed]) for seed in sorted(matrices[experiment])]
        values = []
        errors = []
        for class_index in range(4):
            mean, std = mean_and_std([scores[class_index] for scores in per_seed])
            values.append(mean)
            errors.append(std)
        axis.bar(
            positions - 0.4 + width * (index + 0.5),
            values,
            width,
            yerr=errors,
            capsize=2,
            label=LABELS[experiment],
        )
    axis.set_xticks(positions, labels, rotation=20)
    axis.set_ylim(0, 1)
    axis.set_ylabel("F1 score")
    axis.set_title(f"Per-class held-out F1 across {seed_count} seeds (mean ± SD)")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    save_figure(figure, output_root, "per_class_f1")


def plot_training_loss(
    rows: list[dict[str, str]], output_root: Path, seed_count: int
) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for experiment in ("local_only", "fedavg", "pooled"):
        rounds = sorted(
            {int(row["round"]) for row in rows if row["experiment"] == experiment}
        )
        if not rounds:
            continue
        seed_values: dict[int, dict[int, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for row in rows:
            if row["experiment"] == experiment:
                seed_values[int(row["seed"])][int(row["round"])].append(
                    float(row["mean_training_loss"])
                )
        means = []
        errors = []
        for round_number in rounds:
            values = [
                sum(seed_values[seed][round_number]) / len(seed_values[seed][round_number])
                for seed in sorted(seed_values)
                if round_number in seed_values[seed]
            ]
            mean, std = mean_and_std(values)
            means.append(mean)
            errors.append(std)
        axis.errorbar(
            rounds,
            means,
            yerr=errors,
            marker="o",
            capsize=3,
            label=LABELS[experiment],
        )
    axis.set_xlabel("Training round")
    axis.set_ylabel("Mean training cross-entropy")
    axis.set_title(f"Training loss by round across {seed_count} seeds (mean ± SD)")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    save_figure(figure, output_root, "training_loss")


def round_values_by_seed(
    rows: list[dict[str, str]],
    experiment: str,
    round_number: int,
    column: str,
) -> dict[int, list[dict[str, str]]]:
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["experiment"] == experiment and int(row["round"]) == round_number:
            grouped[int(row["seed"])].append(row)
    return grouped


def plot_round_progress(
    rows: list[dict[str, str]], output_root: Path, seed_count: int
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, key, title, ylabel in (
        (axes[0], "validation_accuracy", "Validation accuracy", "Accuracy"),
        (
            axes[1],
            "validation_mean_cross_entropy",
            "Validation cross-entropy",
            "Cross-entropy",
        ),
    ):
        for experiment in ("local_only", "fedavg", "pooled"):
            rounds = sorted(
                {
                    int(row["round"])
                    for row in rows
                    if row["experiment"] == experiment
                }
            )
            means = []
            errors = []
            for round_number in rounds:
                grouped = round_values_by_seed(rows, experiment, round_number, key)
                seed_values = [
                    sum(float(row[key]) for row in seed_rows) / len(seed_rows)
                    for seed_rows in grouped.values()
                ]
                mean, std = mean_and_std(seed_values)
                means.append(mean)
                errors.append(std)
            axis.errorbar(
                rounds,
                means,
                yerr=errors,
                marker="o",
                capsize=3,
                label=LABELS[experiment],
            )
        axis.set_xlabel("Training round")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.25)
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    figure.suptitle(
        f"Validation results after each round across {seed_count} seeds"
    )
    figure.tight_layout()
    save_figure(figure, output_root, "round_progress")


def write_time_to_target(
    rows: list[dict[str, str]],
    output_root: Path,
    target_accuracy: float,
) -> None:
    fieldnames = [
        "experiment",
        "seed",
        "client_id",
        "target_validation_accuracy",
        "timing_note",
        "reached",
        "round",
        "cumulative_elapsed_ms",
    ]
    with (output_root / "time_to_target.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for experiment in ("local_only", "fedavg", "pooled"):
            seeds = sorted(
                {
                    int(row["seed"])
                    for row in rows
                    if row["experiment"] == experiment
                }
            )
            for seed in seeds:
                matching_rows = [
                    row
                    for row in rows
                    if row["experiment"] == experiment
                    and int(row["seed"]) == seed
                ]
                client_ids = sorted({row["client_id"] for row in matching_rows})
                for client_id in client_ids:
                    client_rows = [
                        row for row in matching_rows if row["client_id"] == client_id
                    ]
                    reached_row = next(
                        (
                            row
                            for row in sorted(client_rows, key=lambda row: int(row["round"]))
                            if float(row["validation_accuracy"]) >= target_accuracy
                        ),
                        None,
                    )
                    writer.writerow(
                        {
                            "experiment": experiment,
                            "seed": seed,
                            "client_id": client_id,
                            "target_validation_accuracy": f"{target_accuracy:.6f}",
                            "timing_note": (
                                "Measured on one evaluator device; FedAvg clients run "
                                "sequentially and this is not multi-phone speed."
                            ),
                            "reached": reached_row is not None,
                            "round": "" if reached_row is None else reached_row["round"],
                            "cumulative_elapsed_ms": (
                                ""
                                if reached_row is None
                                else reached_row["cumulative_elapsed_ms"]
                            ),
                        }
                    )


def plot_live_validation(
    paths: list[Path],
    output_root: Path,
    target_accuracy: float | None,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    combined_rows: list[dict[str, str]] = []
    for path in paths:
        rows = [row for row in read_csv(path) if row["event"] == "validation"]
        if not rows:
            continue
        rows.sort(key=lambda row: int(row["round"]))
        label = f"{rows[0]['device_model']} ({path.stem})"
        axis.plot(
            [float(row["cumulative_active_ms"]) / 1000 for row in rows],
            [float(row["validation_accuracy"]) for row in rows],
            marker="o",
            label=label,
        )
        combined_rows.extend(dict(row, source_file=path.name) for row in rows)

    if not combined_rows:
        raise ValueError("No validation rows were found in the supplied live metrics files")
    if target_accuracy is not None:
        axis.axhline(target_accuracy, color="#C00000", linestyle="--", label="Chosen target")
    axis.set_xlabel("Active training + sync time (seconds)")
    axis.set_ylabel("Validation accuracy")
    axis.set_ylim(0, 1)
    axis.set_title("Real-app validation accuracy over active training and sync time")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    save_figure(figure, output_root, "live_validation_progress")

    if target_accuracy is not None:
        fieldnames = [
            "source_file",
            "device_model",
            "target_validation_accuracy",
            "reached",
            "round",
            "cumulative_active_ms",
        ]
        with (output_root / "live_time_to_target.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in combined_rows:
                grouped[row["source_file"]].append(row)
            for source, rows in grouped.items():
                reached = next(
                    (
                        row
                        for row in sorted(rows, key=lambda row: int(row["round"]))
                        if float(row["validation_accuracy"]) >= target_accuracy
                    ),
                    None,
                )
                writer.writerow(
                    {
                        "source_file": source,
                        "device_model": rows[0]["device_model"],
                        "target_validation_accuracy": f"{target_accuracy:.6f}",
                        "reached": reached is not None,
                        "round": "" if reached is None else reached["round"],
                        "cumulative_active_ms": (
                            "" if reached is None else reached["cumulative_active_ms"]
                        ),
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--partition")
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--target-accuracy", type=float)
    parser.add_argument("--live-metrics", type=Path, nargs="+")
    parser.add_argument("--live-only", action="store_true")
    args = parser.parse_args()
    if args.target_accuracy is not None and not 0 < args.target_accuracy <= 1:
        parser.error("--target-accuracy must be greater than 0 and at most 1")
    if args.live_only and not args.live_metrics:
        parser.error("--live-only requires --live-metrics")

    result_root = args.result_directory.resolve()
    run_directories = [] if args.live_only else (
        [result_root]
        if (result_root / "metrics.csv").is_file()
        else sorted(path.parent for path in result_root.glob("*/metrics.csv"))
    )
    run_directories = [
        path
        for path in run_directories
        if (args.dataset is None or path.name.startswith(f"{args.dataset}-"))
        and (args.partition is None or f"-{args.partition}-seed" in path.name)
        and (
            args.seeds is None
            or any(path.name.endswith(f"-seed{seed}") for seed in args.seeds)
        )
    ]
    if not run_directories and not args.live_metrics:
        raise FileNotFoundError("No experiment result directories matched the requested dataset and partition")

    metrics = []
    losses = []
    round_metrics = []
    seeds_by_directory: dict[Path, int] = {}
    for run_directory in run_directories:
        info_path = run_directory / "run_info.txt"
        if not info_path.is_file():
            raise FileNotFoundError(f"Missing run_info.txt in {run_directory}")
        run_info = dict(
            line.split("=", 1)
            for line in info_path.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )
        seed = int(run_info["seed"])
        seeds_by_directory[run_directory] = seed
        metrics.extend(
            dict(row, seed=str(seed))
            for row in read_csv(run_directory / "metrics.csv")
        )
        losses.extend(
            dict(row, seed=str(seed))
            for row in read_csv(run_directory / "training_loss.csv")
        )
        round_metrics.extend(
            dict(row, seed=str(seed))
            for row in read_csv(run_directory / "round_metrics.csv")
        )

    unique_seeds = sorted(set(seeds_by_directory.values()))
    if len(unique_seeds) != len(run_directories):
        raise ValueError("Each experiment result directory must use a distinct training seed")
    if run_directories and (not metrics or not losses or not round_metrics):
        raise ValueError("Experiment metrics, training loss, or round data is empty")
    for experiment in (EXPERIMENTS if run_directories else ()):
        experiment_seeds = {
            int(row["seed"]) for row in metrics if row["experiment"] == experiment
        }
        if experiment_seeds != set(unique_seeds):
            raise ValueError(f"Experiment {experiment} is missing results for one or more seeds")
    matrices = confusion_matrices(run_directories, seeds_by_directory)
    if run_directories and set(EXPERIMENTS) - matrices.keys():
        raise ValueError(f"Missing confusion matrices for: {sorted(set(EXPERIMENTS) - matrices.keys())}")
    if run_directories and any(set(unique_seeds) - matrices[experiment].keys() for experiment in EXPERIMENTS):
        raise ValueError("At least one seed is missing an experiment confusion matrix")

    dataset = args.dataset or (metrics[0]["dataset"] if metrics else "live")
    partition = args.partition or (metrics[0]["partition"] if metrics else "live")
    output_root = result_root / "plots" / f"{dataset}-{partition}"
    output_root.mkdir(parents=True, exist_ok=True)

    if run_directories:
        plot_quality(metrics, output_root, len(unique_seeds))
        write_summary(metrics, output_root, dataset, partition, len(unique_seeds))
        plot_latency(metrics, output_root, len(unique_seeds))
        plot_class_results(matrices, args.metadata, output_root, len(unique_seeds))
        plot_training_loss(losses, output_root, len(unique_seeds))
        plot_round_progress(round_metrics, output_root, len(unique_seeds))
        if args.target_accuracy is not None:
            write_time_to_target(round_metrics, output_root, args.target_accuracy)
    if args.live_metrics:
        plot_live_validation(args.live_metrics, output_root, args.target_accuracy)
    print(f"Plots written to {output_root}")


if __name__ == "__main__":
    main()
