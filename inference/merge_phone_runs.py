#!/usr/bin/env python3
"""Merge two exported phone datasets for the matched centralized baseline."""

import argparse
import csv
import hashlib
import re
import shutil
from pathlib import Path


MANIFEST_HEADER = [
    "sample_id",
    "split",
    "partition",
    "client_id",
    "label_index",
    "relative_path",
    "rotation_degrees",
    "feature_path",
]
RESEARCH_HEADER = [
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
]
SPLITS = {"train", "validation", "test"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_key_values(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            raise ValueError(f"Malformed run info line in {path}: {line}")
        key, value = line.split("=", 1)
        if not key or key in values:
            raise ValueError(f"Invalid or duplicate run info key in {path}: {key}")
        values[key] = value
    return values


def read_tsv(path, expected_header):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != expected_header:
            raise ValueError(f"Unexpected TSV header in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No data rows in {path}")
    return rows


def validate_phone_export(root, expected_client):
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Phone export directory does not exist: {root}")
    info_path = root / "run_info.txt"
    info = read_key_values(info_path)
    required = {
        "run_id",
        "client_id",
        "split_seed",
        "local_epochs_per_round",
        "max_rounds",
        "completed_rounds",
        "model_sha256",
        "samples",
        "train_samples",
        "validation_samples",
        "test_samples",
    }
    if not required.issubset(info):
        raise ValueError(f"Missing run info fields in {info_path}")
    if info["client_id"] != expected_client:
        raise ValueError(
            f"Expected client {expected_client}, found {info['client_id']} in {root}"
        )
    if info["local_epochs_per_round"] != "1":
        raise ValueError(f"Expected exactly one local epoch per round in {root}")
    if info["completed_rounds"] != info["max_rounds"]:
        raise ValueError(f"Phone run did not complete its configured round budget in {root}")
    if not re.fullmatch(r"[0-9a-f]{64}", info["model_sha256"]):
        raise ValueError(f"Invalid model hash in {root}")

    manifest = read_tsv(root / "manifest.tsv", MANIFEST_HEADER)
    research = read_tsv(root / "research_manifest.tsv", RESEARCH_HEADER)
    research_by_id = {row["sample_id"]: row for row in research}
    if len(research_by_id) != len(research):
        raise ValueError(f"Duplicate sample IDs in research manifest under {root}")
    if len(manifest) != len(research):
        raise ValueError(f"Manifest row count mismatch under {root}")
    if int(info["samples"]) != len(manifest):
        raise ValueError(f"Run info sample count mismatch under {root}")

    samples = []
    seen = set()
    counts = {split: 0 for split in SPLITS}
    labels = {split: set() for split in SPLITS}
    for row in manifest:
        sample_id = row["sample_id"]
        if not sample_id or sample_id in seen:
            raise ValueError(f"Invalid or duplicate sample ID in {root}: {sample_id}")
        seen.add(sample_id)
        research_row = research_by_id.get(sample_id)
        if not research_row:
            raise ValueError(f"Missing research metadata for {sample_id} in {root}")
        if research_row["run_id"] != info["run_id"]:
            raise ValueError(f"Run ID mismatch for {sample_id}")
        if row["split"] not in SPLITS or row["split"] != research_row["split"]:
            raise ValueError(f"Invalid or inconsistent split for {sample_id}")
        if row["client_id"] != expected_client or research_row["client_id"] != expected_client:
            raise ValueError(f"Client ID mismatch for {sample_id}")
        if row["label_index"] != research_row["label_index"]:
            raise ValueError(f"Label mismatch for {sample_id}")
        if row["rotation_degrees"] != research_row["rotation_degrees"]:
            raise ValueError(f"Rotation mismatch for {sample_id}")

        image_path = (root / row["relative_path"]).resolve()
        feature_path = (root / row["feature_path"]).resolve()
        try:
            image_path.relative_to(root)
            feature_path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Manifest path escapes export directory for {sample_id}") from exc
        if not image_path.is_file() or not feature_path.is_file():
            raise ValueError(f"Missing image or feature file for {sample_id}")
        if image_path.relative_to(root).as_posix() != research_row["image_path"]:
            raise ValueError(f"Image path mismatch for {sample_id}")
        if feature_path.relative_to(root).as_posix() != research_row["feature_path"]:
            raise ValueError(f"Feature path mismatch for {sample_id}")
        if sha256(image_path) != research_row["image_sha256"]:
            raise ValueError(f"Image hash mismatch for {sample_id}")
        if sha256(feature_path) != research_row["feature_sha256"]:
            raise ValueError(f"Feature hash mismatch for {sample_id}")

        counts[row["split"]] += 1
        labels[row["split"]].add(row["label_index"])
        samples.append((row, research_row, image_path, feature_path))

    for split in SPLITS:
        if labels[split] != {"0", "1", "2", "3"}:
            raise ValueError(f"{root} is missing one or more classes in {split}")
        expected_count = int(info[f"{split}_samples"])
        if counts[split] != expected_count:
            raise ValueError(f"Run info {split} count mismatch under {root}")
    weights_path = root / "final_weights.ckpt"
    if not weights_path.is_file():
        raise ValueError(f"Missing final federated weights in {root}")
    return info, samples, weights_path


def merge_phone_runs(client_0, client_1, output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")

    info_0, samples_0, weights_0 = validate_phone_export(Path(client_0), "0")
    info_1, samples_1, weights_1 = validate_phone_export(Path(client_1), "1")
    matching_keys = (
        "run_id",
        "split_seed",
        "local_epochs_per_round",
        "max_rounds",
        "model_sha256",
    )
    for key in matching_keys:
        if info_0[key] != info_1[key]:
            raise ValueError(f"Phone exports disagree on {key}")
    if sha256(weights_0) != sha256(weights_1):
        raise ValueError("Final phone models differ; do not treat them as one FedAvg model")

    all_samples = samples_0 + samples_1
    sample_ids = [item[0]["sample_id"] for item in all_samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Sample IDs must be unique across both phones")
    image_hashes = [item[1]["image_sha256"] for item in all_samples]
    if len(image_hashes) != len(set(image_hashes)):
        raise ValueError("Duplicate image content exists across the phone datasets")
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir()
    (output / "features").mkdir()
    merged_manifest = []
    merged_research_manifest = []
    for row, research_row, image_path, feature_path in all_samples:
        sample_id = row["sample_id"]
        image_relative = f"images/{sample_id}.jpg"
        feature_relative = f"features/{sample_id}.f32.gz"
        shutil.copyfile(image_path, output / image_relative)
        shutil.copyfile(feature_path, output / feature_relative)
        merged_manifest.append(
            [
                sample_id,
                row["split"],
                "iid",
                row["client_id"],
                row["label_index"],
                image_relative,
                row["rotation_degrees"],
                feature_relative,
            ]
        )
        merged_research_manifest.append(
            [
                sample_id,
                research_row["run_id"],
                research_row["client_id"],
                research_row["split"],
                research_row["label_index"],
                image_relative,
                feature_relative,
                research_row["rotation_degrees"],
                research_row["captured_at_utc"],
                sha256(output / image_relative),
                sha256(output / feature_relative),
            ]
        )
    shutil.copyfile(weights_0, output / "phone_fedavg_weights.ckpt")

    for name, header, rows in (
        ("manifest.tsv", MANIFEST_HEADER, merged_manifest),
        ("research_manifest.tsv", RESEARCH_HEADER, merged_research_manifest),
    ):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)

    with (output / "run_info.txt").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"run_id={info_0['run_id']}\n")
        stream.write(f"split_seed={info_0['split_seed']}\n")
        stream.write(f"local_epochs_per_round={info_0['local_epochs_per_round']}\n")
        stream.write(f"max_rounds={info_0['max_rounds']}\n")
        stream.write(f"completed_rounds={info_0['completed_rounds']}\n")
        stream.write(f"model_sha256={info_0['model_sha256']}\n")
        stream.write(f"phone_fedavg_weights_sha256={sha256(weights_0)}\n")
        stream.write(f"samples={len(all_samples)}\n")
        for split in ("train", "validation", "test"):
            stream.write(
                f"{split}_samples="
                f"{sum(row[0]['split'] == split for row in all_samples)}\n"
            )
        stream.write("clients=0,1\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client-0", required=True, type=Path)
    parser.add_argument("--client-1", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    merge_phone_runs(args.client_0, args.client_1, args.output)
    print(f"Merged phone datasets: {args.output.resolve()}")


if __name__ == "__main__":
    main()
