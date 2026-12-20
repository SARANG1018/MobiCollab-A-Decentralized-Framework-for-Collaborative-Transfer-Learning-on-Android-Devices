import argparse
import hashlib
import json
import random
import sys
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
FLOWERS_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
FLOWER_CLASSES = ("daisy", "dandelion", "roses", "sunflowers")
MANIFEST_HEADER = "sample_id\tsplit\tpartition\tclient_id\tlabel_index\trelative_path"


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size:
        return
    temporary = destination.with_suffix(destination.suffix + ".partial")
    try:
        urllib.request.urlretrieve(url, temporary)
        if not temporary.is_file() or not temporary.stat().st_size:
            raise RuntimeError(f"Download produced an empty file: {url}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def safe_extract(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    resolved_root = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            target = (destination / member.name).resolve()
            if not target.is_relative_to(resolved_root):
                raise ValueError(f"Unsafe archive path: {member.name}")
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Unsupported archive entry: {member.name}")
        archive.extractall(destination, members=members)


def image_path(split: str, label_index: int, sample_id: str) -> str:
    return f"images/{split}/{label_index}/{sample_id}.jpg"


def write_cifar_image(data: bytes, destination: Path) -> None:
    image = Image.frombytes("RGB", (32, 32), data)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="JPEG", quality=95)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cifar_records(extracted_root: Path, split: str) -> dict[int, list[tuple[str, bytes]]]:
    records: dict[int, list[tuple[str, bytes]]] = {index: [] for index in range(4)}
    files = (
        sorted(extracted_root.glob("cifar-10-batches-bin/data_batch_*.bin"))
        if split == "train"
        else [extracted_root / "cifar-10-batches-bin" / "test_batch.bin"]
    )
    if not files or any(not path.is_file() for path in files):
        raise FileNotFoundError(f"CIFAR-10 {split} binary batch files were not found")

    for batch in files:
        content = batch.read_bytes()
        if len(content) % 3073:
            raise ValueError(f"Malformed CIFAR-10 binary batch: {batch}")
        for offset in range(0, len(content), 3073):
            label = content[offset]
            if label < 4:
                sample_id = f"{batch.stem}_{offset // 3073:05d}"
                records[label].append((sample_id, content[offset + 1 : offset + 3073]))
    return records


def partition_records(
    class_records: dict[int, list[str]], partition: str, seed: int
) -> dict[str, list[tuple[int, str]]]:
    clients = {"0": [], "1": []}
    for label, sample_ids in class_records.items():
        ids = list(sample_ids)
        random.Random(seed + label).shuffle(ids)
        midpoint = len(ids) // 2
        if partition == "iid":
            clients["0"].extend((label, sample_id) for sample_id in ids[:midpoint])
            clients["1"].extend((label, sample_id) for sample_id in ids[midpoint:])
        elif partition == "label_skew":
            majority_count = int(len(ids) * 0.9)
            first_client = "0" if label < 2 else "1"
            second_client = "1" if first_client == "0" else "0"
            clients[first_client].extend((label, sample_id) for sample_id in ids[:majority_count])
            clients[second_client].extend((label, sample_id) for sample_id in ids[majority_count:])
        else:
            raise ValueError(f"Unknown partition: {partition}")
    return clients


def write_manifest(output_root: Path, rows: list[str], metadata: dict[str, object]) -> None:
    manifest = output_root / "manifest.tsv"
    manifest.write_text(MANIFEST_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    metadata["prepared_at_utc"] = datetime.now(timezone.utc).isoformat()
    (output_root / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def prepare_cifar(output_root: Path, seed: int) -> None:
    archive_path = DATA_ROOT / "downloads" / "cifar-10-binary.tar.gz"
    extracted_root = DATA_ROOT / "downloads" / "cifar10"
    download(CIFAR_URL, archive_path)
    if not (extracted_root / "cifar-10-batches-bin" / "test_batch.bin").is_file():
        safe_extract(archive_path, extracted_root)

    train_records = cifar_records(extracted_root, "train")
    test_records = cifar_records(extracted_root, "test")
    output_root.mkdir(parents=True, exist_ok=True)
    class_names = ("airplane", "automobile", "bird", "cat")
    train_by_class: dict[int, list[str]] = {}
    validation_rows = []
    test_rows = []

    for label, class_name in enumerate(class_names):
        selected = train_records[label]
        random.Random(seed + label).shuffle(selected)
        selected = selected[:50]
        if len(selected) < 50 or len(test_records[label]) < 10:
            raise ValueError(f"Not enough CIFAR-10 samples for class {class_name}")
        train_by_class[label] = []
        for sample_id, pixels in selected[:40]:
            train_by_class[label].append(sample_id)
            write_cifar_image(pixels, output_root / image_path("train", label, sample_id))
        for sample_id, pixels in selected[40:]:
            write_cifar_image(pixels, output_root / image_path("validation", label, sample_id))
            for partition in ("iid", "label_skew"):
                validation_rows.append(
                    f"{sample_id}\tvalidation\t{partition}\tall\t{label}\t"
                    f"{image_path('validation', label, sample_id)}"
                )
        random.Random(seed + 100 + label).shuffle(test_records[label])
        for sample_id, pixels in test_records[label][:10]:
            write_cifar_image(pixels, output_root / image_path("test", label, sample_id))
            for partition in ("iid", "label_skew"):
                test_rows.append(
                    f"{sample_id}\ttest\t{partition}\tall\t{label}\t"
                    f"{image_path('test', label, sample_id)}"
                )

    training_ids = {
        label: train_by_class[label]
        for label in range(4)
    }
    fixed_rows = []
    for partition in ("iid", "label_skew"):
        clients = partition_records(training_ids, partition, seed)
        for client_id, entries in clients.items():
            for label, sample_id in entries:
                fixed_rows.append(
                    f"{sample_id}\ttrain\t{partition}\t{client_id}\t{label}\t"
                    f"{image_path('train', label, sample_id)}"
                )
    fixed_rows.extend(validation_rows)
    fixed_rows.extend(test_rows)

    write_manifest(
        output_root,
        fixed_rows,
        {
            "dataset": "CIFAR-10 four-class smoke subset",
            "source": CIFAR_URL,
            "source_archive_sha256": sha256_file(archive_path),
            "citation": "Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images.",
            "license_note": (
                "The official download page requests citation but does not state an explicit "
                "reuse license; verify terms before redistribution."
            ),
            "class_names": list(class_names),
            "class_indices": {str(index): name for index, name in enumerate(class_names)},
            "seed": seed,
            "train_examples_per_class": 40,
            "validation_examples_per_class": 10,
            "test_examples_per_class": 10,
            "partitions": {
                "iid": "Each client receives half of each class.",
                "label_skew": "Client 0 has 90% of classes 0-1; client 1 has 90% of classes 2-3.",
            },
            "note": "Pipeline smoke test only; do not use as primary research evidence.",
        },
    )


def prepare_flowers(output_root: Path, seed: int) -> None:
    archive_path = DATA_ROOT / "downloads" / "flower_photos.tgz"
    extracted_root = DATA_ROOT / "downloads" / "flowers"
    download(FLOWERS_URL, archive_path)
    if not (extracted_root / "flower_photos").is_dir():
        safe_extract(archive_path, extracted_root)

    source_root = extracted_root / "flower_photos"
    license_path = source_root / "LICENSE.txt"
    if not license_path.is_file():
        raise FileNotFoundError("TensorFlow Flowers archive is missing LICENSE.txt")

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "LICENSE.txt").write_text(
        license_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    split_samples: dict[str, list[tuple[int, str]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    copied: set[str] = set()

    for label, class_name in enumerate(FLOWER_CLASSES):
        source_files = sorted((source_root / class_name).glob("*.jpg"))
        random.Random(seed + label).shuffle(source_files)
        selected = source_files[:150]
        if len(selected) < 150:
            raise ValueError(f"Not enough images in the {class_name} class")

        counts = {"train": 80, "validation": 20, "test": 50}
        offset = 0
        for split, count in counts.items():
            for source in selected[offset : offset + count]:
                digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
                if digest in copied:
                    raise ValueError(f"Duplicate image content found: {source}")
                copied.add(digest)
                sample_id = f"{class_name}_{digest}"
                relative = image_path(split, label, sample_id)
                destination = output_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(source) as image:
                    image.convert("RGB").save(destination, format="JPEG", quality=95)
                split_samples[split].append((label, sample_id))
            offset += count

    rows = []
    for partition in ("iid", "label_skew"):
        client_assignments = partition_records(
            {
                label: [
                    sample_id
                    for sample_label, sample_id in split_samples["train"]
                    if sample_label == label
                ]
                for label in range(4)
            },
            partition,
            seed,
        )
        for client_id, entries in client_assignments.items():
            for label, sample_id in entries:
                rows.append(
                    f"{sample_id}\ttrain\t{partition}\t{client_id}\t{label}\t"
                    f"{image_path('train', label, sample_id)}"
                )
        for split in ("validation", "test"):
            for label, sample_id in split_samples[split]:
                rows.append(
                    f"{sample_id}\t{split}\t{partition}\tall\t{label}\t"
                    f"{image_path(split, label, sample_id)}"
                )

    write_manifest(
        output_root,
        rows,
        {
            "dataset": "TensorFlow Flowers four-class subset",
            "source": FLOWERS_URL,
            "source_archive_sha256": sha256_file(archive_path),
            "image_license": "CC BY 2.0, as stated in the original archive's LICENSE.txt.",
            "class_names": list(FLOWER_CLASSES),
            "class_indices": {str(index): name for index, name in enumerate(FLOWER_CLASSES)},
            "excluded_class": "tulips",
            "seed": seed,
            "train_examples_per_class": 80,
            "validation_examples_per_class": 20,
            "test_examples_per_class": 50,
            "partitions": {
                "iid": "Each client receives half of each class.",
                "label_skew": "Client 0 has 90% of classes 0-1; client 1 has 90% of classes 2-3.",
            },
            "license_file": "LICENSE.txt, copied from the original dataset archive.",
            "deduplication": "Exact duplicates checked by SHA-256 before writing the split.",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("cifar10-smoke", "flowers"),
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_root = DATA_ROOT / args.dataset
    if args.dataset == "cifar10-smoke":
        prepare_cifar(output_root, args.seed)
    else:
        prepare_flowers(output_root, args.seed)
    metadata_path = output_root / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["preparation_version"] = 3
    metadata["preparation_environment"] = {
        "python": sys.version.split()[0],
        "pillow": Image.__version__,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Prepared {args.dataset} at {output_root}")


if __name__ == "__main__":
    main()
