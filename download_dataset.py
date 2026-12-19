"""Download and index the optional Oxford-IIIT Pet image dataset."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "oxford_iiit_pet"
MANIFEST_PATH = DATASET_ROOT / "labels.csv"


def main() -> int:
    """Download train/test images and write a lightweight image-label manifest."""
    try:
        from torchvision.datasets import OxfordIIITPet

        DATASET_ROOT.mkdir(parents=True, exist_ok=True)
        rows: list[tuple[str, str, int, str]] = []
        for split in ("trainval", "test"):
            dataset = OxfordIIITPet(
                root=str(DATASET_ROOT),
                split=split,
                target_types="category",
                download=True,
            )
            for index in range(len(dataset)):
                image_path = Path(dataset._images[index]).resolve()
                _image, category = dataset[index]
                breed_name = image_path.stem.rsplit("_", 1)[0].replace("_", " ")
                rows.append(
                    (
                        "train" if split == "trainval" else "test",
                        str(image_path.relative_to(PROJECT_ROOT)),
                        int(category),
                        breed_name,
                    )
                )

        with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as manifest:
            writer = csv.writer(manifest)
            writer.writerow(("split", "image_path", "category_id", "breed"))
            writer.writerows(rows)

        train_count = sum(row[0] == "train" for row in rows)
        test_count = len(rows) - train_count
        print(f"Dataset ready: {len(rows)} images ({train_count} train, {test_count} test).")
        print(f"Labels written to {MANIFEST_PATH}")
        print("Oxford-IIIT Pet annotations are breed labels, not full-cat bounding boxes.")
        return 0
    except Exception as exc:
        print(
            "Dataset download failed. Check your internet connection and that "
            f"torchvision is installed. Details: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
