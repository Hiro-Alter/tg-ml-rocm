#!/usr/bin/env python3
"""Reproduce annotated train/val/test ImageFolder splits with symlinks to JPGs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

SPLITS = ("train", "val", "test")


def prepare_dataset(
    annotations: Path, images: Path, destination: Path, reference_dir: Path | None = None
) -> None:
    # An existing dataset is validated in place. A new one is published only
    # after all three splits have been prepared successfully.
    if os.path.lexists(destination):
        prepare_splits(annotations, images, reference_dir, destination, verify=True)
    else:
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
            staging = Path(temp)
            prepare_splits(annotations, images, reference_dir, staging, verify=False)
            staging.rename(destination)
    print(f"ImageFolder ready: {destination}")


def prepare_splits(
    annotations: Path, images: Path, reference_dir: Path | None, output: Path, *, verify: bool
) -> None:
    classes = {file.stem for file in (annotations / "train").glob("*.json")}
    if not classes:
        raise ValueError(f"No train class annotations: {annotations / 'train'}")
    for split in SPLITS:
        split_dir = output / split
        annotation_dir = annotations / split
        if {file.stem for file in annotation_dir.glob("*.json")} != classes:
            raise ValueError(f"Annotation classes differ from train: {annotation_dir}")
        if verify and {entry.name for entry in split_dir.iterdir()} != classes:
            raise ValueError(f"Unexpected classes: {split_dir}")
        count = 0
        for label in sorted(classes):
            with (annotation_dir / f"{label}.json").open(encoding="utf-8") as stream:
                filenames = {f"{image_id}.jpg" for image_id in json.load(stream)}
            if not filenames:
                raise ValueError(f"No annotated images for {split}/{label}")

            class_dir = split_dir / label
            if reference_dir is not None:
                reference_class = reference_dir / split / label
                if filenames != {entry.name for entry in reference_class.iterdir()}:
                    raise ValueError(f"Annotations differ from the original split: {reference_class}")
            if verify:
                if filenames != {entry.name for entry in class_dir.iterdir()}:
                    raise ValueError(f"Annotations differ from the output split: {class_dir}")
            else:
                class_dir.mkdir(parents=True)

            for filename in sorted(filenames):
                source = images / label / filename
                if not source.is_file():
                    raise FileNotFoundError(source)
                link = class_dir / filename
                if verify:
                    if not link.is_symlink() or link.resolve() != source.resolve():
                        raise ValueError(f"Expected a link to {source}: {link}")
                else:
                    link.symlink_to(os.path.relpath(source, class_dir))
            count += len(filenames)
        print(f"{split}: {count:,} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="Annotation root with split/class.json files")
    parser.add_argument("--images", type=Path, required=True, help="Image root with class/image_id.jpg files")
    parser.add_argument("--output", type=Path, required=True, help="ImageFolder root to create or verify")
    parser.add_argument("--reference", type=Path, help="Existing ImageFolder to compare membership against")
    args = parser.parse_args()
    prepare_dataset(args.annotations, args.images, args.output, args.reference)
