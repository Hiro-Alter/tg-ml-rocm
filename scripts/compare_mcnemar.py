#!/usr/bin/env python3
"""Compare two classifiers on paired ImageFolder test samples."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from evaluate import resolve_device, write_json
from hand_gesture_rocm.checkpoints import checkpoint_class_names, load_model_from_checkpoint
from hand_gesture_rocm.data import build_image_folder


def predict(model, dataset, device, torch, batch_size, num_workers):
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False,
        pin_memory=device.type == "cuda",
    )
    model.to(device)
    predictions = []
    with torch.inference_mode():
        for images, _ in loader:
            predictions.extend(model(images.to(device)).argmax(dim=1).cpu().tolist())
    model.cpu()
    return np.asarray(predictions)


def subject_indices(annotations, sample_ids):
    subjects = {}
    for label_file in sorted(annotations.glob("*.json")):
        with label_file.open() as handle:
            for image_id, record in json.load(handle).items():
                subjects[(label_file.stem, image_id)] = record["user_id"]
    group_ids = {}
    indices = []
    for sample in sample_ids:
        key = (sample.parent.name, sample.stem)
        user_id = subjects.get(key)
        if not user_id:
            raise ValueError(f"No user_id for {sample} in {annotations}.")
        indices.append(group_ids.setdefault(user_id, len(group_ids)))
    return np.asarray(indices)


def bootstrap_subjects(groups, a_correct, b_correct):
    image_counts = np.bincount(groups)
    if len(image_counts) < 2:
        raise ValueError("The subject bootstrap requires at least two participants.")
    differences = np.bincount(groups[b_correct], minlength=len(image_counts))
    differences -= np.bincount(groups[a_correct], minlength=len(image_counts))
    seed = 42
    rng = np.random.default_rng(seed)
    draws = np.empty(10_000)
    for index in range(len(draws)):
        subjects = rng.integers(len(image_counts), size=len(image_counts))
        draws[index] = 100 * differences[subjects].sum() / image_counts[subjects].sum()
    return {
        "subjects": len(image_counts),
        "subjects_with_multiple_images": int(np.count_nonzero(image_counts > 1)),
        "resamples": len(draws),
        "seed": seed,
        "ci95_accuracy_difference_percentage_points": np.percentile(draws, [2.5, 97.5]).tolist(),
    }


def accuracy_statistics(correct, samples):
    result = binomtest(correct, samples)
    interval = result.proportion_ci(confidence_level=0.95, method="wilson")
    return {"accuracy": result.statistic, "accuracy_wilson_ci95": [interval.low, interval.high]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs=2, type=Path, required=True, metavar=("A", "B"))
    parser.add_argument("--data", nargs=2, type=Path, required=True, metavar=("TEST_A", "TEST_B"))
    parser.add_argument("--annotations", type=Path, help="Test class JSON files with user_id for subject bootstrap.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    import torch

    device = resolve_device(args.device, torch)
    models, datasets, samples = [], [], []
    for checkpoint_path, root in zip(args.checkpoints, args.data, strict=True):
        model, checkpoint = load_model_from_checkpoint(checkpoint_path)
        checkpoint_class_names(checkpoint)
        grayscale = bool(checkpoint.get("config", {}).get("data", {}).get("grayscale_to_rgb", True))
        dataset = build_image_folder(root, grayscale_to_rgb=grayscale)
        models.append(model)
        datasets.append(dataset)
        samples.append([(Path(path).relative_to(root), label) for path, label in dataset.samples])

    if samples[0] != samples[1]:
        raise ValueError("The two test sets must have identical relative image paths and labels.")
    sample_ids, labels = zip(*samples[0], strict=True)
    groups = subject_indices(args.annotations, sample_ids) if args.annotations else None
    a_pred, b_pred = [
        predict(model, dataset, device, torch, args.batch_size, args.num_workers)
        for model, dataset in zip(models, datasets, strict=True)
    ]
    a_correct, b_correct = a_pred == labels, b_pred == labels
    a_only = int(np.count_nonzero(a_correct & ~b_correct))
    b_only = int(np.count_nonzero(b_correct & ~a_correct))
    discordant = a_only + b_only
    summary = {
        "model_a": {
            "checkpoint": str(args.checkpoints[0]),
            "test": str(args.data[0]),
            **accuracy_statistics(int(np.count_nonzero(a_correct)), len(labels)),
        },
        "model_b": {
            "checkpoint": str(args.checkpoints[1]),
            "test": str(args.data[1]),
            **accuracy_statistics(int(np.count_nonzero(b_correct)), len(labels)),
        },
        "class_names": datasets[0].classes,
        "samples": len(labels),
        "both_correct": int(np.count_nonzero(a_correct & b_correct)),
        "only_a_correct": a_only,
        "only_b_correct": b_only,
        "both_incorrect": int(np.count_nonzero(~a_correct & ~b_correct)),
        "accuracy_difference_b_minus_a_percentage_points": 100 * (b_only - a_only) / len(labels),
        "mcnemar_exact_two_sided_p_value": binomtest(b_only, discordant).pvalue if discordant else 1.0,
    }
    if groups is not None:
        summary["subject_bootstrap"] = bootstrap_subjects(groups, a_correct, b_correct)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "paired_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image", "target", "model_a_prediction", "model_b_prediction", "subject_index"))
        writer.writerows(
            (path.as_posix(), label, a, b, "" if groups is None else groups[index])
            for index, (path, label, a, b) in enumerate(zip(sample_ids, labels, a_pred, b_pred, strict=True))
        )
    write_json(args.output_dir / "mcnemar.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
