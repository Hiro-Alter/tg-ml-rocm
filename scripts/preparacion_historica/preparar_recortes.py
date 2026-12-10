"""Reconstruye recortes y mejoramiento con las funciones históricas recuperadas."""

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image

from generar_roi224_dataset import transform_hand_landmarks_via_orig
from mejorar_imagenes_historico import preprocess_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("originales", "anotaciones", "salida"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", nargs="+", choices=("train", "val", "test"),
                        default=["train", "val", "test"])
    parser.add_argument("--clases", nargs="+", required=True)
    parser.add_argument("--muestra", type=int, help="Límite por clase y partición para un piloto")
    args = parser.parse_args()
    if args.muestra is not None and args.muestra < 1:
        parser.error("--muestra debe ser positiva.")
    args.salida.mkdir(parents=True, exist_ok=False)
    for split in args.split:
        output_annotations = args.salida / "annotations_ROI_224" / split
        output_annotations.mkdir(parents=True, exist_ok=True)
        for label in args.clases:
            params = args.anotaciones / split / f"{label}.json"
            records = json.loads(params.read_text(encoding="utf-8"))
            originals = args.originales / label
            crops = args.salida / "hagridv2_ROI_224" / label
            enhanced = args.salida / "hagridv2_ROI_224_processed" / label
            crops.mkdir(parents=True, exist_ok=True)
            enhanced.mkdir(parents=True, exist_ok=True)
            converted = {}
            for image_id, record in sorted(records.items()):
                jpg = originals / f"{image_id}.jpg"
                original = jpg if jpg.is_file() else jpg.with_suffix(".png")
                labels = record.get("labels", [])
                if args.muestra and (label not in labels or not original.is_file()):
                    continue
                index = labels.index(label)
                landmarks = record["hand_landmarks"][index]
                with Image.open(original) as image:
                    mapped, box, roi = transform_hand_landmarks_via_orig(landmarks, record["bboxes"][index], image)
                target = crops / jpg.name
                if target.exists():
                    raise ValueError(f"ID de imagen repetido en las particiones: {image_id}")
                roi.save(target)
                if not cv2.imwrite(str(enhanced / jpg.name), preprocess_image(target)):
                    raise OSError(f"No se pudo guardar {jpg.name}")
                converted[image_id] = dict(user_id=record["user_id"], labels=[label],
                                           hand_landmarks=[landmarks], hand_landmarks_roi224=[mapped],
                                           roi_bbox_norm=box)
                if args.muestra and len(converted) == args.muestra:
                    break
            if len(converted) != (args.muestra or len(records)):
                raise ValueError(f"Cantidad inesperada en {split}/{label}")
            path = output_annotations / f"{label}.json"
            path.write_text(json.dumps(converted, ensure_ascii=False) + "\n", encoding="utf-8")
            print(split, label, len(converted))


if __name__ == "__main__":
    main()
