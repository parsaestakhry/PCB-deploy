import argparse
import csv
from pathlib import Path

from ultralytics import YOLO
from ultralytics.engine.results import Results


def main():
    parser = argparse.ArgumentParser(description="PCB defect detector")
    parser.add_argument("--model", default="models/best_320.onnx")
    parser.add_argument("--source", default="input", help="image file or folder")
    parser.add_argument("--out", default="output")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.25)
    arguments = parser.parse_args()

    output_folder = Path(arguments.out)
    output_folder.mkdir(parents=True, exist_ok=True)

    model = YOLO(arguments.model, task="detect")
    table_rows = []

    for result in model.predict(
        source=arguments.source,
        imgsz=arguments.imgsz,
        conf=arguments.conf,
        stream=True,
        verbose=False,
    ):
        assert isinstance(result, Results)
        image_name = Path(result.path).name
        result.save(filename=str(output_folder / image_name))

        boxes = result.boxes
        class_numbers = boxes.cls.tolist() if boxes is not None else []

        defect_counts = {}
        for class_number in class_numbers:
            class_name = model.names[int(class_number)]
            defect_counts[class_name] = defect_counts.get(class_name, 0) + 1

        status = "FAIL" if defect_counts else "PASS"
        defects_text = "; ".join(
            f"{name}:{count}" for name, count in defect_counts.items()
        )
        inference_time = f"{result.speed['inference']:.1f}"

        table_rows.append(
            [image_name, status, len(class_numbers), defects_text, inference_time]
        )
        print(f"{status}  {image_name}  {defects_text}")

    with open(output_folder / "results.csv", "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "image",
                "status",
                "number_of_defects",
                "defects",
                "inference_milliseconds",
            ]
        )
        writer.writerows(table_rows)

    failed_count = sum(row[1] == "FAIL" for row in table_rows)
    print(
        f"\n{failed_count} FAIL / {len(table_rows)} images. Results saved in {output_folder}/"
    )


if __name__ == "__main__":
    main()
