# PCB Defect Detector — Edge AI

Detects manufacturing defects on printed circuit boards (PCBs) with a YOLO object-detection model, and gives each board a **PASS / FAIL** decision. The project is built to run on embedded hardware: it is trained in the cloud, exported to ONNX, packaged with Docker, and targeted at a **Raspberry Pi 5 + AI HAT+ (Hailo-8L)**.

<p align="center">
  <img src="docs/images/sample_spur.jpg" width="32%">
  <img src="docs/images/sample_short.jpg" width="32%">
  <img src="docs/images/sample_missing_hole.jpg" width="32%">
</p>

---

## Highlights

- **6 defect classes:** missing hole, mouse bite, open circuit, short, spur, spurious copper
- **Test set (1,068 images):** mAP50 **0.975**, precision **0.964**, recall **0.939** (ONNX model)
- **PASS / FAIL output** for each board, with annotated images and a CSV report
- **Reproducible:** a single `docker compose up --build` runs the detector on a folder of images
- **Edge-ready:** small model, fixed 320×320 input, ONNX export, with Hailo HEF compilation planned

---

## Pipeline

```
Kaggle PCB dataset ──► Train YOLO (Colab GPU) ──► best.pt
                                                     │
                                                     ▼
                                    Export ──► best_320.onnx ──► Docker / CPU inference
                                                     │
                                                     ▼
                                  (planned) Compile ──► .hef ──► Raspberry Pi 5 + AI HAT+
```

---

## Dataset

[PCB Defect Dataset](https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset) (Kaggle, Norbert Elter), in YOLO format with train / val / test splits.

| Class | Test images | Test instances |
|---|---|---|
| missing_hole | 145 | 283 |
| mouse_bite | 131 | 262 |
| open_circuit | 128 | 265 |
| short | 142 | 275 |
| spur | 138 | 279 |
| spurious_copper | 145 | 298 |
| **Total** | **1,068** (incl. 239 defect-free) | **1,662** |

The 239 defect-free test images check that the model doesn't raise false alarms on clean boards.

### Sample labelled batch (validation set, ground truth)

![Validation batch with ground-truth labels](docs/images/val_batch2_labels.jpg)

---

## Training

| Setting | Value |
|---|---|
| Framework | Ultralytics YOLO |
| Model | <!-- TODO: e.g. yolo26n --> |
| Image size | 320 × 320 |
| Epochs | 40 |
| Hardware | Google Colab GPU |

### Training curves

![Training curves](docs/images/results.png)

- The validation losses keep falling alongside the training losses, so there is **no sign of overfitting**.
- mAP levels off over the last ~8 epochs, so more epochs would give only small gains.
- The sharp drop in training loss after epoch 30 is expected: Ultralytics turns off mosaic augmentation for the final 10 epochs.

---

## Results

### Overall (test split)

| Model | Format | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| YOLO | ONNX FP32, 320 px | **0.975** | **0.512** | **0.964** | **0.939** |

### Per class (ONNX, test split)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| missing_hole | 0.979 | 0.993 | 0.998 | 0.571 |
| open_circuit | 0.988 | 0.945 | 0.986 | 0.506 |
| mouse_bite | 0.964 | 0.910 | 0.976 | 0.486 |
| short | 0.969 | 0.971 | 0.972 | 0.523 |
| spur | 0.935 | 0.914 | 0.963 | 0.487 |
| spurious_copper | 0.948 | 0.903 | 0.953 | 0.500 |

**Analysis**

- **Missing hole is the easiest class** (0.998 mAP50): it's a large, round, high-contrast feature.
- **Spur and spurious copper are the hardest.** Both are small, irregular pieces of extra copper, they look alike, and spurs can resemble normal trace edges.
- **Recall is the weaker side** (0.939 vs 0.964 precision): the model more often misses a small defect than raises a false alarm. For inspection, a missed defect is the more costly error, which a lower confidence threshold or a higher input resolution would reduce.
- **mAP50-95 ≈ 0.51** means the boxes are not pixel-perfect. For defects only a few pixels wide, a 1–2 pixel offset already costs a lot of IoU (intersection over union). For a PASS / FAIL decision, mAP50 and recall are the metrics that matter.

### Confusion matrix

![Confusion matrix](docs/images/confusion_matrix_normalized.png)

### F1 and recall curves

| F1 vs. confidence | Recall vs. confidence |
|---|---|
| ![F1 curve](docs/images/BoxF1_curve.png) | ![Recall curve](docs/images/BoxR_curve.png) |

The F1 curve shows which confidence threshold gives the best balance between precision and recall. The recall curve shows how many defects are lost as the threshold goes up, which is useful when choosing `--conf`.

### Example detections

| Mouse bite | Open circuit | Spurious copper |
|---|---|---|
| ![](docs/images/sample_mouse_bite.jpg) | ![](docs/images/sample_open_circuit.jpg) | ![](docs/images/sample_spurious_copper.jpg) |

### Speed

| Format | Hardware | Input | Inference time | FPS |
|---|---|---|---|---|
| ONNX FP32 | Colab CPU (Intel Xeon 2.2 GHz) | 320 | 98.1 ms | ~10 |
| ONNX FP32 | Laptop CPU | 320 | <!-- TODO --> | <!-- TODO --> |
| HEF INT8 | Raspberry Pi 5 + AI HAT+ (Hailo-8L) | 320 | planned | planned |

---

## Quick start (Docker)

**Requirements:** Docker Desktop (Windows / macOS) or Docker Engine (Linux).

1. Put PCB images in `test_images/`.
2. Run:

   ```bash
   docker compose up --build
   ```

3. Results appear in `out/`:
   - annotated images with boxes and class labels
   - `results.csv` with one row per image

**Without Compose:**

```bash
docker build -t pcb-detector .

# Linux / macOS / PowerShell
docker run --rm -v "$(pwd)/test_images:/app/input" -v "$(pwd)/out:/app/output" pcb-detector

# Windows Command Prompt
docker run --rm -v "%cd%\test_images:/app/input" -v "%cd%\out:/app/output" pcb-detector
```

**Options:**

| Option | Default | Description |
|---|---|---|
| `--model` | `models/best_320.onnx` | Path to the model |
| `--source` | `input` | Image file or folder |
| `--out` | `output` | Output folder |
| `--imgsz` | `320` | Input size (must match the export size) |
| `--conf` | `0.25` | Confidence threshold |

Example with a lower threshold, which catches more defects but gives more false alarms:

```bash
docker run --rm -v "$(pwd)/test_images:/app/input" -v "$(pwd)/out:/app/output" pcb-detector --conf 0.15
```

### Example output

Terminal:

```
FAIL  l_light_01_spur_03_1_600.jpg  spur:2
FAIL  l_light_01_short_05_2_600.jpg  short:1
PASS  clean_board_01.jpg
...
```

`results.csv`:

<!-- TODO: replace with the first rows of your own out/results.csv -->

| image | status | n_defects | defects | inference_ms |
|---|---|---|---|---|
| ... | ... | ... | ... | ... |

---

## Run without Docker

```bash
python -m venv pcb-env
# Windows: .\pcb-env\Scripts\Activate.ps1    Linux / macOS: source pcb-env/bin/activate
pip install -r requirements.txt
python app/detect.py --source test_images --out out
```

---

## Project structure

```
pcb-defect-detector/
├── app/
│   └── detect.py            # detection + PASS/FAIL + CSV report
├── models/
│   └── best_320.onnx        # exported model (320×320 input)
├── docs/
│   └── images/              # README figures and sample outputs
├── test_images/             # input images (not committed)
├── out/                     # results (not committed)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Roadmap

- [x] Train YOLO on the PCB defect dataset
- [x] Evaluate on the test split (overall and per class)
- [x] Export to ONNX and verify accuracy
- [x] Package as a Docker container with a PASS / FAIL report
- [ ] Benchmark ONNX on a laptop CPU
- [ ] Compile to Hailo HEF (INT8) and compare accuracy before and after quantization
- [ ] Deploy on Raspberry Pi 5 + AI HAT+ with live camera input
- [ ] Test on real board photos outside the dataset, and fine-tune if needed

## Limitations

- The dataset images are clean and taken under controlled conditions. Accuracy on real factory images (different lighting, angles, board colours) is expected to be lower and has not been measured yet.
- The model runs at 320×320. The smallest defects may be missed, and a higher input resolution would likely improve recall at the cost of speed.

---

## Author

**Parsa Estakhri**, M.Sc. Embedded Systems Engineering, University of Freiburg
GitHub: [@parsaestakhry](https://github.com/parsaestakhry)