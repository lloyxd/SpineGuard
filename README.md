# SpineGuard

Real-time webcam posture monitoring powered by a multi-box **YOLOv11s** object detection model. SpineGuard detects specific posture mistakes individually, maintains a rolling posture score starting at `1.00`, and sends desktop alerts when your posture stays below your target threshold.

---

## How It Works

Instead of a single coarse `good`/`bad` classifier, SpineGuard localizes **each individual posture mistake** with its own bounding box:

- **Good posture (0 mistakes):** 1 green bounding box (`good_posture` or `good_drinking`) → Frame score **`1.00`**
- **Bad posture (1+ mistakes):** 1 bounding box per visible mistake → Score starts at **`1.00`** and deducts per mistake (clamped to `0.00`)
- **Empty desk (`no_person`):** 0 bounding boxes → Excluded from the rolling average so stepping away does not trigger false alerts

| Class ID | Class Name | Description | Score Deduction |
|---:|---|---|---:|
| `0` | `good_posture` | Straight back, level shoulders, elbows behind/off table, hands away from face | `0.00` |
| `1` | `good_drinking` | Upright posture while drinking from a water bottle or cup | `0.00` |
| `2` | `bad_slouching` | Slumped, hunched, sunk down, or leaning torso | `-0.40` |
| `3` | `bad_elbow_on_table` | One box per elbow resting on/touching the table edge | `-0.20` per elbow |
| `4` | `bad_hand_on_face` | Hand/fingers touching or propping up face or chin | `-0.30` |

At runtime, [scripts/spineguard_live.py](scripts/spineguard_live.py) averages your frame score over a sliding time window (default `8s`) and fires a desktop notification + chime telling you *which* mistakes caused your score to drop.

---

## Model Performance

Trained on a time-block-split custom dataset plus contrastive elbow-on-table vs. elbow-off-table hard cases (`3,472` train / `682` validation entries, strong HSV augmentations for shirt & lighting invariance, `mosaic=0.0` to preserve fixed-camera spatial cues):

| Metric | Validation Score |
|---|---:|
| **mAP@50 (All Classes)** | **95.2%** (`0.9522`) |
| **mAP@50-95** | **86.4%** (`0.8641`) |
| **Precision / Recall** | **90.7% / 89.9%** |
| **Hard-Case Elbow Alert Accuracy** | **99.4%** (`158/159` held-out frames) |
| **Inference Speed (RTX 4060)** | **5.2 ms / frame (~190 FPS)** |

Per-class AP@50: `good_posture` `0.933` · `good_drinking` `1.000` · `bad_slouching` `0.883` · `bad_elbow_on_table` `0.965` · `bad_hand_on_face` `0.980` (see [models/eval_summary.json](models/eval_summary.json)).

---

## Prerequisites

- **OS:** Windows 10/11 (live monitor uses `winsound` + `plyer` desktop notifications; capture & training work cross-platform)
- **Python:** 3.10+ (tested on Python 3.14)
- **Hardware:**
  - Any USB or built-in webcam
  - **Optional (recommended for training):** NVIDIA GPU with CUDA support (runs smoothly on CPU for live monitoring too)

---

## Quick Start (Run Pre-Trained SpineGuard Live)

### 1. Clone the repository
```powershell
git clone https://github.com/lloyxd/SpineGuard.git
cd SpineGuard
```

### 2. Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install PyTorch
- **With NVIDIA GPU (CUDA 12.8):**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ```
- **CPU only:**
  ```powershell
  pip install torch torchvision
  ```

### 4. Install dependencies
```powershell
pip install -r requirements.txt
```

### 5. Start live posture monitoring
The repository includes the trained weights at [models/spineguard_yolo11s_best.pt](models/spineguard_yolo11s_best.pt), so you can run immediately:

```powershell
python scripts/spineguard_live.py
```

Press **`Q`** or **`ESC`** to stop.

#### Useful Live Monitor Options
```powershell
python scripts/spineguard_live.py `
  --camera 0 `
  --conf 0.35 `
  --window-sec 8.0 `
  --alert-threshold 0.85 `
  --cooldown-sec 30.0
```
- `--no-preview`: Run silently in the background without opening a camera window (`Ctrl+C` to stop)
- `--no-sound`: Disable the alert chime (keeps toast notifications)
- `--weights path/to/best.pt`: Load custom-trained weights

---

## Train on Your Own Posture Data

Since camera angles, desks, and lighting vary per setup, you can easily collect your own dataset and retrain SpineGuard from scratch (all raw images and datasets are gitignored and stay local on your machine):

### Step 1: Capture webcam frames
```powershell
python capture_data.py --output data/raw --interval 2.0 --max-gb 1.0
```
- Press **`P`** to pause/resume and **`Q`** / **`ESC`** to quit.
- Resume-safe: stopping and restarting continues toward `--max-gb` using timestamped filenames.
- Tip: Spend the last few minutes sitting in your **ideal posture** to serve as a clean calibration baseline.

### Step 2: Extract pose keypoints & object detections
```powershell
python scripts/extract_features.py --raw-dir data/raw --output data/extracted_features.json
```
Automatically downloads `yolo11m-pose.pt` and `yolo11m.pt` and extracts upper-body keypoints + bottle/cup detections.

### Step 3: Build compact visual audit contact sheets
```powershell
python scripts/prepare_segment_shards.py
```
Groups consecutive static frames into pose-consistent segments and renders lightweight 3×3 contact sheets in `data/audit_sheets/` for fast visual auditing (see [docs/ANNOTATION_RUBRIC.md](docs/ANNOTATION_RUBRIC.md)).

Validate any annotated shard JSON with:
```powershell
python scripts/validate_shard.py data/audit_results/shard_01.json <START_INDEX> <END_INDEX>
```

### Step 4: Build the multi-box YOLO dataset
```powershell
python scripts/build_yolo_dataset.py
```
Merges audited labels with pose keypoints to export:
- `data/yolo_dataset/` (`images/`, `labels/`, `classes.txt`, `data.yaml`) with contiguous time-block train/val splitting
- `data/annotations.csv` & `data/annotations.json`
- `data/annotated_preview/` & `data/qa_showcase.jpg`

### Step 5: Train YOLOv11
```powershell
python scripts/train_model.py --model yolo11s.pt --epochs 60 --batch 16 --patience 15
```
Best weights are saved to `runs/spineguard/yolo11s_posture/weights/best.pt`. Pass them to `spineguard_live.py --weights ...` or copy them to `models/spineguard_yolo11s_best.pt`.

### Optional: Fine-tune on hard cases (new shirts, angles, or elbow edge cases)
```powershell
python scripts/capture_hard_cases.py
python scripts/add_hard_cases.py
python scripts/train_model.py --model models/spineguard_yolo11s_best.pt --epochs 35 --name yolo11s_posture_v2
```

---

## Project Structure

```text
SpineGuard/
├── capture_data.py                 # Step 1: Resume-safe webcam image collector
├── requirements.txt                # Python dependencies
├── docs/
│   └── ANNOTATION_RUBRIC.md        # Multi-box labeling & posture score spec
├── models/
│   ├── spineguard_yolo11s_best.pt  # Trained YOLOv11s posture detector weights
│   └── eval_summary.json           # Validation metrics (mAP, precision, recall)
└── scripts/
    ├── score_config.py             # Class IDs, box colors, and penalty formula
    ├── extract_features.py         # Step 2: YOLO11m-Pose + object extraction
    ├── prepare_audit_shards.py     # Uniform contact-sheet generator
    ├── prepare_segment_shards.py   # Step 3: Pose-consistent segment sheet builder
    ├── validate_shard.py           # Shard JSON schema & range coverage validator
    ├── build_yolo_dataset.py       # Step 4: Multi-box YOLO exporter & preview renderer
    ├── capture_hard_cases.py       # Hotkey contrastive hard-case collector
    ├── add_hard_cases.py           # Auto-box & merge hard cases into YOLO dataset
    ├── train_model.py              # Step 5: YOLOv11 training & validation runner
    └── spineguard_live.py          # Step 6: Real-time webcam monitor + alerts
```

---

## Troubleshooting

- **Camera won't open / wrong camera:** Pass `--camera 1` (or `2`) to `capture_data.py` or `scripts/spineguard_live.py`, and make sure no other app (Zoom/Teams/browser) is locking the webcam.
- **No GPU detected:** Verify `python -c "import torch; print(torch.cuda.is_available())"`. If `False`, reinstall PyTorch with the CUDA index URL shown in Step 3.
- **Adjusting score sensitivity:** Edit `MISTAKE_PENALTIES` in [scripts/score_config.py](scripts/score_config.py) or pass `--alert-threshold` / `--window-sec` to `scripts/spineguard_live.py`.

---

## License

See [LICENSE](LICENSE).
