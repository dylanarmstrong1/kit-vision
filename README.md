# Fishing Kit POC — Kit Verification with YOLOv8

Proof of concept for automated kit verification using computer vision.
Simulates a warehouse kit check using fishing tackle as stand-in components.

---

## Project Structure

```
fishing-kit-poc/
├── data/
│   ├── fishing_kit.yaml        # YOLOv8 dataset config
│   ├── images/
│   │   ├── train/              # Training images (paste here after Label Studio export)
│   │   └── val/                # Validation images
│   └── labels/
│       ├── train/              # YOLO format labels (.txt files)
│       └── val/
├── manifests/
│   └── fishing_kit.json        # Expected kit contents
├── models/                     # Trained model output (auto-created by train.py)
├── scripts/
│   ├── train.py                # Train the model
│   └── verify_kit.py           # Run inference + manifest verification
├── requirements.txt
└── README.md
```

---

## Kit Contents (9 classes)

| Class | Description |
|---|---|
| `hook_worm` | Standard worm hook |
| `hook_weedless` | Weedless hook |
| `hook_worm_large` | Large worm hook (challenge: same type, different size) |
| `worm_wacky` | Thick wacky worm |
| `worm_texas` | Thin texas rig worm |
| `weight` | Sinker/weight |
| `crankbait_red` | Red crankbait |
| `crankbait_natural` | Natural colored crankbait |
| `craw` | Soft plastic craw |

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### 2. Install PyTorch with CUDA (RTX 3070)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install Ultralytics

```bash
pip install ultralytics
```

### 4. Verify GPU

```python
import torch
print(torch.cuda.is_available())       # Should be True
print(torch.cuda.get_device_name(0))   # Should show RTX 3070
```

---

## Workflow

### Step 1 — Collect images
Photograph all 9 components. Aim for 30-50 images per class.
Vary angles, lighting, and distance. Include shots with all items laid out together.

### Step 2 — Label with Label Studio

```bash
docker run -it -p 8080:8080 \
  -v ${PWD}/label-studio-data:/label-studio/data \
  heartexlabs/label-studio:latest
```

- Open http://localhost:8080
- Create project → Object Detection with Bounding Boxes
- Add your 9 class labels
- Label all images
- Export as **YOLO format**
- Place exported images/labels into `data/images/` and `data/labels/`

### Step 3 — Train

```bash
python scripts/train.py
```

Model saves to `models/fishing_kit_v1/weights/best.pt`

### Step 4 — Verify a kit photo

```bash
python scripts/verify_kit.py \
  --image path/to/your/kit_photo.jpg \
  --manifest manifests/fishing_kit.json
```

---

## Confidence Thresholds

| Threshold | Meaning |
|---|---|
| ≥ 0.5 | Confirmed detection |
| 0.3 – 0.5 | Uncertain — flagged for manual review |
| < 0.3 | Ignored |

Adjust `CONFIDENCE_THRESHOLD` and `REVIEW_THRESHOLD` in `verify_kit.py` based on your results.
