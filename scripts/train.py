"""
train.py — Train YOLOv8 model on the fishing kit dataset.
Run this after you have labeled images exported from Label Studio.
"""

from ultralytics import YOLO


def train():
    # Start from YOLOv8 nano pretrained weights — fast to train, good for POC
    # Upgrade to yolov8s.pt or yolov8m.pt if accuracy needs improvement
    model = YOLO("yolov8n.pt")

    results = model.train(
        data="data/fishing_kit.yaml",
        epochs=100,
        imgsz=640,
        batch=16,           # Reduce to 8 if you get CUDA out-of-memory on the 3070
        device=0,           # GPU — change to 'cpu' if needed
        project="models",
        name="fishing_kit_v1",
        patience=20,        # Early stopping if no improvement after 20 epochs
        save=True,
        plots=True,         # Saves training graphs to the run folder
    )

    print(f"\nTraining complete.")
    print(f"Best model saved to: {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    train()
