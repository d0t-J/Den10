from pathlib import Path
import sys

try:
    from src.evaluation.run_evaluation import _filter_fillings_by_parent_tooth
    from src.inference.run_inference import load_model
except ModuleNotFoundError:
    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from src.evaluation.run_evaluation import _filter_fillings_by_parent_tooth
    from src.inference.run_inference import load_model

repo = Path(__file__).resolve().parents[2]

# Choose a test image
img_dir = repo / "data" / "processed" / "dataset" / "images" / "test"
images = sorted([p for p in img_dir.iterdir() if p.is_file()])
if not images:
    raise SystemExit("No test images found")
img = images[0]
print("Using image:", img)

experiment_name = "exp_fix_v1"
model_path = repo / "experiments" / experiment_name / "weights" / "best.pt"
if not model_path.exists():
    raise SystemExit(f"Missing experiment weights for {experiment_name}: {model_path}")

print("Loading model from:", model_path)
model = load_model(model_path)
results = model.predict(source=str(img), verbose=False)
if not results:
    raise SystemExit("No results from model")
res = results[0]
raw = []
boxes = getattr(res, "boxes", None)
if boxes is None:
    print("No boxes")
    sys.exit(0)
for box in boxes:
    class_id = int(box.cls.item())
    confidence = float(box.conf.item())
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    raw.append(
        {
            "class_id": class_id,
            "class_name": None,
            "confidence": confidence,
            "bbox": [x1, y1, x2, y2],
        }
    )

before = sum(1 for d in raw if int(d.get("class_id", -1)) == 4)
print("Filling detections BEFORE filter:", before)

filtered = _filter_fillings_by_parent_tooth(raw, filling_conf=0.30)
after = sum(1 for d in filtered if int(d.get("class_id", -1)) == 4)
print("Filling detections AFTER filter:", after)

print("\nSample raw detections:")
for d in raw[:10]:
    print(d)

print("\nSample filtered detections:")
for d in filtered[:10]:
    print(d)
