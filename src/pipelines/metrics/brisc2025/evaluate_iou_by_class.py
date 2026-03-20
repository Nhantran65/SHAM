import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.model import get_target_layer, load_model
from src.core.sham import (
    calculate_gradcam,
    calculate_sham,
    calculate_shap,
    create_sham_explainer,
)
from src.utils.io_utils import load_config
from src.metrics.iou import calculate_iou

# ---------------------------------------------------------------------------
# Constants & Helpers
# ---------------------------------------------------------------------------

CLASS_NAMES = {0: "glioma", 1: "meningioma", 2: "pituitary", 3: "no_tumor"}
_IOU_THRESHOLD = 0.5  # binarize threshold for IoU computation (best.txt: ConvNeXt)


def infer_brisc_class_from_name(img_path: Path) -> str:
    fname = img_path.name
    if "_gl_" in fname: return "glioma"
    if "_me_" in fname: return "meningioma"
    if "_pi_" in fname: return "pituitary"
    return "unknown"


def collect_brisc_samples(dataset_config: dict, num_images: int, seed: int, target_class: int) -> list[tuple[str, str]]:
    seg_path = Path(dataset_config["segmentation_path"])
    imgs_dir = seg_path / "test" / "images"
    masks_dir = seg_path / "test" / "masks"
    target_name = CLASS_NAMES.get(target_class, "all")

    pairs = []
    
    # Handle no_tumor case
    if target_name == "no_tumor":
        cls_test_dir = seg_path.parent / "classification_task" / "test" / "no_tumor"
        if cls_test_dir.exists():
            for img_path in sorted(cls_test_dir.glob("*.jpg")):
                pairs.append((str(img_path), "none"))
    else:
        for img_path in sorted(imgs_dir.glob("*.jpg")):
            cls = infer_brisc_class_from_name(img_path)
            if target_name != "all" and cls != target_name:
                continue
            mask_path = masks_dir / f"{img_path.stem}.png"
            if mask_path.exists():
                pairs.append((str(img_path), str(mask_path)))

    if not pairs:
        raise RuntimeError(f"No BRISC samples found for target_class={target_class} ({target_name})")

    return random.Random(seed).sample(pairs, min(num_images, len(pairs)))


def collect_brisc_train_background(dataset_config: dict, num_background: int, seed: int, transform) -> torch.Tensor:
    cls_path = Path(dataset_config.get("classification_path", dataset_config["data_root"] + "/classification_task"))
    train_path = cls_path / "train"
    all_paths = []
    for cls_name in ["glioma", "meningioma", "pituitary", "no_tumor"]:
        cls_dir = train_path / cls_name
        if cls_dir.exists():
            all_paths.extend(sorted(cls_dir.glob("*.jpg")))
    chosen = random.Random(seed).sample([str(p) for p in all_paths], min(num_background, len(all_paths)))
    tensors = []
    for path in chosen:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None: continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensors.append(transform(img_rgb))
    return torch.stack(tensors)


def calculate_shap_with_cpu_fallback(explainer, img_tensor, pred_class, device):
    try:
        heatmap = calculate_shap(explainer, img_tensor, pred_class, device)
        if np.abs(heatmap).max() > 1e-8:
            return heatmap, True
    except Exception as e:
        print(f"  [WARN] SHAP GPU fail: {e}")

    try:
        print("  [INFO] Attempting SHAP CPU fallback...")
        cpu = torch.device("cpu")
        img_cpu = img_tensor.cpu()
        heatmap = calculate_shap(explainer, img_cpu, pred_class, cpu)
        return heatmap, np.abs(heatmap).max() > 1e-8
    except Exception as e:
        print(f"  [ERROR] SHAP CPU fallback failed: {e}")
        return np.zeros((224, 224), dtype=np.float32), False


def parse_args():
    parser = argparse.ArgumentParser(description="IoU Evaluation for BRISC2025")
    parser.add_argument("--num_images", type=int, default=50)
    parser.add_argument("--target_class", type=int, default=0, help="0:glioma, 1:meningioma, 2:pituitary, 3:no_tumor")
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--threshold", type=float, default=_IOU_THRESHOLD)
    parser.add_argument("--num_background", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for results")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    dataset_cfg = load_config(str(PROJECT_ROOT / "configs/datasets/brisc2025.yaml"))
    model_cfg = load_config(str(PROJECT_ROOT / "configs/model.yaml"))
    gamma = float(model_cfg.get("sham", {}).get("gamma_correction", 0.9))

    norm = dataset_cfg.get("normalization", {})
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm.get("mean", [0.485, 0.456, 0.406]), 
                             std=norm.get("std", [0.229, 0.224, 0.225])),
    ])

    # Samples
    pairs = collect_brisc_samples(dataset_cfg, args.num_images, args.seed, args.target_class)
    print(f"[INFO] Evaluating {len(pairs)} samples for class {args.target_class} ({CLASS_NAMES[args.target_class]})")

    # Model
    weights_path = str(PROJECT_ROOT / model_cfg["weights"]["brisc2025_best"])
    model = load_model(model_name=model_cfg["model_name"], num_classes=dataset_cfg["num_classes"],
                       weights_path=weights_path, device=str(device))
    model.eval()
    target_layer = get_target_layer(model, model_cfg["model_name"])

    # SHAP Background
    bg_tensor = collect_brisc_train_background(dataset_cfg, args.num_background, args.seed, transform).to(device)
    explainer = create_sham_explainer(model, bg_tensor, device)
    print(f"[INFO] SHAP initialized with {len(bg_tensor)} background samples.")

    results = {"gradcam": [], "shap": [], "sham": []}

    for img_path_str, mask_path_str in tqdm(pairs, desc="Evaluating"):
        img_bgr = cv2.imread(img_path_str, cv2.IMREAD_COLOR)
        if img_bgr is None: continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = transform(img_rgb).unsqueeze(0).to(device)

        if mask_path_str == "none":
            mask_np = np.zeros((224, 224), dtype=np.float32)
        else:
            mask_raw = cv2.imread(mask_path_str, cv2.IMREAD_GRAYSCALE)
            mask_np = (cv2.resize(mask_raw, (224, 224), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)

        with torch.no_grad():
            pred_class = int(torch.argmax(model(img_tensor), dim=1).item())

        h_gc = calculate_gradcam(model, img_tensor, pred_class, target_layer, device)
        h_s, shap_ok = calculate_shap_with_cpu_fallback(explainer, img_tensor, pred_class, device)
        h_sham = calculate_sham(h_gc, h_s, alpha=args.alpha if shap_ok else 1.0, gamma=gamma, denoise_threshold=0.0)

        results["gradcam"].append(calculate_iou(h_gc, mask_np, threshold=args.threshold))
        results["shap"].append(calculate_iou(np.maximum(h_s, 0), mask_np, threshold=args.threshold))
        results["sham"].append(calculate_iou(h_sham, mask_np, threshold=args.threshold))

    summary = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in results.items()}
    print("\n" + "="*40)
    print(f"BRISC2025 IoU Results (Target: {CLASS_NAMES[args.target_class]})")
    print(f"Alpha: {args.alpha}, Threshold: {args.threshold}")
    print("="*40)
    for m, s in summary.items():
        print(f"{m.upper():<10}: {s['mean']:.4f} ± {s['std']:.4f}")
    print("="*40)

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = PROJECT_ROOT / f"results/brisc2025/iou_evaluation/test"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"results_class_{args.target_class}.json"
    with open(out_file, "w") as f:
        json.dump({
            "args": vars(args), 
            "target_class_name": CLASS_NAMES[args.target_class],
            "results": summary
        }, f, indent=4)
    print(f"[INFO] Results saved to {out_file}")


if __name__ == "__main__":
    main()
