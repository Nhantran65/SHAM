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

from src.core.isles2022_loader import get_isles2022_stratified_dataloaders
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

CLASS_NAMES = {0: "No Stroke", 1: "Stroke"}
_IOU_THRESHOLD = 0.25  # binarize threshold for IoU computation (best.txt: ConvNeXt)


def collect_isles_samples(dataset_config_path: str, split: str, num_images: int, target_class: int, seed: int) -> list[tuple[str, str]]:
    _, val_loader, test_loader = get_isles2022_stratified_dataloaders(dataset_config_path=dataset_config_path, batch_size=1)
    dataset = {"val": val_loader.dataset, "test": test_loader.dataset}[split]
    df = dataset.df
    root = dataset.dataset_root
    pairs = []
    for _, row in df[df["label"] == target_class].iterrows():
        img_path, mask_path = root / row["image_path"], root / row["mask_path"]
        if img_path.exists() and mask_path.exists():
            pairs.append((str(img_path), str(mask_path)))
    if not pairs:
        raise RuntimeError(f"No ISLES2022 samples found for class {target_class}.")
    return random.Random(seed).sample(pairs, min(num_images, len(pairs)))


def collect_isles_background(dataset_config_path: str, num_background: int, seed: int, transform) -> torch.Tensor:
    train_loader, _, _ = get_isles2022_stratified_dataloaders(dataset_config_path=dataset_config_path, batch_size=1)
    dataset = train_loader.dataset
    root = dataset.dataset_root
    all_paths = [str(root / row["image_path"]) for _, row in dataset.df.iterrows() if (root / row["image_path"]).exists()]
    chosen = random.Random(seed).sample(all_paths, min(num_background, len(all_paths)))
    tensors = []
    for path in chosen:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None: continue
        tensors.append(transform(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return torch.stack(tensors)


def calculate_shap_with_cpu_fallback(explainer, img_tensor, pred_class, device):
    try:
        heatmap = calculate_shap(explainer, img_tensor, pred_class, device)
        if np.abs(heatmap).max() > 1e-8: return heatmap, True
    except Exception as e:
        print(f"  [WARN] SHAP GPU fail: {e}")
    try:
        print("  [INFO] Attempting SHAP CPU fallback...")
        cpu = torch.device("cpu")
        heatmap = calculate_shap(explainer, img_tensor.cpu(), pred_class, cpu)
        return heatmap, np.abs(heatmap).max() > 1e-8
    except Exception as e:
        print(f"  [ERROR] SHAP CPU fallback failed: {e}")
        return np.zeros((224, 224), dtype=np.float32), False


def parse_args():
    parser = argparse.ArgumentParser(description="IoU Evaluation for ISLES2022")
    parser.add_argument("--num_images", type=int, default=50)
    parser.add_argument("--target_class", type=int, default=1, help="0: No Stroke, 1: Stroke")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--threshold", type=float, default=_IOU_THRESHOLD)
    parser.add_argument("--num_background", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for results")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dataset_config_path = str(PROJECT_ROOT / "configs/datasets/isles2022_stratified.yaml")
    dataset_cfg = load_config(dataset_config_path)
    model_cfg = load_config(str(PROJECT_ROOT / "configs/model.yaml"))
    gamma = float(model_cfg.get("sham", {}).get("gamma_correction", 0.9))

    norm = dataset_cfg.get("normalization", {})
    transform = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((224, 224)),
        transforms.ToTensor(), transforms.Normalize(mean=norm.get("mean", [0.485, 0.456, 0.406]), 
                                                      std=norm.get("std", [0.229, 0.224, 0.225])),
    ])

    pairs = collect_isles_samples(dataset_config_path, args.split, args.num_images, args.target_class, args.seed)
    print(f"[INFO] Evaluating {len(pairs)} samples for {args.split} (Class: {CLASS_NAMES[args.target_class]})")

    weights_path = str(PROJECT_ROOT / model_cfg["weights"]["isles2022_stratified_best"])
    model = load_model(model_name=model_cfg["model_name"], num_classes=dataset_cfg["num_classes"],
                       weights_path=weights_path, device=str(device))
    model.eval()
    target_layer = get_target_layer(model, model_cfg["model_name"])

    bg_tensor = collect_isles_background(dataset_config_path, args.num_background, args.seed, transform).to(device)
    explainer = create_sham_explainer(model, bg_tensor, device)
    print(f"[INFO] SHAP initialized with {len(bg_tensor)} background samples.")

    results = {"gradcam": [], "shap": [], "sham": []}
    for img_p, mask_p in tqdm(pairs, desc="Evaluating"):
        img_bgr = cv2.imread(img_p, cv2.IMREAD_COLOR)
        if img_bgr is None: continue
        img_tensor = transform(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        mask_raw = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
        mask_np = (cv2.resize(mask_raw, (224, 224), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)

        with torch.no_grad(): pred_class = int(torch.argmax(model(img_tensor), dim=1).item())
        h_gc = calculate_gradcam(model, img_tensor, pred_class, target_layer, device)
        h_s, shap_ok = calculate_shap_with_cpu_fallback(explainer, img_tensor, pred_class, device)
        h_sham = calculate_sham(h_gc, h_s, alpha=args.alpha if shap_ok else 1.0, gamma=gamma, denoise_threshold=0.0)

        results["gradcam"].append(calculate_iou(h_gc, mask_np, threshold=args.threshold))
        results["shap"].append(calculate_iou(np.maximum(h_s, 0), mask_np, threshold=args.threshold))
        results["sham"].append(calculate_iou(h_sham, mask_np, threshold=args.threshold))

    summary = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in results.items()}
    print("\n" + "="*40 + f"\nISLES2022 IoU Results (Split: {args.split}, Target: {CLASS_NAMES[args.target_class]})\n" + "="*40)
    for m, s in summary.items(): print(f"{m.upper():<10}: {s['mean']:.4f} ± {s['std']:.4f}")
    
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = PROJECT_ROOT / f"results/isles2022_stratified/iou_evaluation/{args.split}"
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
