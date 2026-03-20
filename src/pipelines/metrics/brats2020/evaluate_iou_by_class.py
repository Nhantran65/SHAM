import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torchvision.transforms as transforms
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.brats2020_loader import get_brats2020_dataloaders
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

CLASS_NAMES = {0: "No Tumor", 1: "Has Tumor"}
_IOU_THRESHOLD = 0.4  # binarize threshold for IoU computation (best.txt: ConvNeXt)


def _normalize_to_uint8(image_2d: np.ndarray) -> np.ndarray:
    image_2d = image_2d.astype(np.float32)
    mn, mx = float(image_2d.min()), float(image_2d.max())
    if mx > mn: image_2d = (image_2d - mn) / (mx - mn)
    else: image_2d = np.zeros_like(image_2d, dtype=np.float32)
    return (image_2d * 255.0).clip(0, 255).astype(np.uint8)


def load_brats_image_rgb(h5_path: str, use_channel: int) -> np.ndarray:
    with h5py.File(h5_path, "r") as f: image_4ch = f["image"][:]
    gray = _normalize_to_uint8(image_4ch[:, :, use_channel])
    return np.stack([gray, gray, gray], axis=-1)


def load_brats_binary_mask(h5_path: str, target_size=(224, 224)) -> np.ndarray | None:
    try:
        with h5py.File(h5_path, "r") as f: mask_3ch = f["mask"][:]
        binary = (mask_3ch.sum(axis=2) > 0).astype(np.uint8)
        if binary.shape != target_size:
            binary = cv2.resize(binary, (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST)
        return (binary > 0).astype(np.uint8)
    except: return None


def collect_brats_samples(dataset_config_path: str, split: str, num_images: int, target_class: int, seed: int) -> list[str]:
    _, val_loader, test_loader = get_brats2020_dataloaders(dataset_config_path=dataset_config_path, batch_size=1)
    dataset = {"val": val_loader.dataset, "test": test_loader.dataset}[split]
    df, hdf5_dir = dataset.df, dataset.hdf5_dir
    target_df = df[df["target"] == target_class].copy()
    paths = [str(hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5") for _, row in target_df.iterrows() if (hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5").exists()]
    return random.Random(seed).sample(paths, min(num_images, len(paths)))


def collect_brats_background(dataset_config_path: str, num_background: int, seed: int, use_channel: int, transform) -> torch.Tensor:
    train_loader, _, _ = get_brats2020_dataloaders(dataset_config_path=dataset_config_path, batch_size=1)
    ds = train_loader.dataset
    all_paths = [str(ds.hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5") for _, row in ds.df.iterrows() if (ds.hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5").exists()]
    chosen = random.Random(seed).sample(all_paths, min(num_background, len(all_paths)))
    return torch.stack([transform(load_brats_image_rgb(p, use_channel)) for p in chosen])


def calculate_shap_with_cpu_fallback(explainer, img_tensor, pred_class, device):
    try:
        heatmap = calculate_shap(explainer, img_tensor, pred_class, device)
        if np.abs(heatmap).max() > 1e-8: return heatmap, True
    except: pass
    try:
        cpu = torch.device("cpu")
        heatmap = calculate_shap(explainer, img_tensor.cpu(), pred_class, cpu)
        return heatmap, np.abs(heatmap).max() > 1e-8
    except: return np.zeros((224, 224), dtype=np.float32), False


def parse_args():
    parser = argparse.ArgumentParser(description="IoU Evaluation for BraTS2020")
    parser.add_argument("--num_images", type=int, default=50)
    parser.add_argument("--target_class", type=int, default=1, help="0: No Tumor, 1: Has Tumor")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=_IOU_THRESHOLD)
    parser.add_argument("--num_background", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for results")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dataset_cfg = load_config(str(PROJECT_ROOT / "configs/datasets/brats2020.yaml"))
    model_cfg = load_config(str(PROJECT_ROOT / "configs/model.yaml"))
    use_channel = int(dataset_cfg.get("processing", {}).get("use_channel", 1))
    norm = dataset_cfg.get("normalization", {})
    mean, std = norm.get("mean", [0.449]), norm.get("std", [0.226])
    transform = transforms.Compose([transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
                                     transforms.Normalize(mean=(mean*3) if len(mean)==1 else mean,
                                                           std=(std*3) if len(std)==1 else std)])
    paths = collect_brats_samples(str(PROJECT_ROOT / "configs/datasets/brats2020.yaml"), args.split, args.num_images, args.target_class, args.seed)
    print(f"[INFO] Evaluating {len(paths)} samples for {args.split} (Class: {CLASS_NAMES[args.target_class]})")
    model = load_model(model_name=model_cfg["model_name"], num_classes=dataset_cfg["num_classes"],
                       weights_path=str(PROJECT_ROOT / model_cfg["weights"]["brats2020_best"]), device=str(device))
    model.eval()
    target_layer = get_target_layer(model, model_cfg["model_name"])
    bg_tensor = collect_brats_background(str(PROJECT_ROOT / "configs/datasets/brats2020.yaml"), args.num_background, args.seed, use_channel, transform).to(device)
    explainer = create_sham_explainer(model, bg_tensor, device)
    
    results = {"gradcam": [], "shap": [], "sham": []}
    for h5_p in tqdm(paths, desc="Evaluating"):
        img_rgb = load_brats_image_rgb(h5_p, use_channel)
        img_tensor = transform(img_rgb).unsqueeze(0).to(device)
        mask_np = load_brats_binary_mask(h5_p)
        if mask_np is None: continue
        with torch.no_grad(): pred_class = int(torch.argmax(model(img_tensor), dim=1).item())
        h_gc = calculate_gradcam(model, img_tensor, pred_class, target_layer, device)
        h_s, shap_ok = calculate_shap_with_cpu_fallback(explainer, img_tensor, pred_class, device)
        h_sham = calculate_sham(h_gc, h_s, alpha=args.alpha if shap_ok else 1.0, gamma=float(model_cfg.get("sham", {}).get("gamma_correction", 0.9)), denoise_threshold=0.0)
        results["gradcam"].append(calculate_iou(h_gc, mask_np, threshold=args.threshold))
        results["shap"].append(calculate_iou(np.maximum(h_s, 0), mask_np, threshold=args.threshold))
        results["sham"].append(calculate_iou(h_sham, mask_np, threshold=args.threshold))

    summary = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in results.items()}
    print("\n" + "="*40 + f"\nBraTS2020 IoU Results (Split: {args.split}, Target: {CLASS_NAMES[args.target_class]})\n" + "="*40)
    for m, s in summary.items(): print(f"{m.upper():<10}: {s['mean']:.4f} ± {s['std']:.4f}")
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = PROJECT_ROOT / f"results/brats2020/iou_evaluation/{args.split}"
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
