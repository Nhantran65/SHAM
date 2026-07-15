"""
Per-dataset adapters for the explainability-aware metrics pipeline.

Each adapter builds a *self-consistent* evaluation subset (positives that carry a
ground-truth mask + matched negatives), loads images/masks, exposes the frozen
(alpha*, tau) pair and the SHAP background drawn from the TRAIN split (never from
the evaluated subset).

Label spaces
------------
All metrics are computed in an "eval label space":
  - brain_stroke : {0: normal, 1: stroke}      (model is 3-class -> collapsed)
  - brats2020    : {0: no_tumor, 1: has_tumor}
  - isles2022    : {0: negative, 1: lesion}
  - brisc2025    : {0: glioma, 1: meningioma, 2: pituitary, 3: no_tumor}

`raw_pred_class` is the model argmax in its native space; `y_pred_eval` is the
collapsed prediction in the eval space. SHAM is always generated against
`raw_pred_class`; TP/FP/FN are counted in the eval space.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.model import get_target_layer, load_model
from src.core.sham import create_sham_explainer
from src.utils.io_utils import load_config

MODEL_CFG_PATH = PROJECT_ROOT / "configs/model.yaml"
TARGET_SIZE = (224, 224)


@dataclass
class EvalRecord:
    image_id: str
    image_path: str
    mask_path: Optional[str]   # None for negatives / no-mask classes
    y_true: int                # eval label space
    needs_iou: bool            # True only for lesion (C+) classes


def _read_alpha_star(dataset_dir: str) -> tuple[float, str]:
    """Read the frozen alpha* from the canonical ConvNeXt optimization json.

    Explicitly the `results/<ds>/sham_optimization/optimization_results.json`
    path -- NOT resnet101/ and NOT sham_optimization_deprecated/.
    """
    import json
    path = PROJECT_ROOT / "results" / dataset_dir / "sham_optimization" / "optimization_results.json"
    with open(path) as f:
        data = json.load(f)
    if data.get("model") != "convnext_base":
        raise RuntimeError(f"{path} is not the ConvNeXt canonical optimization result (model={data.get('model')}).")
    return round(float(data["optimal_alpha"]), 4), str(path.relative_to(PROJECT_ROOT))


class BaseAdapter:
    name: str
    dataset_dir: str              # folder under results/ and for the alpha json
    config_path: str
    weights_key: str
    num_classes: int
    positive_classes: list[int]   # eval-space class ids in C+
    class_names: dict[int, str]   # eval-space names
    tau: float
    tau_src: str

    def __init__(self):
        self.model_cfg = load_config(str(MODEL_CFG_PATH))
        self.dataset_cfg = load_config(str(PROJECT_ROOT / self.config_path))
        self.gamma = float(self.model_cfg.get("sham", {}).get("gamma_correction", 0.9))
        self.alpha, self.alpha_src = _read_alpha_star(self.dataset_dir)

    # ---- transform (replicates each dataset's canonical preprocessing) ----
    def make_transform(self):
        norm = self.dataset_cfg.get("normalization", {})
        mean = norm.get("mean", [0.485, 0.456, 0.406])
        std = norm.get("std", [0.229, 0.224, 0.225])
        if len(mean) == 1:
            mean, std = mean * 3, std * 3
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(TARGET_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    # ---- model ----
    def load_model_and_layer(self, device):
        weights_path = str(PROJECT_ROOT / self.model_cfg["weights"][self.weights_key])
        model = load_model(
            model_name=self.model_cfg["model_name"],
            num_classes=self.num_classes,
            weights_path=weights_path,
            device=str(device),
        )
        model.eval()
        target_layer = get_target_layer(model, self.model_cfg["model_name"])
        return model, target_layer

    # ---- prediction collapse (override in brain_stroke) ----
    def collapse(self, raw_pred_class: int) -> int:
        return raw_pred_class

    # ---- background / subset / loaders: implemented per dataset ----
    def build_background(self, n_bg: int, seed: int, transform) -> torch.Tensor:
        raise NotImplementedError

    def collect_subset(self, seed: int, n_per_class: int, split: str = "test") -> list[EvalRecord]:
        raise NotImplementedError

    def load_image_rgb(self, rec: EvalRecord) -> Optional[np.ndarray]:
        raise NotImplementedError

    def load_mask(self, rec: EvalRecord) -> Optional[np.ndarray]:
        raise NotImplementedError

    def background_split(self) -> str:
        return "train"


# ---------------------------------------------------------------------------
# Helpers shared by image-file datasets
# ---------------------------------------------------------------------------

def _sample_sorted(items: list, n: int, seed: int) -> list:
    """Deterministic selection: sort then seeded-sample (reproducible)."""
    items = sorted(items)
    if len(items) <= n:
        return items
    return random.Random(seed).sample(items, n)


def _load_binary_mask_file(mask_path: str) -> Optional[np.ndarray]:
    raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return None
    resized = cv2.resize(raw, (TARGET_SIZE[1], TARGET_SIZE[0]), interpolation=cv2.INTER_NEAREST)
    return (resized > 0).astype(np.float32)


# ---------------------------------------------------------------------------
# brain_stroke (3-class model, binary eval)
# ---------------------------------------------------------------------------

class BrainStrokeAdapter(BaseAdapter):
    name = "brain_stroke"
    dataset_dir = "brain_stroke"
    config_path = "configs/datasets/brain_stroke.yaml"
    weights_key = "brain_stroke_best"
    num_classes = 3
    positive_classes = [1]
    class_names = {0: "normal", 1: "stroke"}
    tau = 0.5
    tau_src = "brain_stroke/evaluate_iou_by_class.py arg default (canonical evaluation)"

    EXT = PROJECT_ROOT / "datasets/brain_stroke/external_test"
    TRAIN = PROJECT_ROOT / "datasets/brain_stroke/processed/train"

    def collapse(self, raw_pred_class: int) -> int:
        # normal=0 -> 0 ; bleeding=1 / ischemia=2 -> stroke=1
        return 0 if raw_pred_class == 0 else 1

    def _load_gray_rgb(self, path: str) -> Optional[np.ndarray]:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    def collect_subset(self, seed: int, n_per_class: int, split: str = "test") -> list[EvalRecord]:
        if split == "val":
            return self._collect_processed_subset(self.TRAIN.parent / "val", seed, n_per_class)
        if split != "test":
            raise ValueError(f"brain_stroke supports split='test' or 'val', got {split!r}.")

        import pandas as pd
        df = pd.read_csv(self.EXT / "labels.csv")
        imgs, masks = self.EXT / "images", self.EXT / "masks"
        records: list[EvalRecord] = []

        # positives (stroke==1) that HAVE a mask
        pos_ids = []
        for img_id in df[df["Stroke"] == 1]["image_id"].astype(str):
            if (imgs / f"{img_id}.png").exists() and (masks / f"{img_id}.png").exists():
                pos_ids.append(img_id)
        for img_id in _sample_sorted(pos_ids, n_per_class, seed):
            records.append(EvalRecord(f"bs_{img_id}", str(imgs / f"{img_id}.png"),
                                      str(masks / f"{img_id}.png"), 1, True))

        # negatives (normal==0)
        neg_ids = [i for i in df[df["Stroke"] == 0]["image_id"].astype(str)
                   if (imgs / f"{i}.png").exists()]
        for img_id in _sample_sorted(neg_ids, n_per_class, seed):
            records.append(EvalRecord(f"bs_{img_id}", str(imgs / f"{img_id}.png"), None, 0, False))
        return records

    def _collect_processed_subset(self, root: Path, seed: int, n_per_class: int) -> list[EvalRecord]:
        records: list[EvalRecord] = []
        pos = []
        for cls_name in ("Bleeding", "Ischemia"):
            img_dir = root / cls_name
            mask_dir = root / "masks" / cls_name
            for img_path in img_dir.glob("*.png"):
                mask_path = mask_dir / img_path.name
                if mask_path.exists():
                    pos.append((f"{cls_name}_{img_path.stem}", str(img_path), str(mask_path)))
        for image_id, ip, mp in _sample_sorted(pos, n_per_class, seed):
            records.append(EvalRecord(f"bs_{image_id}", ip, mp, 1, True))

        neg = [(f"Normal_{p.stem}", str(p)) for p in (root / "Normal").glob("*.png")]
        for image_id, ip in _sample_sorted(neg, n_per_class, seed):
            records.append(EvalRecord(f"bs_{image_id}", ip, None, 0, False))
        return records

    def load_image_rgb(self, rec: EvalRecord):
        return self._load_gray_rgb(rec.image_path)

    def load_mask(self, rec: EvalRecord):
        return _load_binary_mask_file(rec.mask_path) if rec.mask_path else None

    def build_background(self, n_bg: int, seed: int, transform) -> torch.Tensor:
        paths = []
        for cls in ("Bleeding", "Ischemia", "Normal"):
            paths.extend(str(p) for p in (self.TRAIN / cls).glob("*.png"))
        chosen = _sample_sorted(paths, n_bg, seed)
        tensors = [transform(self._load_gray_rgb(p)) for p in chosen if self._load_gray_rgb(p) is not None]
        return torch.stack(tensors)


# ---------------------------------------------------------------------------
# brats2020 (binary, HDF5)
# ---------------------------------------------------------------------------

class Brats2020Adapter(BaseAdapter):
    name = "brats2020"
    dataset_dir = "brats2020"
    config_path = "configs/datasets/brats2020.yaml"
    weights_key = "brats2020_best"
    num_classes = 2
    positive_classes = [1]
    class_names = {0: "no_tumor", 1: "has_tumor"}
    tau = 0.4
    tau_src = "brats2020/evaluate_iou_by_class.py:34 _IOU_THRESHOLD"

    def __init__(self):
        super().__init__()
        self.use_channel = int(self.dataset_cfg.get("processing", {}).get("use_channel", 1))

    def _h5_image_rgb(self, h5_path: str):
        import h5py
        with h5py.File(h5_path, "r") as f:
            img = f["image"][:]
        ch = img[:, :, self.use_channel].astype(np.float32)
        mn, mx = float(ch.min()), float(ch.max())
        ch = (ch - mn) / (mx - mn) if mx > mn else np.zeros_like(ch)
        gray = (ch * 255.0).clip(0, 255).astype(np.uint8)
        return np.stack([gray, gray, gray], axis=-1)

    def _h5_mask(self, h5_path: str):
        import h5py
        with h5py.File(h5_path, "r") as f:
            m = f["mask"][:]
        binary = (m.sum(axis=2) > 0).astype(np.uint8)
        if binary.shape != TARGET_SIZE:
            binary = cv2.resize(binary, (TARGET_SIZE[1], TARGET_SIZE[0]), interpolation=cv2.INTER_NEAREST)
        return (binary > 0).astype(np.float32)

    def _split_dataset(self, split: str):
        from src.core.brats2020_loader import get_brats2020_dataloaders
        train_loader, val_loader, test_loader = get_brats2020_dataloaders(
            dataset_config_path=str(PROJECT_ROOT / self.config_path), batch_size=1)
        loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
        if split not in loaders:
            raise ValueError(f"brats2020 supports split={list(loaders)}, got {split!r}.")
        return loaders[split].dataset

    def collect_subset(self, seed: int, n_per_class: int, split: str = "test") -> list[EvalRecord]:
        ds = self._split_dataset(split)
        df, hdf5_dir = ds.df, ds.hdf5_dir

        def paths_for(target):
            out = []
            for _, row in df[df["target"] == target].iterrows():
                stem = f"volume_{int(row['volume'])}_slice_{int(row['slice'])}"
                p = hdf5_dir / f"{stem}.h5"
                if p.exists():
                    out.append((stem, str(p)))
            return out

        records: list[EvalRecord] = []
        for stem, p in _sample_sorted(paths_for(1), n_per_class, seed):
            records.append(EvalRecord(stem, p, p, 1, True))         # mask in same h5
        for stem, p in _sample_sorted(paths_for(0), n_per_class, seed):
            records.append(EvalRecord(stem, p, None, 0, False))
        return records

    def load_image_rgb(self, rec: EvalRecord):
        return self._h5_image_rgb(rec.image_path)

    def load_mask(self, rec: EvalRecord):
        return self._h5_mask(rec.image_path) if rec.needs_iou else None

    def build_background(self, n_bg: int, seed: int, transform) -> torch.Tensor:
        from src.core.brats2020_loader import get_brats2020_dataloaders
        train_loader, _, _ = get_brats2020_dataloaders(
            dataset_config_path=str(PROJECT_ROOT / self.config_path), batch_size=1)
        ds = train_loader.dataset
        paths = []
        for _, row in ds.df.iterrows():
            p = ds.hdf5_dir / f"volume_{int(row['volume'])}_slice_{int(row['slice'])}.h5"
            if p.exists():
                paths.append(str(p))
        chosen = _sample_sorted(paths, n_bg, seed)
        return torch.stack([transform(self._h5_image_rgb(p)) for p in chosen])


# ---------------------------------------------------------------------------
# isles2022 (binary, color png via stratified loader)
# ---------------------------------------------------------------------------

class Isles2022Adapter(BaseAdapter):
    name = "isles2022"
    dataset_dir = "isles2022"
    config_path = "configs/datasets/isles2022_stratified.yaml"
    weights_key = "isles2022_stratified_best"
    num_classes = 2
    positive_classes = [1]
    class_names = {0: "negative", 1: "lesion"}
    tau = 0.25
    tau_src = "isles2022/evaluate_iou_by_class.py:33 _IOU_THRESHOLD"

    def _loaders(self):
        from src.core.isles2022_loader import get_isles2022_stratified_dataloaders
        return get_isles2022_stratified_dataloaders(
            dataset_config_path=str(PROJECT_ROOT / self.config_path), batch_size=1)

    def _load_color_rgb(self, path: str):
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None

    def collect_subset(self, seed: int, n_per_class: int, split: str = "test") -> list[EvalRecord]:
        train_loader, val_loader, test_loader = self._loaders()
        loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
        if split not in loaders:
            raise ValueError(f"isles2022 supports split={list(loaders)}, got {split!r}.")
        ds = loaders[split].dataset
        root = ds.dataset_root
        records: list[EvalRecord] = []

        pos = []
        for _, row in ds.df[ds.df["label"] == 1].iterrows():
            ip, mp = root / row["image_path"], root / row["mask_path"]
            if ip.exists() and mp.exists():
                pos.append((Path(row["image_path"]).stem, str(ip), str(mp)))
        for stem, ip, mp in _sample_sorted(pos, n_per_class, seed):
            records.append(EvalRecord(stem, ip, mp, 1, True))

        neg = []
        for _, row in ds.df[ds.df["label"] == 0].iterrows():
            ip = root / row["image_path"]
            if ip.exists():
                neg.append((Path(row["image_path"]).stem, str(ip)))
        for stem, ip in _sample_sorted(neg, n_per_class, seed):
            records.append(EvalRecord(stem, ip, None, 0, False))
        return records

    def load_image_rgb(self, rec: EvalRecord):
        return self._load_color_rgb(rec.image_path)

    def load_mask(self, rec: EvalRecord):
        return _load_binary_mask_file(rec.mask_path) if rec.mask_path else None

    def build_background(self, n_bg: int, seed: int, transform) -> torch.Tensor:
        train_loader, _, _ = self._loaders()
        ds = train_loader.dataset
        root = ds.dataset_root
        paths = [str(root / row["image_path"]) for _, row in ds.df.iterrows()
                 if (root / row["image_path"]).exists()]
        chosen = _sample_sorted(paths, n_bg, seed)
        tensors = [transform(self._load_color_rgb(p)) for p in chosen if self._load_color_rgb(p) is not None]
        return torch.stack(tensors)


# ---------------------------------------------------------------------------
# brisc2025 (4-class, color jpg)
# ---------------------------------------------------------------------------

class Brisc2025Adapter(BaseAdapter):
    name = "brisc2025"
    dataset_dir = "brisc2025"
    config_path = "configs/datasets/brisc2025.yaml"
    weights_key = "brisc2025_best"
    num_classes = 4
    positive_classes = [0, 1, 2]                       # glioma, meningioma, pituitary
    class_names = {0: "glioma", 1: "meningioma", 2: "pituitary", 3: "no_tumor"}
    tau = 0.5
    tau_src = "brisc2025/evaluate_iou_by_class.py:32 _IOU_THRESHOLD"

    _CLS_FROM_TAG = {"_gl_": 0, "_me_": 1, "_pi_": 2}

    def _seg(self):
        return PROJECT_ROOT / self.dataset_cfg["segmentation_path"]

    def _cls(self):
        return PROJECT_ROOT / self.dataset_cfg["classification_path"]

    def _load_color_rgb(self, path: str):
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None

    def collect_subset(self, seed: int, n_per_class: int, split: str = "test") -> list[EvalRecord]:
        seg = self._seg()
        if split == "val":
            from sklearn.model_selection import train_test_split

            train_imgs_dir = seg / "train/images"
            masks_dir = seg / "train/masks"
            all_train = sorted(train_imgs_dir.glob("*.jpg"))
            if not all_train:
                raise RuntimeError(f"No BRISC train segmentation images found in {train_imgs_dir}")

            def cls_token(path: Path) -> str:
                for tag in self._CLS_FROM_TAG:
                    if tag in path.name:
                        return tag
                return "unknown"

            val_ratio = float(self.dataset_cfg.get("val_split", 0.2))
            _, candidate_files = train_test_split(
                all_train,
                test_size=val_ratio,
                random_state=seed,
                stratify=[cls_token(p) for p in all_train],
            )
        elif split == "test":
            imgs_dir, masks_dir = seg / "test/images", seg / "test/masks"
            candidate_files = sorted(imgs_dir.glob("*.jpg"))
        else:
            raise ValueError(f"brisc2025 supports split='test' or 'val', got {split!r}.")

        per_cls: dict[int, list] = {0: [], 1: [], 2: []}
        for img_path in candidate_files:
            fname = img_path.name
            cls = next((c for tag, c in self._CLS_FROM_TAG.items() if tag in fname), None)
            if cls is None:
                continue
            mask_path = masks_dir / f"{img_path.stem}.png"
            if mask_path.exists():
                per_cls[cls].append((img_path.stem, str(img_path), str(mask_path)))

        records: list[EvalRecord] = []
        for cls, items in per_cls.items():
            for stem, ip, mp in _sample_sorted(items, n_per_class, seed):
                records.append(EvalRecord(stem, ip, mp, cls, True))

        if split == "val":
            return records

        # no_tumor negatives (eval class 3)
        nt_dir = self._cls() / "test/no_tumor"
        nt = [(p.stem, str(p)) for p in nt_dir.glob("*.jpg")] if nt_dir.exists() else []
        for stem, ip in _sample_sorted(nt, n_per_class, seed):
            records.append(EvalRecord(stem, ip, None, 3, False))
        return records

    def load_image_rgb(self, rec: EvalRecord):
        return self._load_color_rgb(rec.image_path)

    def load_mask(self, rec: EvalRecord):
        return _load_binary_mask_file(rec.mask_path) if rec.mask_path else None

    def build_background(self, n_bg: int, seed: int, transform) -> torch.Tensor:
        train = self._cls() / "train"
        paths = []
        for cls in ("glioma", "meningioma", "pituitary", "no_tumor"):
            d = train / cls
            if d.exists():
                paths.extend(str(p) for p in d.glob("*.jpg"))
        chosen = _sample_sorted(paths, n_bg, seed)
        tensors = [transform(self._load_color_rgb(p)) for p in chosen if self._load_color_rgb(p) is not None]
        return torch.stack(tensors)


_ADAPTERS = {
    "brain_stroke": BrainStrokeAdapter,
    "brats2020": Brats2020Adapter,
    "isles2022": Isles2022Adapter,
    "brisc2025": Brisc2025Adapter,
}


def get_adapter(name: str) -> BaseAdapter:
    if name not in _ADAPTERS:
        raise ValueError(f"Unknown dataset '{name}'. Choices: {list(_ADAPTERS)}")
    return _ADAPTERS[name]()


__all__ = ["EvalRecord", "BaseAdapter", "get_adapter", "create_sham_explainer"]
