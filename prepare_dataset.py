import os
import shutil
import random
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple
import albumentations as A
from concurrent.futures import ThreadPoolExecutor

class AugmentationProcessor:
    """
    Processes the Brain Stroke CT dataset by:
    1. Splitting 20% of raw data into val/ (original images, converted to RGB)
    2. Augmenting ALL images in train/ equally (fixed factor) to avoid shortcut learning.
    3. Ensuring all images are saved as 3-channel RGB.
    4. Using BORDER_REPLICATE for augmentations.
    """
    
    def __init__(self, base_path: str, output_path: str, workers: int = 8, val_split: float = 0.2, aug_factor: int = 2):
        """
        Initialize the AugmentationProcessor.
        
        Args:
            base_path: Path to the original dataset
            output_path: Path to save the new dataset
            workers: Number of worker threads
            val_split: Fraction of data to split into validation (default 0.2 = 20%)
            aug_factor: Number of augmented images to generate per original training image
        """
        self.base_path = Path(base_path)
        self.output_path = Path(output_path)
        self.max_workers = workers
        self.val_split = val_split
        self.aug_factor = aug_factor
        self.class_dirs = ['Normal', 'Bleeding', 'Ischemia']
        self.augmentation_pipeline = None
        self._define_augmentations()
    
    def _define_augmentations(self) -> None:
        """
        Define the augmentation pipeline using albumentations.
        Uses BORDER_REPLICATE to avoid artificial black corners/shortcuts.
        """
        self.augmentation_pipeline = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.75, border_mode=cv2.BORDER_REPLICATE),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=0,
                p=0.75,
                border_mode=cv2.BORDER_REPLICATE
            ),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            A.RandomScale(scale_limit=0.1, p=0.75),
        ])
    
    def run(self) -> None:
        """
        Main pipeline to process the dataset.
        """
        print("=" * 80)
        print("REFACTORED STROKE CT DATASET PROCESSING PIPELINE")
        print("=" * 80)
        
        # Step 1: Count images in each class
        class_counts = self._count_images()
        print("\n[STEP 1] Original Dataset Statistics:")
        for class_name, count in class_counts.items():
            print(f"  {class_name}: {count} images")
        
        # Step 2: Create output directory structure
        if self.output_path.exists():
            print(f"\n[INFO] Removing existing processed data at {self.output_path}")
            shutil.rmtree(self.output_path)
            
        self._create_output_structure()
        print(f"\n[STEP 2] Output Directory Structure Created at {self.output_path}")
        
        # Step 3: Split each class into train (80%) and val (20%)
        print(f"\n[STEP 3] Splitting Data: {int((1-self.val_split)*100)}% Train / {int(self.val_split*100)}% Val")
        self._split_and_save_val()
        
        # Step 4: Process and Augment Training Data (Uniformly for all classes)
        print(f"\n[STEP 4] Processing and Augmenting Training Data (aug_factor={self.aug_factor} for ALL classes):")
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [
                executor.submit(self._process_training_class, class_name)
                for class_name in self.class_dirs
            ]
            for future in futures:
                future.result()
        
        # Step 5: Print final summary
        self._print_summary()
        print("\n" + "=" * 80)
        print("DATASET PROCESSING COMPLETE")
        print("=" * 80)
    
    def _count_images(self) -> Dict[str, int]:
        counts = {}
        for class_name in self.class_dirs:
            class_path = self.base_path / class_name / 'PNG'
            image_files = list(class_path.glob('*.png'))
            counts[class_name] = len(image_files)
        return counts
    
    def _create_output_structure(self) -> None:
        for split in ['train', 'val']:
            for class_name in self.class_dirs:
                (self.output_path / split / class_name).mkdir(parents=True, exist_ok=True)
    
    def _split_and_save_val(self) -> None:
        """Split 20% to val, ensure RGB and save."""
        for class_name in self.class_dirs:
            source_dir = self.base_path / class_name / 'PNG'
            val_dir = self.output_path / 'val' / class_name
            
            all_images = sorted(list(source_dir.glob('*.png')))
            random.seed(42)
            random.shuffle(all_images)
            
            val_count = int(len(all_images) * self.val_split)
            val_images = all_images[:val_count]
            
            for img_path in val_images:
                img = cv2.imread(str(img_path))
                if img is None: continue
                # Ensure 3-channel RGB
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
                # Save as BGR for cv2.imwrite
                cv2.imwrite(str(val_dir / img_path.name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            
    def _process_training_class(self, class_name: str) -> None:
        """
        Process training images: save original as RGB and generate uniform augmentations.
        """
        source_dir = self.base_path / class_name / 'PNG'
        train_dir = self.output_path / 'train' / class_name
        
        all_images = sorted(list(source_dir.glob('*.png')))
        random.seed(42)
        random.shuffle(all_images)
        
        val_count = int(len(all_images) * self.val_split)
        train_images = all_images[val_count:]
        
        print(f"  Processing {class_name}: {len(train_images)} original images...")
        
        for img_path in train_images:
            img = cv2.imread(str(img_path))
            if img is None: continue
            
            # Ensure 3-channel RGB
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 1. Save original as RGB
            cv2.imwrite(str(train_dir / img_path.name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            
            # 2. Generate augmented versions (UNIFORM for all classes)
            for i in range(self.aug_factor):
                augmented = self.augmentation_pipeline(image=img)['image']
                aug_name = f"{img_path.stem}_aug_{i}.png"
                cv2.imwrite(str(train_dir / aug_name), cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))
    
    def _print_summary(self) -> None:
        print(f"\n[STEP 5] Final Dataset Summary:")
        for split in ['train', 'val']:
            print(f"\n  {split.upper()} SET:")
            total = 0
        for class_name in self.class_dirs:
            count = len(list((self.output_path / split / class_name).glob('*.png')))
            total += count
            print(f"    {class_name}: {count} images")
        print(f"    Total: {total}")

def main():
    base_path = '/root/kiet/fun/dataset/Brain_Stroke_CT_Dataset'
    output_path = '/root/kiet/fun/preprocessed_dataset' # New output directory
    
    # workers=16 for speed, aug_factor=2 (every image in train becomes 1 original + 2 augmented = 3 total)
    processor = AugmentationProcessor(base_path, output_path, workers=16, val_split=0.2, aug_factor=2)
    processor.run()

if __name__ == '__main__':
    main()
