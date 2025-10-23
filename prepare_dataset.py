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
    Processes and balances the Brain Stroke CT dataset by:
    1. Splitting 20% of raw data into val/ (original images, no augmentation)
    2. Augmenting remaining 80% in train/ to balance classes
    """
    
    def __init__(self, base_path: str, output_path: str, workers: int = 2, val_split: float = 0.2):
        """
        Initialize the AugmentationProcessor.
        
        Args:
            base_path: Path to the original dataset
            output_path: Path to save the new dataset
            workers: Number of worker threads
            val_split: Fraction of data to split into validation (default 0.2 = 20%)
        """
        self.base_path = Path(base_path)
        self.output_path = Path(output_path)
        self.max_workers = workers
        self.val_split = val_split
        self.class_dirs = ['Normal', 'Bleeding', 'Ischemia']
        self.augmentation_pipeline = None
        self._define_augmentations()
    
    def _define_augmentations(self) -> None:
        """
        Define the augmentation pipeline using albumentations.
        
        The pipeline includes:
        1. HorizontalFlip(p=0.5)
        2. Rotate(limit=15, p=0.75, border_mode=cv2.BORDER_CONSTANT)
        3. ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=0, p=0.75)
        4. RandomScale (90% - 110%)
        """
        self.augmentation_pipeline = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.75, border_mode=cv2.BORDER_CONSTANT, value=0),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=0,
                p=0.75,
                border_mode=cv2.BORDER_CONSTANT,
                value=0
            ),
            A.RandomScale(scale_limit=0.1, p=0.75),  # 90% - 110% scaling
        ], bbox_params=None)
    
    def run(self) -> None:
        """
        Main pipeline to balance the dataset.
        
        Steps:
        1. Scan source directories and count images per class
        2. Create output directory structure
        3. Split 20% of each class into val/ (original images)
        4. Augment remaining 80% in train/ to reach balanced count
        5. Print summary report
        """
        print("=" * 80)
        print("STROKE CT DATASET BALANCING PIPELINE")
        print("=" * 80)
        
        # Step 1: Count images in each class
        class_counts = self._count_images()
        print("\n[STEP 1] Original Dataset Statistics:")
        for class_name, count in class_counts.items():
            print(f"  {class_name}: {count} images")
        
        # Step 2: Create output directory structure
        self._create_output_structure()
        print(f"\n[STEP 2] Output Directory Structure Created:")
        print(f"  Train: {self.output_path / 'train'}")
        print(f"  Val:   {self.output_path / 'val'}")
        for class_name in self.class_dirs:
            print(f"    - {class_name}/")
        
        # Step 3: Split each class into train (80%) and val (20%)
        print(f"\n[STEP 3] Splitting Data: {int((1-self.val_split)*100)}% Train / {int(self.val_split*100)}% Val")
        train_counts = self._split_train_val(class_counts)
        
        for class_name in self.class_dirs:
            val_count = int(class_counts[class_name] * self.val_split)
            train_raw_count = class_counts[class_name] - val_count
            print(f"  {class_name}:")
            print(f"    Val:       {val_count} images (original, no augmentation)")
            print(f"    Train Raw: {train_raw_count} images (before augmentation)")
        
        # Step 4: Determine target count for balanced training set
        max_train_count = max(train_counts.values())
        print(f"\n[STEP 4] Augmentation Target Count: {max_train_count} images per class")
        
        # Step 5: Augment training data to reach balanced count
        print(f"\n[STEP 5] Augmenting Training Classes with Parallel Processing:")
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._augment_training_class, class_name, max_train_count): class_name
                for class_name in ['Bleeding', 'Ischemia']
            }
            
            for future in futures:
                class_name = futures[future]
                future.result()  # Wait for completion and handle exceptions
                final_count = len(list((self.output_path / 'train' / class_name).glob('*.png')))
                print(f"  ✓ {class_name} (train): {final_count} images")
        
        # Also augment Normal if needed
        normal_final = len(list((self.output_path / 'train' / 'Normal').glob('*.png')))
        if normal_final < max_train_count:
            self._augment_training_class('Normal', max_train_count)
            normal_final = len(list((self.output_path / 'train' / 'Normal').glob('*.png')))
        print(f"  ✓ Normal (train): {normal_final} images")
        
        # Step 6: Print final summary
        self._print_summary()
        print("\n" + "=" * 80)
        print("DATASET BALANCING COMPLETE")
        print("=" * 80)
    
    def _count_images(self) -> Dict[str, int]:
        """Count the number of images in each class directory."""
        counts = {}
        for class_name in self.class_dirs:
            class_path = self.base_path / class_name / 'PNG'
            image_files = list(class_path.glob('*.png'))
            counts[class_name] = len(image_files)
        return counts
    
    def _create_output_structure(self) -> None:
        """Create the output directory structure (train/ and val/)."""
        for split in ['train', 'val']:
            split_path = self.output_path / split
            for class_name in self.class_dirs:
                class_dir = split_path / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
    
    def _split_train_val(self, class_counts: Dict[str, int]) -> Dict[str, int]:
        """
        Split each class into train (80%) and val (20%).
        Val gets original images only, train gets originals for augmentation.
        
        Returns:
            Dictionary with training data counts for each class
        """
        train_counts = {}
        
        for class_name in self.class_dirs:
            total_count = class_counts[class_name]
            val_count = int(total_count * self.val_split)
            train_count = total_count - val_count
            
            source_dir = self.base_path / class_name / 'PNG'
            val_dir = self.output_path / 'val' / class_name
            train_dir = self.output_path / 'train' / class_name
            
            # Get all images and shuffle
            all_images = list(source_dir.glob('*.png'))
            random.shuffle(all_images)
            
            # Split: first 20% to val, rest to train
            val_images = all_images[:val_count]
            train_images = all_images[val_count:]
            
            # Copy val images (original, no augmentation)
            for image_file in val_images:
                dest_file = val_dir / image_file.name
                if not dest_file.exists():
                    shutil.copy2(image_file, dest_file)
            
            # Copy train images (will be augmented)
            for image_file in train_images:
                dest_file = train_dir / image_file.name
                if not dest_file.exists():
                    shutil.copy2(image_file, dest_file)
            
            train_counts[class_name] = train_count
            
        return train_counts
    
    def _augment_training_class(self, class_name: str, target_count: int) -> None:
        """
        Augment training data for a class to reach target count.
        
        Args:
            class_name: Name of the class ('Normal', 'Bleeding', or 'Ischemia')
            target_count: Target number of images for this class
        """
        train_dir = self.output_path / 'train' / class_name
        
        # Get all original images in train directory
        original_images = list(train_dir.glob('*.png'))
        current_count = len(original_images)
        
        # Only augment if we need more images
        if current_count >= target_count:
            return
        
        aug_counter = 1
        
        while current_count < target_count:
            # Select random original image
            random_image_path = random.choice(original_images)
            
            # Load image
            image = cv2.imread(str(random_image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            
            # Apply augmentation
            try:
                augmented = self.augmentation_pipeline(image=image)
                augmented_image = augmented['image']
            except Exception as e:
                print(f"    Warning: Augmentation failed for {random_image_path.name}: {str(e)}")
                continue
            
            # Save augmented image with unique filename
            aug_filename = f"aug_{aug_counter:06d}.png"
            aug_filepath = train_dir / aug_filename
            cv2.imwrite(str(aug_filepath), augmented_image)
            
            aug_counter += 1
            current_count = len(list(train_dir.glob('*.png')))
    
    def _print_summary(self) -> None:
        """Print a summary report of the processed dataset."""
        print(f"\n[STEP 6] Final Dataset Summary:")
        
        print(f"\n  TRAINING SET (80% of original, augmented to balance):")
        train_path = self.output_path / 'train'
        train_total = 0
        for class_name in self.class_dirs:
            class_dir = train_path / class_name
            image_count = len(list(class_dir.glob('*.png')))
            train_total += image_count
            print(f"    {class_name}: {image_count} images")
        
        print(f"\n  VALIDATION SET (20% of original, no augmentation):")
        val_path = self.output_path / 'val'
        val_total = 0
        for class_name in self.class_dirs:
            class_dir = val_path / class_name
            image_count = len(list(class_dir.glob('*.png')))
            val_total += image_count
            print(f"    {class_name}: {image_count} images")
        
        print(f"\n  {'─' * 40}")
        print(f"  Total Train Images: {train_total}")
        print(f"  Total Val Images:   {val_total}")
        print(f"  Total All Images:   {train_total + val_total}")
        
        train_balanced = len(set(len(list((train_path / c).glob('*.png'))) for c in self.class_dirs)) == 1
        print(f"  Train Classes Balanced: {'Yes' if train_balanced else 'No'}")


def main():
    base_path = '/root/kiet/first_paper/dataset/Brain_Stroke_CT_Dataset'
    output_path = '/root/kiet/first_paper/processed_data'
    
    processor = AugmentationProcessor(base_path, output_path, workers=20, val_split=0.2)
    processor.run()


if __name__ == '__main__':
    main()
