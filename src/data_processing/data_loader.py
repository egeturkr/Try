"""
Data Loader Module for Workplace Safety Monitoring System
Handles loading, preprocessing, and augmentation of PPE compliance datasets
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import yaml
from sklearn.model_selection import train_test_split
from loguru import logger
import albumentations as A
from albumentations.pytorch import ToTensorV2


class SafetyDataLoader:
    """
    Data loader for workplace safety compliance images
    Supports loading from various dataset structures (Kaggle PPE datasets)
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize data loader with configuration

        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.data_config = self.config['data']
        self.image_config = self.config['image']
        self.aug_config = self.config['augmentation']

        self.target_size = tuple(self.image_config['target_size'])
        logger.info(f"DataLoader initialized with target size: {self.target_size}")

    def load_dataset(self, dataset_path: str, annotation_type: str = "folder") -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load dataset from specified path

        Args:
            dataset_path: Path to dataset directory
            annotation_type: Type of annotation ('folder', 'csv', 'json', 'yolo')

        Returns:
            Tuple of (images, labels, file_paths)
        """
        logger.info(f"Loading dataset from: {dataset_path}")

        if annotation_type == "folder":
            return self._load_from_folder_structure(dataset_path)
        elif annotation_type == "csv":
            return self._load_from_csv(dataset_path)
        elif annotation_type == "yolo":
            return self._load_from_yolo_format(dataset_path)
        else:
            raise ValueError(f"Unsupported annotation type: {annotation_type}")

    def _load_from_folder_structure(self, dataset_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load dataset organized in folders (compliant/non-compliant)

        Expected structure:
        dataset_path/
            compliant/
                image1.jpg
                image2.jpg
            non_compliant/
                image3.jpg
                image4.jpg
        """
        images = []
        labels = []
        file_paths = []

        dataset_path = Path(dataset_path)

        # Load compliant images (label = 1)
        compliant_dir = dataset_path / "compliant"
        if compliant_dir.exists():
            for img_path in compliant_dir.glob("*"):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    img = self._load_and_preprocess_image(str(img_path))
                    if img is not None:
                        images.append(img)
                        labels.append(1)  # Compliant
                        file_paths.append(str(img_path))

        # Load non-compliant images (label = 0)
        non_compliant_dir = dataset_path / "non_compliant"
        if non_compliant_dir.exists():
            for img_path in non_compliant_dir.glob("*"):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    img = self._load_and_preprocess_image(str(img_path))
                    if img is not None:
                        images.append(img)
                        labels.append(0)  # Non-compliant
                        file_paths.append(str(img_path))

        logger.info(f"Loaded {len(images)} images: {labels.count(1)} compliant, {labels.count(0)} non-compliant")

        return np.array(images), np.array(labels), file_paths

    def _load_from_csv(self, csv_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load dataset from CSV file with image paths and labels

        Expected CSV format:
        image_path,label
        path/to/image1.jpg,1
        path/to/image2.jpg,0
        """
        df = pd.read_csv(csv_path)

        images = []
        labels = []
        file_paths = []

        for idx, row in df.iterrows():
            img_path = row['image_path']
            label = row['label']

            img = self._load_and_preprocess_image(img_path)
            if img is not None:
                images.append(img)
                labels.append(label)
                file_paths.append(img_path)

        logger.info(f"Loaded {len(images)} images from CSV")
        return np.array(images), np.array(labels), file_paths

    def _load_from_yolo_format(self, dataset_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load dataset in YOLO format
        This is primarily for object detection datasets
        """
        # Implementation for YOLO format datasets
        # Will extract compliance status from detection annotations
        logger.warning("YOLO format loading not fully implemented yet")
        return np.array([]), np.array([]), []

    def _load_and_preprocess_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Load and preprocess a single image

        Args:
            image_path: Path to image file

        Returns:
            Preprocessed image array or None if loading fails
        """
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                logger.warning(f"Failed to load image: {image_path}")
                return None

            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Resize
            img = cv2.resize(img, self.target_size)

            # Normalize if configured
            if self.image_config['normalization']:
                img = img.astype(np.float32) / 255.0
                # Apply ImageNet normalization
                mean = np.array(self.image_config['mean'])
                std = np.array(self.image_config['std'])
                img = (img - mean) / std

            return img

        except Exception as e:
            logger.error(f"Error loading image {image_path}: {str(e)}")
            return None

    def split_dataset(self, images: np.ndarray, labels: np.ndarray,
                     file_paths: List[str]) -> Dict[str, Tuple]:
        """
        Split dataset into train, validation, and test sets

        Args:
            images: Array of images
            labels: Array of labels
            file_paths: List of file paths

        Returns:
            Dictionary containing train, val, test splits
        """
        train_ratio = self.data_config['train_split']
        val_ratio = self.data_config['val_split']
        test_ratio = self.data_config['test_split']
        seed = self.data_config['seed']

        # First split: separate test set
        X_temp, X_test, y_temp, y_test, paths_temp, paths_test = train_test_split(
            images, labels, file_paths,
            test_size=test_ratio,
            random_state=seed,
            stratify=labels
        )

        # Second split: separate train and validation
        val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
        X_train, X_val, y_train, y_val, paths_train, paths_val = train_test_split(
            X_temp, y_temp, paths_temp,
            test_size=val_ratio_adjusted,
            random_state=seed,
            stratify=y_temp
        )

        logger.info(f"Dataset split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

        return {
            'train': (X_train, y_train, paths_train),
            'val': (X_val, y_val, paths_val),
            'test': (X_test, y_test, paths_test)
        }

    def get_augmentation_pipeline(self, training: bool = True) -> A.Compose:
        """
        Get augmentation pipeline for training or inference

        Args:
            training: If True, returns training augmentations, else minimal augmentations

        Returns:
            Albumentations composition
        """
        if training and self.aug_config['enabled']:
            transform = A.Compose([
                A.Rotate(
                    limit=self.aug_config['rotation_range'],
                    p=0.5
                ),
                A.ShiftScaleRotate(
                    shift_limit=self.aug_config['width_shift_range'],
                    scale_limit=self.aug_config['zoom_range'],
                    rotate_limit=0,
                    p=0.5
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HorizontalFlip(p=0.5 if self.aug_config['horizontal_flip'] else 0),
                A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                A.HueSaturationValue(
                    hue_shift_limit=10,
                    sat_shift_limit=20,
                    val_shift_limit=10,
                    p=0.3
                ),
            ])
        else:
            # Minimal augmentation for validation/test
            transform = A.Compose([])

        return transform

    def augment_dataset(self, images: np.ndarray, labels: np.ndarray,
                       augmentation_factor: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment dataset to increase training samples

        Args:
            images: Original images
            labels: Original labels
            augmentation_factor: Number of augmented versions per image

        Returns:
            Augmented images and labels
        """
        logger.info(f"Augmenting dataset with factor {augmentation_factor}")

        augmented_images = []
        augmented_labels = []

        transform = self.get_augmentation_pipeline(training=True)

        for img, label in zip(images, labels):
            # Add original image
            augmented_images.append(img)
            augmented_labels.append(label)

            # Add augmented versions
            for _ in range(augmentation_factor - 1):
                # Convert to uint8 for albumentations
                img_uint8 = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)

                augmented = transform(image=img_uint8)
                aug_img = augmented['image']

                # Convert back to float32 if needed
                if img.max() <= 1.0:
                    aug_img = aug_img.astype(np.float32) / 255.0

                augmented_images.append(aug_img)
                augmented_labels.append(label)

        logger.info(f"Augmented dataset size: {len(augmented_images)}")
        return np.array(augmented_images), np.array(augmented_labels)


def create_sample_dataset(output_dir: str = "data/raw", num_samples: int = 100):
    """
    Create a sample dataset for testing (placeholder images)
    This is useful for development when actual dataset is not yet available

    Args:
        output_dir: Directory to save sample images
        num_samples: Number of sample images to create
    """
    logger.info(f"Creating sample dataset with {num_samples} images")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(f"{output_dir}/compliant").mkdir(parents=True, exist_ok=True)
    Path(f"{output_dir}/non_compliant").mkdir(parents=True, exist_ok=True)

    for i in range(num_samples // 2):
        # Create compliant samples (with some visual pattern)
        img = np.random.randint(100, 200, (640, 640, 3), dtype=np.uint8)
        cv2.putText(img, "COMPLIANT", (200, 320), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
        cv2.imwrite(f"{output_dir}/compliant/sample_{i}.jpg", img)

        # Create non-compliant samples
        img = np.random.randint(0, 100, (640, 640, 3), dtype=np.uint8)
        cv2.putText(img, "NON-COMPLIANT", (150, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.imwrite(f"{output_dir}/non_compliant/sample_{i}.jpg", img)

    logger.info(f"Sample dataset created in {output_dir}")


if __name__ == "__main__":
    # Test the data loader
    from loguru import logger

    logger.info("Testing SafetyDataLoader...")

    # Create sample dataset
    create_sample_dataset(num_samples=20)

    # Initialize loader
    loader = SafetyDataLoader()

    # Load dataset
    images, labels, paths = loader.load_dataset("data/raw", annotation_type="folder")

    print(f"Loaded {len(images)} images")
    print(f"Image shape: {images[0].shape}")
    print(f"Labels: {labels}")

    # Split dataset
    splits = loader.split_dataset(images, labels, paths)
    print(f"Train: {len(splits['train'][0])}, Val: {len(splits['val'][0])}, Test: {len(splits['test'][0])}")
