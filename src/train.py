"""
Training Script for Workplace Safety Compliance System
Trains both PPE detector and ML classifier components
"""

import argparse
import yaml
import numpy as np
from pathlib import Path
import sys
from loguru import logger

sys.path.append(str(Path(__file__).parent.parent))

from src.data_processing.data_loader import SafetyDataLoader
from src.models.ppe_detector import PPEDetector
from src.models.ml_classifier import MLClassifier, FeatureExtractor
from src.models.hybrid_model import HybridSafetyModel
from src.utils.metrics import MetricsCalculator


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train Safety Compliance System")

    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--data-path',
        type=str,
        required=True,
        help='Path to training dataset'
    )
    parser.add_argument(
        '--train-vision',
        action='store_true',
        help='Train PPE detection model'
    )
    parser.add_argument(
        '--train-ml',
        action='store_true',
        help='Train ML classifier'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='models/saved_models',
        help='Directory to save trained models'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        help='Batch size for training'
    )

    return parser.parse_args()


def train_ml_classifier(config_path: str, data_path: str, output_dir: str):
    """
    Train the ML classification component

    Args:
        config_path: Path to config file
        data_path: Path to dataset
        output_dir: Output directory for models
    """
    logger.info("=" * 50)
    logger.info("Training ML Classifier")
    logger.info("=" * 50)

    # Load data
    logger.info("Loading dataset...")
    data_loader = SafetyDataLoader(config_path)

    # Check if dataset exists, if not create sample
    if not Path(data_path).exists():
        logger.warning(f"Dataset not found at {data_path}, creating sample dataset")
        from src.data_processing.data_loader import create_sample_dataset
        create_sample_dataset(data_path, num_samples=200)

    images, labels, paths = data_loader.load_dataset(data_path, annotation_type="folder")

    if len(images) == 0:
        logger.error("No images loaded. Please check dataset path.")
        return

    logger.info(f"Loaded {len(images)} images")

    # Split dataset
    splits = data_loader.split_dataset(images, labels, paths)
    X_train, y_train, _ = splits['train']
    X_val, y_val, _ = splits['val']
    X_test, y_test, _ = splits['test']

    # Extract features for ML training
    logger.info("Extracting features from images...")

    # Initialize PPE detector for feature extraction
    ppe_detector = PPEDetector(config_path)
    feature_extractor = FeatureExtractor()

    def extract_features_batch(images):
        """Extract features from a batch of images"""
        features = []
        for img in images:
            # Denormalize if needed
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)

            # Detect PPE
            detection_result = ppe_detector.detect(img)

            # Extract features
            feat = feature_extractor.extract_features_from_detections(
                detection_result['detections'],
                img.shape[:2]
            )
            features.append(feat)

        return np.array(features)

    # Extract features for all splits
    logger.info("Extracting features for training set...")
    X_train_features = extract_features_batch(X_train)

    logger.info("Extracting features for validation set...")
    X_val_features = extract_features_batch(X_val)

    logger.info("Extracting features for test set...")
    X_test_features = extract_features_batch(X_test)

    logger.info(f"Feature shape: {X_train_features.shape}")

    # Train classifier
    logger.info("Training ML classifier...")
    classifier = MLClassifier(config_path)

    training_results = classifier.train(
        X_train_features, y_train,
        X_val_features, y_val
    )

    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_results = classifier.evaluate(X_test_features, y_test)

    # Print results
    logger.info("\n" + "=" * 50)
    logger.info("Training Results:")
    logger.info(f"  Train Accuracy: {training_results['train_metrics']['accuracy']:.4f}")
    logger.info(f"  Val Accuracy: {training_results['val_metrics']['accuracy']:.4f}")
    logger.info(f"  Test Accuracy: {test_results['accuracy']:.4f}")
    logger.info(f"  Test Precision: {test_results['precision']:.4f}")
    logger.info(f"  Test Recall: {test_results['recall']:.4f}")
    logger.info(f"  Test F1-Score: {test_results['f1_score']:.4f}")
    logger.info("=" * 50)

    # Save model
    output_path = Path(output_dir) / "ml_classifier.pkl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    classifier.save_model(str(output_path))

    logger.info(f"Model saved to: {output_path}")

    # Save metrics
    metrics_path = Path(output_dir) / "ml_classifier_metrics.json"
    import json
    with open(metrics_path, 'w') as f:
        json.dump({
            'train_metrics': training_results['train_metrics'],
            'val_metrics': training_results['val_metrics'],
            'test_metrics': test_results
        }, f, indent=4)

    logger.info(f"Metrics saved to: {metrics_path}")

    return classifier, test_results


def train_ppe_detector(config_path: str, data_path: str, output_dir: str,
                       epochs: int = 50, batch_size: int = 16):
    """
    Train the PPE detection model

    Args:
        config_path: Path to config file
        data_path: Path to dataset (YOLO format)
        output_dir: Output directory for models
        epochs: Number of training epochs
        batch_size: Batch size
    """
    logger.info("=" * 50)
    logger.info("Training PPE Detector")
    logger.info("=" * 50)

    logger.info("Initializing PPE Detector...")
    detector = PPEDetector(config_path)

    # Train (requires YOLO format dataset)
    logger.info(f"Training on dataset: {data_path}")
    logger.warning("Note: PPE detector training requires YOLO format dataset with data.yaml")

    try:
        results = detector.train(
            dataset_path=data_path,
            epochs=epochs,
            batch_size=batch_size
        )

        # Save model
        output_path = Path(output_dir) / "ppe_detector.pt"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        detector.save_model(str(output_path))

        logger.info(f"PPE Detector saved to: {output_path}")

    except Exception as e:
        logger.error(f"Error training PPE detector: {str(e)}")
        logger.warning("Using pre-trained YOLOv8 model without fine-tuning")


def evaluate_hybrid_model(config_path: str, data_path: str, model_dir: str):
    """
    Evaluate the complete hybrid model

    Args:
        config_path: Path to config file
        data_path: Path to test dataset
        model_dir: Directory containing trained models
    """
    logger.info("=" * 50)
    logger.info("Evaluating Hybrid Model")
    logger.info("=" * 50)

    # Load data
    data_loader = SafetyDataLoader(config_path)

    if not Path(data_path).exists():
        logger.error(f"Dataset not found: {data_path}")
        return

    images, labels, _ = data_loader.load_dataset(data_path, annotation_type="folder")

    # Use test split
    splits = data_loader.split_dataset(images, labels, _)
    X_test, y_test, _ = splits['test']

    logger.info(f"Evaluating on {len(X_test)} test images")

    # Load hybrid model
    ml_model_path = Path(model_dir) / "ml_classifier.pkl"
    hybrid_model = HybridSafetyModel(
        config_path=config_path,
        ml_model_path=str(ml_model_path) if ml_model_path.exists() else None
    )

    # Evaluate
    metrics = hybrid_model.evaluate(X_test, y_test)

    # Print results
    logger.info("\n" + "=" * 50)
    logger.info("Hybrid Model Evaluation Results:")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall: {metrics['recall']:.4f}")
    logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
    logger.info(f"  Mean Confidence: {metrics['mean_confidence']:.4f}")
    logger.info(f"  Mean Inference Time: {metrics['mean_inference_time']:.4f}s")
    logger.info("=" * 50)

    # Save metrics
    metrics_path = Path(model_dir) / "hybrid_model_metrics.json"
    import json
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)

    logger.info(f"Metrics saved to: {metrics_path}")

    return metrics


def main():
    """Main training function"""
    args = parse_args()

    logger.info("Starting Training Pipeline...")
    logger.info(f"Config: {args.config}")
    logger.info(f"Data Path: {args.data_path}")
    logger.info(f"Output Dir: {args.output_dir}")

    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Train components based on flags
    if args.train_vision:
        train_ppe_detector(
            args.config,
            args.data_path,
            args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size
        )

    if args.train_ml:
        train_ml_classifier(
            args.config,
            args.data_path,
            args.output_dir
        )

    # If both trained or at least ML is trained, evaluate hybrid model
    if args.train_ml or (not args.train_vision and not args.train_ml):
        # Default behavior: train ML and evaluate
        if not args.train_ml and not args.train_vision:
            logger.info("No training flags set, training ML classifier by default...")
            train_ml_classifier(args.config, args.data_path, args.output_dir)

        evaluate_hybrid_model(args.config, args.data_path, args.output_dir)

    logger.info("Training pipeline completed!")


if __name__ == "__main__":
    main()
