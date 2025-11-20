"""
Hybrid Safety Compliance Model
Integrates Computer Vision (PPE Detection) with Machine Learning Classification
"""

import numpy as np
from typing import Dict, Optional, Tuple
import yaml
from loguru import logger
from pathlib import Path
import time

from src.models.ppe_detector import PPEDetector
from src.models.ml_classifier import MLClassifier, FeatureExtractor


class HybridSafetyModel:
    """
    Hybrid model combining computer vision and machine learning
    for comprehensive workplace safety compliance monitoring
    """

    def __init__(self, config_path: str = "config/config.yaml",
                 ppe_model_path: Optional[str] = None,
                 ml_model_path: Optional[str] = None):
        """
        Initialize hybrid model

        Args:
            config_path: Path to configuration file
            ppe_model_path: Optional path to trained PPE detector
            ml_model_path: Optional path to trained ML classifier
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.hybrid_config = self.config['hybrid_model']
        self.vision_weight = self.hybrid_config['vision_weight']
        self.ml_weight = self.hybrid_config['ml_weight']
        self.ensemble_method = self.hybrid_config['ensemble_method']
        self.confidence_threshold = self.hybrid_config['confidence_threshold']

        # Initialize component models
        logger.info("Initializing hybrid model components...")

        self.ppe_detector = PPEDetector(config_path, ppe_model_path)
        self.ml_classifier = MLClassifier(config_path)

        # Load ML model if path provided
        if ml_model_path and Path(ml_model_path).exists():
            self.ml_classifier.load_model(ml_model_path)
            logger.info("ML classifier loaded successfully")

        self.feature_extractor = FeatureExtractor()

        logger.info("Hybrid Safety Model initialized successfully")

    def predict(self, image: np.ndarray, return_detailed: bool = True) -> Dict:
        """
        Predict safety compliance for an image

        Args:
            image: Input image (RGB format)
            return_detailed: If True, return detailed results from all components

        Returns:
            Comprehensive prediction dictionary
        """
        start_time = time.time()

        # Step 1: Computer Vision - Detect PPE
        logger.debug("Running PPE detection...")
        detection_result = self.ppe_detector.detect(image)

        # Step 2: Extract features for ML classifier
        logger.debug("Extracting features...")
        features = self.feature_extractor.extract_features_from_detections(
            detection_result['detections'],
            image.shape[:2]
        )

        # Step 3: ML Classification
        logger.debug("Running ML classification...")
        if self.ml_classifier.is_trained:
            ml_result = self.ml_classifier.predict_single(features)
        else:
            logger.warning("ML classifier not trained, using vision-only prediction")
            ml_result = {
                'prediction': None,
                'is_compliant': None,
                'confidence': 0.0,
                'probabilities': {'non_compliant': 0.0, 'compliant': 0.0}
            }

        # Step 4: Hybrid Decision Making
        logger.debug("Computing hybrid prediction...")
        hybrid_result = self._compute_hybrid_prediction(detection_result, ml_result)

        total_time = time.time() - start_time

        # Compile results
        result = {
            'hybrid_prediction': hybrid_result,
            'inference_time': total_time,
        }

        if return_detailed:
            result['vision_result'] = detection_result
            result['ml_result'] = ml_result
            result['features'] = features.tolist()

        return result

    def _compute_hybrid_prediction(self, detection_result: Dict, ml_result: Dict) -> Dict:
        """
        Compute final hybrid prediction by combining vision and ML results

        Args:
            detection_result: Results from PPE detector
            ml_result: Results from ML classifier

        Returns:
            Hybrid prediction dictionary
        """
        vision_compliance = detection_result['compliance_status']

        if self.ensemble_method == 'weighted_average':
            return self._weighted_average_prediction(vision_compliance, ml_result)
        elif self.ensemble_method == 'voting':
            return self._voting_prediction(vision_compliance, ml_result)
        elif self.ensemble_method == 'stacking':
            return self._stacking_prediction(vision_compliance, ml_result)
        else:
            raise ValueError(f"Unsupported ensemble method: {self.ensemble_method}")

    def _weighted_average_prediction(self, vision_compliance: Dict, ml_result: Dict) -> Dict:
        """
        Combine predictions using weighted average of confidence scores

        Args:
            vision_compliance: Vision-based compliance result
            ml_result: ML classification result

        Returns:
            Combined prediction
        """
        # Handle case where vision doesn't detect person
        if vision_compliance['is_compliant'] is None:
            if ml_result['is_compliant'] is not None:
                return {
                    'is_compliant': ml_result['is_compliant'],
                    'confidence': ml_result['confidence'] * self.ml_weight,
                    'method': 'ml_only',
                    'reason': 'No person detected by vision system, using ML only'
                }
            else:
                return {
                    'is_compliant': False,
                    'confidence': 0.0,
                    'method': 'uncertain',
                    'reason': 'Unable to determine compliance'
                }

        # Convert boolean compliance to probability
        vision_prob_compliant = vision_compliance['confidence'] if vision_compliance['is_compliant'] else (1 - vision_compliance['confidence'])

        # Get ML probability
        if ml_result['is_compliant'] is not None:
            ml_prob_compliant = ml_result['probabilities']['compliant']
        else:
            ml_prob_compliant = 0.5  # Neutral if ML not available

        # Weighted average
        hybrid_prob_compliant = (
            self.vision_weight * vision_prob_compliant +
            self.ml_weight * ml_prob_compliant
        )

        # Final decision
        is_compliant = hybrid_prob_compliant >= self.confidence_threshold
        confidence = hybrid_prob_compliant if is_compliant else (1 - hybrid_prob_compliant)

        return {
            'is_compliant': is_compliant,
            'confidence': float(confidence),
            'compliance_probability': float(hybrid_prob_compliant),
            'method': 'weighted_average',
            'weights': {
                'vision': self.vision_weight,
                'ml': self.ml_weight
            },
            'component_predictions': {
                'vision': vision_compliance['is_compliant'],
                'ml': ml_result['is_compliant']
            }
        }

    def _voting_prediction(self, vision_compliance: Dict, ml_result: Dict) -> Dict:
        """
        Combine predictions using majority voting

        Args:
            vision_compliance: Vision-based compliance result
            ml_result: ML classification result

        Returns:
            Combined prediction
        """
        votes_compliant = 0
        votes_total = 0

        # Vision vote
        if vision_compliance['is_compliant'] is not None:
            votes_compliant += int(vision_compliance['is_compliant'])
            votes_total += 1

        # ML vote
        if ml_result['is_compliant'] is not None:
            votes_compliant += int(ml_result['is_compliant'])
            votes_total += 1

        if votes_total == 0:
            return {
                'is_compliant': False,
                'confidence': 0.0,
                'method': 'voting',
                'reason': 'No valid predictions'
            }

        is_compliant = votes_compliant > (votes_total / 2)
        confidence = votes_compliant / votes_total

        return {
            'is_compliant': is_compliant,
            'confidence': float(confidence),
            'method': 'voting',
            'votes': {
                'compliant': votes_compliant,
                'total': votes_total
            }
        }

    def _stacking_prediction(self, vision_compliance: Dict, ml_result: Dict) -> Dict:
        """
        Stacking approach - ML model takes vision results as input
        (Already implemented in feature extraction)

        Args:
            vision_compliance: Vision-based compliance result
            ml_result: ML classification result

        Returns:
            Combined prediction
        """
        # In stacking, ML already considers vision features
        # So we primarily use ML result but with vision context

        if ml_result['is_compliant'] is not None:
            return {
                'is_compliant': ml_result['is_compliant'],
                'confidence': ml_result['confidence'],
                'method': 'stacking',
                'reason': 'ML model trained on vision features'
            }
        else:
            # Fall back to vision-only
            return {
                'is_compliant': vision_compliance['is_compliant'],
                'confidence': vision_compliance.get('confidence', 0.0),
                'method': 'vision_fallback',
                'reason': 'ML not available, using vision only'
            }

    def train_ml_component(self, X_train: np.ndarray, y_train: np.ndarray,
                          X_val: Optional[np.ndarray] = None,
                          y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train the ML classification component

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels

        Returns:
            Training results
        """
        logger.info("Training ML component of hybrid model...")
        return self.ml_classifier.train(X_train, y_train, X_val, y_val)

    def evaluate(self, images: np.ndarray, labels: np.ndarray) -> Dict:
        """
        Evaluate hybrid model on a test set

        Args:
            images: Test images
            labels: Ground truth labels (1=compliant, 0=non-compliant)

        Returns:
            Evaluation metrics
        """
        logger.info(f"Evaluating hybrid model on {len(images)} images...")

        predictions = []
        confidences = []
        inference_times = []

        for image in images:
            result = self.predict(image, return_detailed=False)
            predictions.append(int(result['hybrid_prediction']['is_compliant']))
            confidences.append(result['hybrid_prediction']['confidence'])
            inference_times.append(result['inference_time'])

        predictions = np.array(predictions)
        confidences = np.array(confidences)

        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

        metrics = {
            'accuracy': float(accuracy_score(labels, predictions)),
            'precision': float(precision_score(labels, predictions, zero_division=0)),
            'recall': float(recall_score(labels, predictions, zero_division=0)),
            'f1_score': float(f1_score(labels, predictions, zero_division=0)),
            'confusion_matrix': confusion_matrix(labels, predictions).tolist(),
            'mean_confidence': float(np.mean(confidences)),
            'mean_inference_time': float(np.mean(inference_times)),
            'total_samples': len(images)
        }

        logger.info(f"Evaluation Results:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
        logger.info(f"  Mean Inference Time: {metrics['mean_inference_time']:.4f}s")

        return metrics

    def save_model(self, output_dir: str):
        """
        Save all components of the hybrid model

        Args:
            output_dir: Directory to save models
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save PPE detector
        ppe_path = output_dir / "ppe_detector.pt"
        self.ppe_detector.save_model(str(ppe_path))

        # Save ML classifier
        ml_path = output_dir / "ml_classifier.pkl"
        self.ml_classifier.save_model(str(ml_path))

        logger.info(f"Hybrid model saved to: {output_dir}")

    def load_model(self, model_dir: str):
        """
        Load all components of the hybrid model

        Args:
            model_dir: Directory containing saved models
        """
        model_dir = Path(model_dir)

        # Load PPE detector
        ppe_path = model_dir / "ppe_detector.pt"
        if ppe_path.exists():
            self.ppe_detector.load_model(str(ppe_path))

        # Load ML classifier
        ml_path = model_dir / "ml_classifier.pkl"
        if ml_path.exists():
            self.ml_classifier.load_model(str(ml_path))

        logger.info(f"Hybrid model loaded from: {model_dir}")

    def process_batch(self, images: list) -> list:
        """
        Process a batch of images

        Args:
            images: List of images

        Returns:
            List of prediction results
        """
        results = []
        for image in images:
            result = self.predict(image)
            results.append(result)
        return results

    def get_model_info(self) -> Dict:
        """
        Get information about the hybrid model configuration

        Returns:
            Model information dictionary
        """
        return {
            'model_type': 'Hybrid Safety Compliance Model',
            'vision_model': self.ppe_detector.ppe_config['model_type'],
            'ml_model': self.ml_classifier.model_type,
            'ensemble_method': self.ensemble_method,
            'weights': {
                'vision': self.vision_weight,
                'ml': self.ml_weight
            },
            'confidence_threshold': self.confidence_threshold,
            'ml_trained': self.ml_classifier.is_trained
        }


if __name__ == "__main__":
    # Test hybrid model
    logger.info("Testing Hybrid Safety Model...")

    # Initialize model
    model = HybridSafetyModel()

    # Create test image
    test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    # Run prediction
    result = model.predict(test_image)

    print("\nHybrid Prediction:")
    print(f"  Compliant: {result['hybrid_prediction']['is_compliant']}")
    print(f"  Confidence: {result['hybrid_prediction']['confidence']:.3f}")
    print(f"  Method: {result['hybrid_prediction']['method']}")
    print(f"  Inference Time: {result['inference_time']:.3f}s")

    print("\nModel Info:")
    print(model.get_model_info())
