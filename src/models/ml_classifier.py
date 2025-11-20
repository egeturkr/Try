"""
Machine Learning Classification Layer
Implements supervised learning models for safety compliance classification
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import yaml
from loguru import logger
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import joblib


class MLClassifier:
    """
    Machine Learning classification layer for compliance detection
    Supports Random Forest, SVM, XGBoost, and ensemble methods
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize ML classifier

        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.ml_config = self.config['ml_classifier']
        self.model_type = self.ml_config['model_type']

        self.scaler = StandardScaler()
        self.model = None
        self.is_trained = False

        logger.info(f"ML Classifier initialized with type: {self.model_type}")

    def build_model(self) -> object:
        """
        Build the classification model based on configuration

        Returns:
            Scikit-learn compatible model
        """
        if self.model_type == 'random_forest':
            model = self._build_random_forest()
        elif self.model_type == 'svm':
            model = self._build_svm()
        elif self.model_type == 'xgboost':
            model = self._build_xgboost()
        elif self.model_type == 'ensemble':
            model = self._build_ensemble()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        logger.info(f"Built {self.model_type} model")
        return model

    def _build_random_forest(self) -> RandomForestClassifier:
        """Build Random Forest classifier"""
        rf_config = self.ml_config['models']['random_forest']
        return RandomForestClassifier(
            n_estimators=rf_config['n_estimators'],
            max_depth=rf_config['max_depth'],
            min_samples_split=rf_config['min_samples_split'],
            min_samples_leaf=rf_config['min_samples_leaf'],
            random_state=self.config['data']['seed'],
            n_jobs=-1
        )

    def _build_svm(self) -> SVC:
        """Build SVM classifier"""
        svm_config = self.ml_config['models']['svm']
        return SVC(
            kernel=svm_config['kernel'],
            C=svm_config['C'],
            gamma=svm_config['gamma'],
            probability=True,  # Enable probability estimates
            random_state=self.config['data']['seed']
        )

    def _build_xgboost(self) -> xgb.XGBClassifier:
        """Build XGBoost classifier"""
        xgb_config = self.ml_config['models']['xgboost']
        return xgb.XGBClassifier(
            n_estimators=xgb_config['n_estimators'],
            max_depth=xgb_config['max_depth'],
            learning_rate=xgb_config['learning_rate'],
            random_state=self.config['data']['seed'],
            use_label_encoder=False,
            eval_metric='logloss'
        )

    def _build_ensemble(self) -> VotingClassifier:
        """Build ensemble classifier combining multiple models"""
        logger.info("Building ensemble classifier")

        # Create individual models
        rf_model = self._build_random_forest()
        svm_model = self._build_svm()
        xgb_model = self._build_xgboost()

        # Create voting classifier
        ensemble = VotingClassifier(
            estimators=[
                ('rf', rf_model),
                ('svm', svm_model),
                ('xgb', xgb_model)
            ],
            voting='soft',  # Use probability voting
            n_jobs=-1
        )

        return ensemble

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: Optional[np.ndarray] = None,
             y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train the classifier

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)

        Returns:
            Training metrics dictionary
        """
        logger.info(f"Training {self.model_type} classifier...")
        logger.info(f"Training samples: {len(X_train)}, Features: {X_train.shape[1]}")

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Build and train model
        self.model = self.build_model()
        self.model.fit(X_train_scaled, y_train)

        self.is_trained = True

        # Evaluate on training set
        train_predictions = self.model.predict(X_train_scaled)
        train_metrics = self._calculate_metrics(y_train, train_predictions)

        results = {
            'train_metrics': train_metrics
        }

        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_predictions = self.model.predict(X_val_scaled)
            val_metrics = self._calculate_metrics(y_val, val_predictions)
            results['val_metrics'] = val_metrics

            logger.info(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
            logger.info(f"Validation F1-Score: {val_metrics['f1_score']:.4f}")

        logger.info("Training completed")
        return results

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict compliance labels

        Args:
            X: Feature vectors

        Returns:
            Predicted labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return predictions

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict compliance probabilities

        Args:
            X: Feature vectors

        Returns:
            Predicted probabilities [P(non-compliant), P(compliant)]
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        X_scaled = self.scaler.transform(X)
        probabilities = self.model.predict_proba(X_scaled)
        return probabilities

    def predict_single(self, features: np.ndarray) -> Dict:
        """
        Predict compliance for a single sample with detailed output

        Args:
            features: Feature vector

        Returns:
            Dictionary with prediction results
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)

        prediction = self.predict(features)[0]
        probabilities = self.predict_proba(features)[0]

        result = {
            'prediction': int(prediction),
            'is_compliant': bool(prediction == 1),
            'confidence': float(probabilities[prediction]),
            'probabilities': {
                'non_compliant': float(probabilities[0]),
                'compliant': float(probabilities[1])
            }
        }

        return result

    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Calculate classification metrics

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }

        return metrics

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate model on test set

        Args:
            X_test: Test features
            y_test: Test labels

        Returns:
            Evaluation metrics
        """
        logger.info("Evaluating model on test set...")

        predictions = self.predict(X_test)
        probabilities = self.predict_proba(X_test)

        metrics = self._calculate_metrics(y_test, predictions)

        # Add probability-based metrics
        metrics['mean_confidence'] = float(np.mean(np.max(probabilities, axis=1)))

        logger.info(f"Test Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Test F1-Score: {metrics['f1_score']:.4f}")

        return metrics

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance scores (if available)

        Returns:
            Feature importance array or None
        """
        if not self.is_trained:
            return None

        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif self.model_type == 'ensemble':
            # Average importance across ensemble members
            importances = []
            for name, estimator in self.model.named_estimators_.items():
                if hasattr(estimator, 'feature_importances_'):
                    importances.append(estimator.feature_importances_)
            if importances:
                return np.mean(importances, axis=0)

        return None

    def save_model(self, save_path: str):
        """
        Save trained model and scaler

        Args:
            save_path: Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Save model and scaler
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'model_type': self.model_type,
            'config': self.ml_config
        }

        joblib.dump(model_data, save_path)
        logger.info(f"Model saved to: {save_path}")

    def load_model(self, model_path: str):
        """
        Load trained model and scaler

        Args:
            model_path: Path to saved model
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model_data = joblib.load(model_path)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.model_type = model_data['model_type']
        self.is_trained = True

        logger.info(f"Model loaded from: {model_path}")


class FeatureExtractor:
    """
    Utility class for extracting and engineering features from detection results
    """

    @staticmethod
    def extract_features_from_detections(detections: List[Dict], image_shape: Tuple = (640, 640)) -> np.ndarray:
        """
        Extract feature vector from detection results

        Args:
            detections: List of detection dictionaries
            image_shape: Shape of the image

        Returns:
            Feature vector
        """
        features = []

        # PPE class counts
        ppe_classes = ['helmet', 'vest', 'goggles', 'gloves', 'boots', 'person']
        for ppe_class in ppe_classes:
            count = sum(1 for d in detections if d['class_name'].lower() == ppe_class)
            features.append(count)

        # Total detections
        features.append(len(detections))

        # Confidence statistics
        if detections:
            confidences = [d['confidence'] for d in detections]
            features.extend([
                np.mean(confidences),
                np.max(confidences),
                np.min(confidences),
                np.std(confidences)
            ])
        else:
            features.extend([0.0, 0.0, 0.0, 0.0])

        # Binary presence features
        helmet_present = int(any(d['class_name'].lower() == 'helmet' for d in detections))
        vest_present = int(any(d['class_name'].lower() == 'vest' for d in detections))
        person_present = int(any(d['class_name'].lower() == 'person' for d in detections))
        features.extend([helmet_present, vest_present, person_present])

        # Spatial features
        if detections:
            bboxes = np.array([d['bbox'] for d in detections])
            areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
            total_area = np.sum(areas)
            max_area = np.max(areas)
            mean_area = np.mean(areas)
            features.extend([total_area, max_area, mean_area])
        else:
            features.extend([0.0, 0.0, 0.0])

        return np.array(features, dtype=np.float32)


if __name__ == "__main__":
    # Test ML classifier
    logger.info("Testing ML Classifier...")

    # Create synthetic training data
    np.random.seed(42)
    X_train = np.random.randn(100, 19)  # 19 features
    y_train = np.random.randint(0, 2, 100)  # Binary labels

    X_test = np.random.randn(20, 19)
    y_test = np.random.randint(0, 2, 20)

    # Initialize and train classifier
    classifier = MLClassifier()
    results = classifier.train(X_train, y_train, X_test, y_test)

    print("Training Results:")
    print(f"Train Accuracy: {results['train_metrics']['accuracy']:.4f}")
    print(f"Val Accuracy: {results['val_metrics']['accuracy']:.4f}")

    # Test prediction
    test_features = np.random.randn(19)
    prediction = classifier.predict_single(test_features)
    print(f"\nPrediction: {prediction}")
