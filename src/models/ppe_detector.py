"""
PPE Detection Module using Computer Vision
Implements object detection for Personal Protective Equipment (helmets, vests, etc.)
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import yaml
from loguru import logger
from ultralytics import YOLO
import time


class PPEDetector:
    """
    Computer Vision layer for detecting PPE items in workplace images
    Uses YOLOv8 for object detection
    """

    def __init__(self, config_path: str = "config/config.yaml", model_path: Optional[str] = None):
        """
        Initialize PPE detector

        Args:
            config_path: Path to configuration file
            model_path: Optional path to pre-trained model
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.ppe_config = self.config['ppe_detection']
        self.confidence_threshold = self.ppe_config['confidence_threshold']
        self.iou_threshold = self.ppe_config['iou_threshold']
        self.required_ppe = self.ppe_config['required_ppe']
        self.ppe_classes = self.ppe_config['classes']

        # Initialize model
        self.device = 'cuda' if torch.cuda.is_available() and self.config['performance']['use_gpu'] else 'cpu'
        logger.info(f"Using device: {self.device}")

        if model_path and Path(model_path).exists():
            logger.info(f"Loading model from: {model_path}")
            self.model = YOLO(model_path)
        else:
            # Load pre-trained YOLOv8 model
            model_size = self.ppe_config['model_size']
            logger.info(f"Loading pre-trained model: {model_size}")
            self.model = YOLO(f"{model_size}.pt")

        logger.info("PPE Detector initialized successfully")

    def detect(self, image: np.ndarray) -> Dict:
        """
        Detect PPE items in an image

        Args:
            image: Input image (RGB format)

        Returns:
            Dictionary containing detection results
        """
        start_time = time.time()

        # Run inference
        results = self.model.predict(
            image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        # Parse results
        detections = self._parse_results(results[0], image.shape)

        inference_time = time.time() - start_time

        detection_result = {
            'detections': detections,
            'num_detections': len(detections),
            'inference_time': inference_time,
            'compliance_status': self._check_compliance(detections),
            'missing_ppe': self._get_missing_ppe(detections)
        }

        return detection_result

    def _parse_results(self, result, image_shape: Tuple) -> List[Dict]:
        """
        Parse YOLO detection results

        Args:
            result: YOLO result object
            image_shape: Shape of input image

        Returns:
            List of detection dictionaries
        """
        detections = []

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # Bounding boxes
            confidences = result.boxes.conf.cpu().numpy()  # Confidence scores
            class_ids = result.boxes.cls.cpu().numpy().astype(int)  # Class IDs

            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                # Get class name
                class_name = result.names[cls_id] if cls_id < len(result.names) else f"class_{cls_id}"

                detection = {
                    'bbox': box.tolist(),  # [x1, y1, x2, y2]
                    'confidence': float(conf),
                    'class_id': int(cls_id),
                    'class_name': class_name,
                    'center': self._get_bbox_center(box)
                }

                detections.append(detection)

        return detections

    def _get_bbox_center(self, bbox: np.ndarray) -> Tuple[float, float]:
        """Calculate center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def _check_compliance(self, detections: List[Dict]) -> Dict:
        """
        Check if detected PPE meets compliance requirements

        Args:
            detections: List of detection dictionaries

        Returns:
            Compliance status dictionary
        """
        detected_classes = [d['class_name'].lower() for d in detections]

        # Check if person is detected
        person_detected = 'person' in detected_classes

        if not person_detected:
            return {
                'is_compliant': None,
                'confidence': 0.0,
                'reason': 'No person detected in image'
            }

        # Check for required PPE
        ppe_present = {}
        for ppe_item in self.required_ppe:
            ppe_present[ppe_item] = ppe_item.lower() in detected_classes

        # Calculate compliance
        all_ppe_present = all(ppe_present.values())
        compliance_confidence = sum(ppe_present.values()) / len(ppe_present) if ppe_present else 0.0

        return {
            'is_compliant': all_ppe_present,
            'confidence': compliance_confidence,
            'ppe_status': ppe_present,
            'reason': 'All required PPE detected' if all_ppe_present else 'Missing required PPE'
        }

    def _get_missing_ppe(self, detections: List[Dict]) -> List[str]:
        """
        Get list of missing PPE items

        Args:
            detections: List of detection dictionaries

        Returns:
            List of missing PPE items
        """
        detected_classes = [d['class_name'].lower() for d in detections]
        missing = [ppe for ppe in self.required_ppe if ppe.lower() not in detected_classes]
        return missing

    def extract_features(self, detections: List[Dict]) -> np.ndarray:
        """
        Extract feature vector from detections for ML classifier

        Args:
            detections: List of detection dictionaries

        Returns:
            Feature vector
        """
        features = []

        # Feature 1-6: Count of each PPE class
        for ppe_class in self.ppe_classes:
            count = sum(1 for d in detections if d['class_name'].lower() == ppe_class.lower())
            features.append(count)

        # Feature 7: Total number of detections
        features.append(len(detections))

        # Feature 8: Average confidence
        avg_conf = np.mean([d['confidence'] for d in detections]) if detections else 0.0
        features.append(avg_conf)

        # Feature 9: Max confidence
        max_conf = max([d['confidence'] for d in detections]) if detections else 0.0
        features.append(max_conf)

        # Feature 10: Person detected (binary)
        person_detected = int(any(d['class_name'].lower() == 'person' for d in detections))
        features.append(person_detected)

        # Features 11-12: Helmet and vest detected (binary)
        helmet_detected = int(any(d['class_name'].lower() == 'helmet' for d in detections))
        vest_detected = int(any(d['class_name'].lower() == 'vest' for d in detections))
        features.extend([helmet_detected, vest_detected])

        # Feature 13: Spatial distribution (bbox coverage)
        if detections:
            total_area = sum((d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1]) for d in detections)
            features.append(total_area)
        else:
            features.append(0.0)

        return np.array(features, dtype=np.float32)

    def visualize_detections(self, image: np.ndarray, detection_result: Dict) -> np.ndarray:
        """
        Visualize detection results on image

        Args:
            image: Input image
            detection_result: Detection result dictionary

        Returns:
            Image with visualized detections
        """
        vis_image = image.copy()

        # Draw bounding boxes
        for detection in detection_result['detections']:
            bbox = detection['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            class_name = detection['class_name']
            confidence = detection['confidence']

            # Color based on class
            if class_name.lower() in ['helmet', 'vest', 'goggles', 'gloves', 'boots']:
                color = (0, 255, 0)  # Green for PPE
            elif class_name.lower() == 'person':
                color = (255, 255, 0)  # Yellow for person
            else:
                color = (128, 128, 128)  # Gray for others

            # Draw rectangle
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis_image, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
            cv2.putText(vis_image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Draw compliance status
        compliance = detection_result['compliance_status']
        if compliance['is_compliant'] is not None:
            status_text = "COMPLIANT" if compliance['is_compliant'] else "NON-COMPLIANT"
            status_color = (0, 255, 0) if compliance['is_compliant'] else (0, 0, 255)

            cv2.putText(vis_image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

            # Draw missing PPE
            if detection_result['missing_ppe']:
                missing_text = f"Missing: {', '.join(detection_result['missing_ppe'])}"
                cv2.putText(vis_image, missing_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        return vis_image

    def train(self, dataset_path: str, epochs: int = 50, batch_size: int = 16):
        """
        Train/fine-tune the PPE detection model on custom dataset

        Args:
            dataset_path: Path to training dataset (YOLO format)
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        logger.info(f"Training PPE detector on dataset: {dataset_path}")

        # Train the model
        results = self.model.train(
            data=dataset_path,
            epochs=epochs,
            batch=batch_size,
            imgsz=self.config['image']['target_size'][0],
            device=self.device,
            project='models/saved_models',
            name='ppe_detector_training'
        )

        logger.info("Training completed")
        return results

    def save_model(self, save_path: str):
        """Save trained model"""
        self.model.save(save_path)
        logger.info(f"Model saved to: {save_path}")

    def load_model(self, model_path: str):
        """Load trained model"""
        self.model = YOLO(model_path)
        logger.info(f"Model loaded from: {model_path}")


class CustomPPEDetector:
    """
    Alternative PPE detector using custom CNN or Faster R-CNN
    Can be used as alternative to YOLO
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize custom detector"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        logger.info("Custom PPE Detector initialized (placeholder)")

    def detect(self, image: np.ndarray) -> Dict:
        """Placeholder for custom detection"""
        logger.warning("Custom detector not fully implemented - using placeholder")
        return {
            'detections': [],
            'num_detections': 0,
            'inference_time': 0.0,
            'compliance_status': {'is_compliant': None, 'confidence': 0.0},
            'missing_ppe': []
        }


if __name__ == "__main__":
    # Test PPE detector
    logger.info("Testing PPE Detector...")

    # Initialize detector
    detector = PPEDetector()

    # Create a test image
    test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    # Run detection
    result = detector.detect(test_image)

    print(f"Detections: {result['num_detections']}")
    print(f"Compliance: {result['compliance_status']}")
    print(f"Missing PPE: {result['missing_ppe']}")
    print(f"Inference time: {result['inference_time']:.3f}s")
