"""
Metrics and Evaluation Utilities
Comprehensive evaluation metrics for safety compliance system
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from typing import Dict, List, Tuple
import pandas as pd
from pathlib import Path
import json


class MetricsCalculator:
    """
    Calculate and visualize various evaluation metrics
    """

    def __init__(self):
        """Initialize metrics calculator"""
        pass

    @staticmethod
    def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                              y_prob: np.ndarray = None) -> Dict:
        """
        Calculate comprehensive classification metrics

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (optional)

        Returns:
            Dictionary of all metrics
        """
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, average='binary', zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, average='binary', zero_division=0)),
            'f1_score': float(f1_score(y_true, y_pred, average='binary', zero_division=0)),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        }

        # Calculate specificity
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['specificity'] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        metrics['sensitivity'] = metrics['recall']  # Same as recall

        # ROC-AUC if probabilities provided
        if y_prob is not None:
            fpr, tpr, thresholds = roc_curve(y_true, y_prob)
            metrics['roc_auc'] = float(auc(fpr, tpr))
            metrics['roc_curve'] = {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': thresholds.tolist()
            }

        # Additional metrics
        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)

        return metrics

    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                             save_path: str = None, class_names: List[str] = None) -> plt.Figure:
        """
        Plot confusion matrix

        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Optional path to save figure
            class_names: Optional class names for labels

        Returns:
            Matplotlib figure
        """
        cm = confusion_matrix(y_true, y_pred)

        if class_names is None:
            class_names = ['Non-Compliant', 'Compliant']

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names,
                   yticklabels=class_names, ax=ax, cbar_kws={'label': 'Count'})

        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")

        return fig

    @staticmethod
    def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray,
                      save_path: str = None) -> plt.Figure:
        """
        Plot ROC curve

        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            save_path: Optional path to save figure

        Returns:
            Matplotlib figure
        """
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to: {save_path}")

        return fig

    @staticmethod
    def plot_metrics_comparison(metrics_dict: Dict[str, Dict],
                               save_path: str = None) -> plt.Figure:
        """
        Plot comparison of different models' metrics

        Args:
            metrics_dict: Dictionary of {model_name: metrics}
            save_path: Optional path to save figure

        Returns:
            Matplotlib figure
        """
        metric_names = ['accuracy', 'precision', 'recall', 'f1_score']
        models = list(metrics_dict.keys())

        data = {metric: [] for metric in metric_names}
        for model in models:
            for metric in metric_names:
                data[metric].append(metrics_dict[model].get(metric, 0))

        x = np.arange(len(models))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, metric in enumerate(metric_names):
            offset = width * (i - len(metric_names) / 2)
            ax.bar(x + offset, data[metric], width, label=metric.replace('_', ' ').title())

        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Metrics comparison saved to: {save_path}")

        return fig

    @staticmethod
    def generate_classification_report(y_true: np.ndarray, y_pred: np.ndarray,
                                      class_names: List[str] = None) -> str:
        """
        Generate detailed classification report

        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Optional class names

        Returns:
            Classification report string
        """
        if class_names is None:
            class_names = ['Non-Compliant', 'Compliant']

        report = classification_report(y_true, y_pred, target_names=class_names)
        return report

    @staticmethod
    def save_metrics_to_json(metrics: Dict, filepath: str):
        """
        Save metrics to JSON file

        Args:
            metrics: Metrics dictionary
            filepath: Path to save JSON file
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=4)

        print(f"Metrics saved to: {filepath}")

    @staticmethod
    def create_metrics_summary(metrics: Dict) -> pd.DataFrame:
        """
        Create a summary DataFrame of metrics

        Args:
            metrics: Metrics dictionary

        Returns:
            Pandas DataFrame
        """
        summary_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity'],
            'Value': [
                metrics['accuracy'],
                metrics['precision'],
                metrics['recall'],
                metrics['f1_score'],
                metrics.get('specificity', 0.0)
            ]
        }

        df = pd.DataFrame(summary_data)
        df['Value'] = df['Value'].apply(lambda x: f"{x:.4f}")

        return df


class PerformanceMonitor:
    """
    Monitor and track system performance over time
    """

    def __init__(self):
        """Initialize performance monitor"""
        self.history = []

    def log_prediction(self, prediction_result: Dict):
        """
        Log a single prediction result

        Args:
            prediction_result: Dictionary containing prediction details
        """
        self.history.append(prediction_result)

    def get_statistics(self) -> Dict:
        """
        Get performance statistics from logged predictions

        Returns:
            Statistics dictionary
        """
        if not self.history:
            return {}

        inference_times = [r['inference_time'] for r in self.history if 'inference_time' in r]
        confidences = [r['hybrid_prediction']['confidence'] for r in self.history
                      if 'hybrid_prediction' in r]

        stats = {
            'total_predictions': len(self.history),
            'avg_inference_time': float(np.mean(inference_times)) if inference_times else 0,
            'max_inference_time': float(np.max(inference_times)) if inference_times else 0,
            'min_inference_time': float(np.min(inference_times)) if inference_times else 0,
            'avg_confidence': float(np.mean(confidences)) if confidences else 0,
        }

        return stats

    def reset(self):
        """Reset the history"""
        self.history = []


def calculate_operational_impact(metrics: Dict, manual_inspection_time: float = 300.0,
                                 ai_inspection_time: float = 5.0) -> Dict:
    """
    Calculate operational impact of AI system vs manual inspection

    Args:
        metrics: System performance metrics
        manual_inspection_time: Average time for manual inspection (seconds)
        ai_inspection_time: Average time for AI inspection (seconds)

    Returns:
        Operational impact metrics
    """
    time_saved_per_inspection = manual_inspection_time - ai_inspection_time
    time_reduction_percentage = (time_saved_per_inspection / manual_inspection_time) * 100

    # Estimate reliability improvement based on accuracy
    accuracy = metrics.get('accuracy', 0.0)
    manual_accuracy = 0.85  # Assumed baseline for manual inspection

    reliability_improvement = (accuracy - manual_accuracy) / manual_accuracy * 100

    impact = {
        'time_saved_per_inspection_seconds': time_saved_per_inspection,
        'time_reduction_percentage': time_reduction_percentage,
        'ai_inspection_time': ai_inspection_time,
        'manual_inspection_time': manual_inspection_time,
        'reliability_improvement_percentage': reliability_improvement,
        'ai_accuracy': accuracy,
        'assumed_manual_accuracy': manual_accuracy,
        'estimated_cost_reduction': time_reduction_percentage * 0.8  # Rough estimate
    }

    return impact


if __name__ == "__main__":
    # Test metrics calculator
    print("Testing Metrics Calculator...")

    # Generate sample data
    np.random.seed(42)
    y_true = np.random.randint(0, 2, 100)
    y_pred = np.random.randint(0, 2, 100)
    y_prob = np.random.random(100)

    # Calculate metrics
    calculator = MetricsCalculator()
    metrics = calculator.calculate_all_metrics(y_true, y_pred, y_prob)

    print("\nMetrics:")
    for key, value in metrics.items():
        if key not in ['confusion_matrix', 'roc_curve']:
            print(f"  {key}: {value}")

    # Create summary
    summary = calculator.create_metrics_summary(metrics)
    print("\nMetrics Summary:")
    print(summary)

    # Calculate operational impact
    impact = calculate_operational_impact(metrics)
    print("\nOperational Impact:")
    for key, value in impact.items():
        print(f"  {key}: {value:.2f}")
