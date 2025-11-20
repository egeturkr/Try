"""
Evaluation Script for Safety Compliance System
Comprehensive evaluation with metrics and visualizations
"""

import argparse
import yaml
import numpy as np
from pathlib import Path
import sys
from loguru import logger
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).parent.parent))

from src.data_processing.data_loader import SafetyDataLoader
from src.models.hybrid_model import HybridSafetyModel
from src.utils.metrics import MetricsCalculator, calculate_operational_impact


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Evaluate Safety Compliance System")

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
        help='Path to test dataset'
    )
    parser.add_argument(
        '--model-dir',
        type=str,
        default='models/saved_models',
        help='Directory containing trained models'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results',
        help='Directory to save evaluation results'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate visualization plots'
    )

    return parser.parse_args()


def evaluate_model(config_path: str, data_path: str, model_dir: str,
                   output_dir: str, visualize: bool = True):
    """
    Comprehensive model evaluation

    Args:
        config_path: Path to configuration file
        data_path: Path to test dataset
        model_dir: Directory containing trained models
        output_dir: Directory to save results
        visualize: Whether to generate visualizations
    """
    logger.info("=" * 70)
    logger.info("COMPREHENSIVE EVALUATION - WORKPLACE SAFETY COMPLIANCE SYSTEM")
    logger.info("=" * 70)

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load test data
    logger.info("\n[1/5] Loading Test Dataset...")
    data_loader = SafetyDataLoader(config_path)

    if not Path(data_path).exists():
        logger.error(f"Dataset not found: {data_path}")
        logger.info("Creating sample dataset for demonstration...")
        from src.data_processing.data_loader import create_sample_dataset
        create_sample_dataset(data_path, num_samples=100)

    images, labels, paths = data_loader.load_dataset(data_path, annotation_type="folder")

    # Use test split
    splits = data_loader.split_dataset(images, labels, paths)
    X_test, y_test, test_paths = splits['test']

    logger.info(f"Test set size: {len(X_test)} images")
    logger.info(f"Positive samples (compliant): {np.sum(y_test)}")
    logger.info(f"Negative samples (non-compliant): {len(y_test) - np.sum(y_test)}")

    # Load hybrid model
    logger.info("\n[2/5] Loading Hybrid Model...")
    ml_model_path = Path(model_dir) / "ml_classifier.pkl"

    hybrid_model = HybridSafetyModel(
        config_path=config_path,
        ml_model_path=str(ml_model_path) if ml_model_path.exists() else None
    )

    model_info = hybrid_model.get_model_info()
    logger.info(f"Model configuration: {model_info}")

    # Run predictions
    logger.info("\n[3/5] Running Predictions...")
    predictions = []
    probabilities = []
    inference_times = []

    for i, image in enumerate(X_test):
        if (i + 1) % 10 == 0:
            logger.info(f"  Processing image {i + 1}/{len(X_test)}...")

        # Denormalize if needed
        if image.max() <= 1.0:
            img = (image * 255).astype(np.uint8)
        else:
            img = image

        result = hybrid_model.predict(img, return_detailed=False)

        predictions.append(int(result['hybrid_prediction']['is_compliant']))
        probabilities.append(result['hybrid_prediction']['confidence'])
        inference_times.append(result['inference_time'])

    predictions = np.array(predictions)
    probabilities = np.array(probabilities)

    logger.info("Predictions completed!")

    # Calculate metrics
    logger.info("\n[4/5] Calculating Metrics...")
    calculator = MetricsCalculator()

    # Get probabilities for positive class
    y_prob = probabilities.copy()
    # Adjust probabilities: if prediction is 0 (non-compliant), use 1-confidence
    for i in range(len(predictions)):
        if predictions[i] == 0:
            y_prob[i] = 1 - y_prob[i]

    metrics = calculator.calculate_all_metrics(y_test, predictions, y_prob)

    # Add inference time metrics
    metrics['mean_inference_time'] = float(np.mean(inference_times))
    metrics['std_inference_time'] = float(np.std(inference_times))
    metrics['max_inference_time'] = float(np.max(inference_times))
    metrics['min_inference_time'] = float(np.min(inference_times))

    # Print metrics
    logger.info("\n" + "=" * 70)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 70)
    logger.info(f"\n{'Metric':<30} {'Value':<20}")
    logger.info("-" * 50)
    logger.info(f"{'Accuracy':<30} {metrics['accuracy']:.4f}")
    logger.info(f"{'Precision':<30} {metrics['precision']:.4f}")
    logger.info(f"{'Recall (Sensitivity)':<30} {metrics['recall']:.4f}")
    logger.info(f"{'Specificity':<30} {metrics['specificity']:.4f}")
    logger.info(f"{'F1-Score':<30} {metrics['f1_score']:.4f}")
    if 'roc_auc' in metrics:
        logger.info(f"{'ROC-AUC':<30} {metrics['roc_auc']:.4f}")
    logger.info("-" * 50)
    logger.info(f"{'True Positives':<30} {metrics['true_positives']}")
    logger.info(f"{'True Negatives':<30} {metrics['true_negatives']}")
    logger.info(f"{'False Positives':<30} {metrics['false_positives']}")
    logger.info(f"{'False Negatives':<30} {metrics['false_negatives']}")
    logger.info("-" * 50)
    logger.info(f"{'Mean Inference Time':<30} {metrics['mean_inference_time']:.4f}s")
    logger.info(f"{'Std Inference Time':<30} {metrics['std_inference_time']:.4f}s")
    logger.info("=" * 70)

    # Classification report
    logger.info("\nClassification Report:")
    report = calculator.generate_classification_report(y_test, predictions)
    logger.info("\n" + report)

    # Calculate operational impact
    logger.info("\n[5/5] Calculating Operational Impact...")
    operational_impact = calculate_operational_impact(
        metrics,
        manual_inspection_time=300.0,  # 5 minutes
        ai_inspection_time=metrics['mean_inference_time']
    )

    logger.info("\n" + "=" * 70)
    logger.info("OPERATIONAL IMPACT ANALYSIS")
    logger.info("=" * 70)
    logger.info(f"\n{'Metric':<40} {'Value':<20}")
    logger.info("-" * 60)
    logger.info(f"{'Time Saved per Inspection':<40} {operational_impact['time_saved_per_inspection_seconds']:.2f}s")
    logger.info(f"{'Time Reduction':<40} {operational_impact['time_reduction_percentage']:.2f}%")
    logger.info(f"{'Reliability Improvement':<40} {operational_impact['reliability_improvement_percentage']:.2f}%")
    logger.info(f"{'Estimated Cost Reduction':<40} {operational_impact['estimated_cost_reduction']:.2f}%")
    logger.info("=" * 70)

    # Save metrics to JSON
    metrics_path = output_dir / "evaluation_metrics.json"
    calculator.save_metrics_to_json(metrics, str(metrics_path))
    logger.info(f"\nMetrics saved to: {metrics_path}")

    # Save operational impact
    import json
    impact_path = output_dir / "operational_impact.json"
    with open(impact_path, 'w') as f:
        json.dump(operational_impact, f, indent=4)
    logger.info(f"Operational impact saved to: {impact_path}")

    # Generate visualizations
    if visualize:
        logger.info("\nGenerating Visualizations...")

        # Confusion Matrix
        logger.info("  - Confusion Matrix")
        fig_cm = calculator.plot_confusion_matrix(
            y_test, predictions,
            save_path=str(output_dir / "confusion_matrix.png")
        )
        plt.close(fig_cm)

        # ROC Curve
        if 'roc_auc' in metrics:
            logger.info("  - ROC Curve")
            fig_roc = calculator.plot_roc_curve(
                y_test, y_prob,
                save_path=str(output_dir / "roc_curve.png")
            )
            plt.close(fig_roc)

        # Confidence distribution
        logger.info("  - Confidence Distribution")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(probabilities, bins=20, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Confidence Score', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Confidence Score Distribution', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "confidence_distribution.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

        # Inference time distribution
        logger.info("  - Inference Time Distribution")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(inference_times, bins=20, edgecolor='black', alpha=0.7, color='orange')
        ax.set_xlabel('Inference Time (seconds)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Inference Time Distribution', fontsize=14, fontweight='bold')
        ax.axvline(np.mean(inference_times), color='red', linestyle='--',
                  label=f'Mean: {np.mean(inference_times):.4f}s')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "inference_time_distribution.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

        logger.info(f"\nVisualizations saved to: {output_dir}")

    # Generate summary report
    logger.info("\nGenerating Summary Report...")
    summary_path = output_dir / "evaluation_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("WORKPLACE SAFETY COMPLIANCE SYSTEM - EVALUATION SUMMARY\n")
        f.write("=" * 70 + "\n\n")

        f.write("DATASET INFORMATION\n")
        f.write("-" * 70 + "\n")
        f.write(f"Test samples: {len(X_test)}\n")
        f.write(f"Compliant samples: {np.sum(y_test)}\n")
        f.write(f"Non-compliant samples: {len(y_test) - np.sum(y_test)}\n\n")

        f.write("MODEL CONFIGURATION\n")
        f.write("-" * 70 + "\n")
        for key, value in model_info.items():
            f.write(f"{key}: {value}\n")
        f.write("\n")

        f.write("PERFORMANCE METRICS\n")
        f.write("-" * 70 + "\n")
        f.write(f"Accuracy:     {metrics['accuracy']:.4f}\n")
        f.write(f"Precision:    {metrics['precision']:.4f}\n")
        f.write(f"Recall:       {metrics['recall']:.4f}\n")
        f.write(f"F1-Score:     {metrics['f1_score']:.4f}\n")
        f.write(f"Specificity:  {metrics['specificity']:.4f}\n")
        if 'roc_auc' in metrics:
            f.write(f"ROC-AUC:      {metrics['roc_auc']:.4f}\n")
        f.write("\n")

        f.write("CONFUSION MATRIX\n")
        f.write("-" * 70 + "\n")
        cm = metrics['confusion_matrix']
        f.write(f"                Predicted Negative  Predicted Positive\n")
        f.write(f"Actual Negative       {cm[0][0]:<15}  {cm[0][1]:<15}\n")
        f.write(f"Actual Positive       {cm[1][0]:<15}  {cm[1][1]:<15}\n\n")

        f.write("INFERENCE TIME\n")
        f.write("-" * 70 + "\n")
        f.write(f"Mean:  {metrics['mean_inference_time']:.4f}s\n")
        f.write(f"Std:   {metrics['std_inference_time']:.4f}s\n")
        f.write(f"Min:   {metrics['min_inference_time']:.4f}s\n")
        f.write(f"Max:   {metrics['max_inference_time']:.4f}s\n\n")

        f.write("OPERATIONAL IMPACT\n")
        f.write("-" * 70 + "\n")
        for key, value in operational_impact.items():
            f.write(f"{key}: {value:.2f}\n")
        f.write("\n")

        f.write("=" * 70 + "\n")

    logger.info(f"Summary report saved to: {summary_path}")

    logger.info("\n" + "=" * 70)
    logger.info("EVALUATION COMPLETED SUCCESSFULLY")
    logger.info("=" * 70)

    return metrics, operational_impact


def main():
    """Main evaluation function"""
    args = parse_args()

    logger.info("Starting Evaluation Pipeline...")

    evaluate_model(
        config_path=args.config,
        data_path=args.data_path,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        visualize=args.visualize
    )


if __name__ == "__main__":
    main()
