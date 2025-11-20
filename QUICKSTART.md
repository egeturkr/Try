# Quick Start Guide

Get up and running with the Workplace Safety Compliance Monitor in 5 minutes!

## ⚡ Installation

```bash
# 1. Clone repository
git clone https://github.com/yourusername/workplace-safety-monitor.git
cd workplace-safety-monitor

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 🚀 Usage Options

### Option 1: Web Dashboard (Recommended)

Launch the interactive Streamlit dashboard:

```bash
streamlit run src/dashboard/app.py
```

Then:
1. Open your browser to `http://localhost:8501`
2. Upload a workplace image
3. Click "Analyze Safety Compliance"
4. View results and compliance status

### Option 2: Python Script

```python
from src.models.hybrid_model import HybridSafetyModel
import cv2

# Initialize model
model = HybridSafetyModel()

# Load and analyze image
image = cv2.imread("workplace_image.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

result = model.predict(image)

# Print results
print(f"Compliant: {result['hybrid_prediction']['is_compliant']}")
print(f"Confidence: {result['hybrid_prediction']['confidence']:.2%}")
print(f"Missing PPE: {result['vision_result']['missing_ppe']}")
```

### Option 3: Command Line

```bash
# Create sample dataset
python -c "from src.data_processing.data_loader import create_sample_dataset; create_sample_dataset('data/raw', 100)"

# Train ML classifier
python src/train.py --data-path data/raw --train-ml

# Evaluate model
python src/evaluate.py --data-path data/raw --visualize
```

## 📊 Using Your Own Dataset

### Folder Structure Format

Organize your images as:

```
my_dataset/
├── compliant/
│   ├── worker_with_helmet_1.jpg
│   ├── worker_with_vest_2.jpg
│   └── ...
└── non_compliant/
    ├── worker_no_helmet_1.jpg
    ├── unsafe_behavior_2.jpg
    └── ...
```

Then train:

```bash
python src/train.py --data-path my_dataset --train-ml
```

### CSV Format

Create a CSV file:

```csv
image_path,label
images/safe1.jpg,1
images/unsafe1.jpg,0
images/safe2.jpg,1
```

Update data loader to use CSV:

```python
from src.data_processing.data_loader import SafetyDataLoader

loader = SafetyDataLoader()
images, labels, paths = loader.load_dataset("dataset.csv", annotation_type="csv")
```

## 🎯 Common Tasks

### Task 1: Test with Pre-trained Model

The system works out-of-the-box with pre-trained YOLOv8:

```bash
streamlit run src/dashboard/app.py
```

Upload any workplace image to test immediately!

### Task 2: Train on Custom Data

```bash
# 1. Prepare your dataset in folder structure
# 2. Train ML classifier
python src/train.py --data-path your_dataset --train-ml --epochs 50

# 3. Evaluate
python src/evaluate.py --data-path your_dataset --visualize
```

### Task 3: Adjust Configuration

Edit `config/config.yaml`:

```yaml
# Adjust confidence threshold
hybrid_model:
  confidence_threshold: 0.75  # Default: 0.7

# Change ensemble weights
hybrid_model:
  vision_weight: 0.7  # Default: 0.6
  ml_weight: 0.3      # Default: 0.4

# Modify required PPE
ppe_detection:
  required_ppe:
    - "helmet"
    - "vest"
    - "gloves"  # Add more items
```

### Task 4: Export Results

```bash
# Run evaluation with visualizations
python src/evaluate.py \
    --data-path data/raw \
    --output-dir results \
    --visualize

# Results saved in results/:
# - evaluation_metrics.json
# - confusion_matrix.png
# - roc_curve.png
# - evaluation_summary.txt
```

## 🔧 Troubleshooting

### Issue: CUDA not available

**Solution**: The system automatically uses CPU if GPU is not available. To force GPU:

```python
# Check in config/config.yaml
performance:
  use_gpu: true
```

### Issue: Out of memory

**Solution**: Reduce batch size:

```bash
python src/train.py --batch-size 8  # Default: 16
```

### Issue: Import errors

**Solution**: Ensure virtual environment is activated and dependencies installed:

```bash
source venv/bin/activate
pip install -r requirements.txt
```

### Issue: Model not found

**Solution**: YOLOv8 will download automatically on first use. For ML model:

```bash
# Train the ML classifier first
python src/train.py --data-path data/raw --train-ml
```

## 📚 Next Steps

1. **Read the full README**: [README.md](README.md)
2. **Explore the dashboard**: Try all tabs and features
3. **Train on your data**: Prepare and train on domain-specific images
4. **Customize configuration**: Adjust thresholds and parameters
5. **Review evaluation metrics**: Analyze system performance

## 💡 Tips

- **Start small**: Test with 100-200 images before scaling up
- **Balance dataset**: Ensure roughly equal compliant/non-compliant samples
- **Adjust thresholds**: Tune confidence_threshold based on your use case
- **Use GPU**: Significantly faster inference with CUDA-enabled GPU
- **Monitor performance**: Check metrics regularly during training

## 🆘 Getting Help

- **Documentation**: See [README.md](README.md) for detailed information
- **Issues**: Report bugs on GitHub Issues
- **Configuration**: Review `config/config.yaml` for all settings
- **Examples**: Check `src/` for example scripts

---

Happy monitoring! 🦺
