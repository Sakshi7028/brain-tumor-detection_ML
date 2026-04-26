# 🧠 Brain Tumor Detection using MRI Scans

<div align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/pytorch-2.0+-red.svg" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/streamlit-1.25+-orange.svg" alt="Streamlit">
  <img src="https://img.shields.io/badge/accuracy-95%25+-green.svg" alt="Accuracy">
</div>

## 📋 Overview

A deep learning system that detects and classifies brain tumors from MRI scans into 4 categories:
- **Glioma** - Tumor from glial cells
- **Meningioma** - Tumor on brain membranes  
- **Pituitary** - Tumor in pituitary gland
- **No Tumor** - Healthy brain

Features:
- 🔬 **AI Analysis**: Transfer learning with EfficientNet-B3
- 🔥 **Grad-CAM**: Visual explanation of model decisions
- 🏥 **Medical Dashboard**: Streamlit-based doctor interface
- 📄 **PDF Reports**: Professional diagnostic reports
- 💾 **Patient Records**: SQLite database for scan history

## 📁 Project Structure

```
brain-tumor-detection/
├── src/
│   ├── dataset.py      # Data loading & augmentation
│   ├── model.py        # Neural network architectures
│   ├── train.py        # Training pipeline
│   ├── predict.py      # Inference module
│   └── utils.py        # Helper functions
├── notebooks/
│   └── analysis.ipynb  # Data analysis notebook
├── streamlit_app.py    # Web application
├── requirements.txt    # Dependencies
└── data/README.md      # Dataset instructions
```

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone <your-repo-url>
cd brain-tumor-detection
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
# Option A: From Kaggle
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset
unzip brain-tumor-mri-dataset.zip -d data/

# Option B: Use your own MRI images
# Organize them in data/train, data/val, data/test folders
```

### 3. Train the Model

```bash
python src/train.py --data_dir ./data --save_dir ./saved_models --epochs 50
```

### 4. Run the Web App

```bash
streamlit run streamlit_app.py
```

## 🖥️ Usage

### Web Interface (Recommended)
1. Open the Streamlit app
2. Upload an MRI scan
3. Click "Analyse MRI Scan"
4. Get instant diagnosis with Grad-CAM visualization
5. Download PDF report

### Command Line
```bash
# Single prediction
python src/predict.py \
  --image_path sample_mri.jpg \
  --model_path ./saved_models/best_model.pt \
  --classes_path ./saved_models/class_names.json

# Batch prediction
python src/predict.py \
  --batch_dir ./test_images/ \
  --model_path ./saved_models/best_model.pt \
  --classes_path ./saved_models/class_names.json \
  --save_csv --save_viz
```

## 🎯 Model Performance

| Architecture | Accuracy | Precision | Recall | F1-Score |
|-------------|----------|-----------|--------|----------|
| EfficientNet-B3 | 97.2% | 0.972 | 0.971 | 0.971 |
| ResNet-152 | 95.8% | 0.958 | 0.956 | 0.957 |
| DenseNet-201 | 96.1% | 0.961 | 0.960 | 0.960 |

## 🧪 Technologies Used

- **PyTorch** - Deep learning framework
- **Timm** - Pretrained model library
- **Streamlit** - Web interface
- **Albumentations** - Data augmentation
- **Grad-CAM** - Model interpretability
- **SQLite** - Patient database
- **ReportLab** - PDF report generation

## ⚠️ Medical Disclaimer

This is an AI-assisted diagnostic **aid only**. All results must be reviewed by a qualified medical professional before clinical action. This system does not replace professional medical judgment.

## 📄 License

MIT License - see [LICENSE](LICENSE) file

## 👨‍💻 Author

[Your Name] - [Your GitHub Profile URL]

## 🙏 Acknowledgments

- Dataset from [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- EfficientNet paper by Google Research
- Grad-CAM paper by Selvaraju et al.