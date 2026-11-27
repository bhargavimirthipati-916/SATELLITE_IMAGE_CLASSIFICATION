# Satellite Image Classification Using Deep Learning

A deep learning project that classifies satellite images into 10 land-use and land-cover categories using **MobileNetV2** and the **EuroSAT dataset**.

## Project Overview

This project uses a pretrained MobileNetV2 model with transfer learning to classify satellite images. A Flask web application allows users to upload an image and view the predicted class and confidence score.

## Technologies Used

- Python
- PyTorch
- MobileNetV2
- EuroSAT Dataset
- Flask
- HTML, CSS, JavaScript
- NumPy, Pillow, Matplotlib, Scikit-learn

## Dataset

The project uses the EuroSAT dataset containing 10 classes:

1. AnnualCrop
2. Forest
3. HerbaceousVegetation
4. Highway
5. Industrial
6. Pasture
7. PermanentCrop
8. Residential
9. River
10. SeaLake

The dataset contains approximately 27,000 RGB satellite images.

## Model Performance

| Metric | Result |
|---|---:|
| Validation Accuracy | 84.10% |
| Test Accuracy | 84.17% |

## Project Features

- Satellite image upload
- Image preview
- Deep learning-based prediction
- Predicted class and confidence score
- Top 3 predictions
- Flask backend
- Responsive web interface

## Project Structure

```text
SATELLITE_IMAGE_CLASSIFICATION/
├── app.py
├── config.py
├── predict.py
├── train_model.py
├── evaluate_model.py
├── explore_dataset.py
├── prepare_dataset.py
├── requirements.txt
├── README.md
├── PROJECT_PROGRESS.md
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── main.js
└── model/
    └── mobilenetv2_eurosat.pth
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/bhargavimirthipati-916/SATELLITE_IMAGE_CLASSIFICATION.git
cd SATELLITE_IMAGE_CLASSIFICATION
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the dataset

```bash
python prepare_dataset.py
```

### 6. Train the model

```bash
python train_model.py
```

### 7. Evaluate the model

```bash
python evaluate_model.py
```

### 8. Run the web application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

**Note:** The trained model checkpoint must be available at `model/mobilenetv2_eurosat.pth` before running predictions. The dataset and virtual environment should not be uploaded to GitHub.

## Author
Mirthipati Leela Bhargavi
Satellite Image Classification Using Deep Learning - 
