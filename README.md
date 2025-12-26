# Medical AI - Diabetes Risk Predictor

A comprehensive machine learning system for Type 2 Diabetes risk assessment using clinical and lifestyle factors. Built with **FastAPI backend**, **Streamlit frontend**, and **K-Nearest Neighbors (KNN)** classification.

## ⚠️ IMPORTANT DISCLAIMER
**This tool is for educational and research purposes only.** It is NOT a medical diagnostic instrument and should NOT replace professional medical evaluation. Always consult a licensed healthcare provider for medical advice, diagnosis, or treatment.

## Features & Clinical Parameters

The system analyzes **14 clinical and lifestyle factors** for diabetes risk assessment:

### Clinical Measurements
- **Glucose**: Fasting blood glucose level (mg/dL)
- **Blood Pressure**: Systolic blood pressure (mmHg)
- **BMI**: Body Mass Index (kg/m²)
- **Waist Circumference**: Abdominal circumference (cm)
- **HbA1c**: Glycated hemoglobin (3-month glucose average %)
- **Insulin**: Fasting insulin level (µU/mL)
- **Skin Fold Thickness**: Triceps skin fold measurement (mm)

### Demographics & History
- **Pregnancies**: Number of pregnancies (applicable for women)
- **Age**: Patient age in years
- **Family History**: Whether first-degree relatives have diabetes (Yes/No)

### Lifestyle Factors
- **Physical Activity Level**: Exercise intensity (Low/Moderate/High)
- **Sleep Duration**: Average hours of sleep per night
- **Smoking Status**: Smoking history (Never/Former/Current)
- **Alcohol Consumption**: Typical alcohol intake (None/Moderate/Heavy)

## Architecture

```
medical-diagnosis/
├── backend/
│   ├── main.py                 # FastAPI server
│   ├── src/
│   │   ├── model_trainer.py    # Model training & visualization
│   │   ├── data_processor.py   # Data preprocessing & encoding
│   │   ├── predictor.py        # Prediction logic & advice generation
│   │   └── utils.py            # Configuration & constants
│   ├── data/                   # Datasets
│   └── model/                  # Trained models & scalers
├── frontend/
│   └── app.py                  # Streamlit UI
├── tests/
│   └── test_core.py            # Unit tests
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 74.68% |
| Precision | 66.67% |
| Recall | 55.56% |
| F1 Score | 60.61% |
| ROC AUC | 76.72% |
| Best K (Neighbors) | 19 |

**Training Method**: Stratified 80/20 split with 5-fold cross-validation using GridSearchCV

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model (One-time setup)
Train the KNN model on clinical data and generate decision boundary visualizations:
```bash
python -m backend.src.model_trainer
```
This creates:
- Trained KNN model (`diabetes_knn.joblib`)
- Scaler and imputer artifacts
- Decision boundary plots (PCA-based 2D visualizations)
- Confusion matrix
- Performance metrics (`metrics.json`)

### 3. Run the Backend Server
Start the FastAPI server in a terminal:
```bash
uvicorn backend.main:app --reload --port 8000
```
The API will be available at `http://localhost:8000`
- Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### 4. Run the Frontend Application
Start the Streamlit UI in a **new terminal**:
```bash
streamlit run frontend/app.py
```
The interface will open at `http://localhost:8501`

## Usage

### Via Streamlit Interface
1. Navigate to `http://localhost:8501`
2. Enter patient clinical parameters in the sidebar
3. Click "🔍 Predict Diabetes Risk"
4. View personalized recommendations and similar cases from training data
5. Generate and download PDF report

### Via API (curl/Python)
```python
import requests

payload = {
    "dataset": "diabetes",
    "data": {
        "Pregnancies": 2,
        "Glucose": 145,
        "BloodPressure": 130,
        "SkinThickness": 25,
        "Insulin": 120,
        "BMI": 28.5,
        "Age": 42,
        "PhysicalActivityLevel": "Moderate",
        "SmokingStatus": "Never",
        "AlcoholConsumption": "Moderate",
        "SleepDuration": 7.5,
        "FamilyHistory": "Yes",
        "WaistCircumference": 92,
        "HbA1c": 6.2
    }
}

response = requests.post("http://localhost:8000/predict", json=payload)
print(response.json())
```

## Output

The system returns:
1. **Prediction**: Diabetic / Non-Diabetic classification
2. **Probability**: Confidence score (0-1)
3. **Clinical Recommendations**: Personalized health insights based on input parameters
4. **Similar Cases**: 5 nearest neighbors from training data for comparison
5. **Decision Boundaries**: 2D PCA-based visualizations
6. **PDF Report**: Downloadable clinical assessment summary

## Data Preprocessing Pipeline

1. **Zero Handling**: Replace zeros with NaN in clinical measurements (Glucose, BP, BMI, etc.)
2. **Categorical Encoding**: Label encode lifestyle factors (Activity Level, Smoking, Alcohol, Family History)
3. **Imputation**: Fill missing values using median strategy
4. **Scaling**: Standardize all features using StandardScaler

## Visualizations

### Decision Boundaries
- **Method**: Principal Component Analysis (PCA) on all 14 features
- **Output**: 2D scatter plots with decision regions
- **Includes**: Training set and test set visualizations

### Confusion Matrix
- Shows classification performance on test set
- Labels: Non-Diabetic vs. Diabetic

### Model Metrics
- Accuracy, Precision, Recall, F1 Score, ROC AUC
- Displayed in sidebar for easy reference

## Features Included

✅ Multi-parameter clinical assessment  
✅ Categorical and numerical feature handling  
✅ PCA-based 2D decision boundary visualization  
✅ K-Nearest Neighbors with GridSearchCV optimization  
✅ Nearest neighbor case retrieval for comparison  
✅ Comprehensive medical recommendations  
✅ PDF report generation  
✅ RESTful API with Swagger documentation  
✅ Educational disclaimer and medical context  

## Removed Features

The system now focuses exclusively on **diabetes risk prediction**:
- ❌ Removed: Social Network Ads dataset
- ❌ Removed: Age/Salary features (replaced with medical factors)
- ❌ Removed: Multi-dataset selection UI
- ❌ Removed: Non-medical advertising metrics

## Medical Context

**Risk Interpretation:**
- **RED (Diabetic/High Risk)**: HbA1c ≥ 6.5% or other clinical indicators suggest diabetes
- **GREEN (Non-Diabetic/Lower Risk)**: Favorable metabolic parameters; preventive care recommended

**When to Seek Medical Care:**
- Abnormal glucose levels (fasting >126 mg/dL indicates diabetes)
- HbA1c results in diabetic range
- Uncontrolled hypertension or obesity
- Family history with multiple risk factors
- Any diabetes-related symptoms (thirst, frequent urination, fatigue)

## Dependencies

- `fastapi`: Web framework
- `uvicorn`: ASGI server
- `streamlit`: Frontend UI
- `scikit-learn`: Machine learning (KNN, preprocessing, PCA)
- `pandas`: Data manipulation
- `numpy`: Numerical computing
- `matplotlib`, `seaborn`: Visualization
- `joblib`: Model serialization
- `fpdf`: PDF generation
- `pydantic`: Data validation

See `requirements.txt` for versions.

## Testing

Run unit tests:
```bash
pytest tests/
```

## Future Enhancements

- [ ] Integration with real medical databases
- [ ] Multi-model ensemble (Random Forest, SVM, Neural Networks)
- [ ] HIPAA-compliant data storage
- [ ] Electronic health record (EHR) integration
- [ ] Mobile application
- [ ] Longitudinal risk tracking
- [ ] Provider dashboard

## License

Educational tool. Not for clinical use without proper medical supervision.

## Acknowledgments

- **Data Source**: Pima Indians Diabetes Dataset
- **Framework**: Scikit-learn, Streamlit, FastAPI
- **Medical Context**: Type 2 Diabetes Prevention guidelines

---

**Last Updated**: December 2024  
**Version**: 2.0.0  
**Status**: Educational/Research Tool

