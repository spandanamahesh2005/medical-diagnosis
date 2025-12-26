import os

# Project Paths
# backend/src/utils.py -> backend/src -> backend -> root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'backend', 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'backend', 'model')

# Feature Configs - Medical Diabetes Risk Prediction Only
DATASETS = {
    'diabetes': {
        'url': "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
        'columns': [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
        ],
        # Extended feature set including medical and lifestyle factors
        'features': [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
            'Insulin', 'BMI', 'Age', 'PhysicalActivityLevel', 'SmokingStatus',
            'AlcoholConsumption', 'SleepDuration', 'FamilyHistory', 
            'WaistCircumference', 'HbA1c'
        ],
        'numerical_features': [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
            'Insulin', 'BMI', 'Age', 'SleepDuration', 'WaistCircumference', 'HbA1c'
        ],
        'categorical_features': [
            'PhysicalActivityLevel', 'SmokingStatus', 'AlcoholConsumption', 'FamilyHistory'
        ],
        'target': 'Outcome',
        'zero_invalid_cols': ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'WaistCircumference'],
        'filename': 'diabetes_extended.csv',
        'model_file': 'diabetes_knn.joblib',
        'scaler_file': 'diabetes_scaler.joblib',
        'imputer_file': 'diabetes_imputer.joblib',
        'encoder_file': 'diabetes_encoder.joblib',
        'train_data_file': 'diabetes_train_data.joblib'
    }
}

# Legacy support helpers (defaults to diabetes)
DEFAULT_DATASET = 'diabetes'
TARGET_COLUMN = DATASETS['diabetes']['target']
MODEL_PATH = os.path.join(MODEL_DIR, DATASETS['diabetes']['model_file'])
SCALER_PATH = os.path.join(MODEL_DIR, DATASETS['diabetes']['scaler_file'])
DATA_FILE_PATH = os.path.join(DATA_DIR, DATASETS['diabetes']['filename'])
SELECTED_FEATURES = DATASETS['diabetes']['features']

