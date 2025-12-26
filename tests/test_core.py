import pytest
import pandas as pd
import numpy as np
from backend.src.data_processor import DiabetesPreprocessor
from backend.src.predictor import DiabetesPredictor
from backend.src.utils import SELECTED_FEATURES

# Mock Data
@pytest.fixture
def mock_df():
    return pd.DataFrame({
        'Pregnancies': [1, 0, 5],
        'Glucose': [100, 0, 150], # 0 should be replaced
        'BloodPressure': [70, 0, 80],
        'SkinThickness': [20, 0, 30],
        'Insulin': [80, 0, 200],
        'BMI': [25.0, 0, 32.0],
        'Age': [30, 25, 50],
        'Outcome': [0, 0, 1]
    })

def test_preprocessing_zeros(mock_df):
    processor = DiabetesPreprocessor()
    # We strip Outcome for preprocessing usually, but passing simple df
    # logic in preprocess handles selected features.
    
    # Fit on data
    processed = processor.preprocess(mock_df, training=True)
    
    # Check if we have NaN or different values where 0 was
    # The imputer (Median) should fill NaNs. 
    # Median of Glucose [100, NaN, 150] -> 125. 
    # Scaled value will be standardized.
    
    assert processed.shape[1] == len(SELECTED_FEATURES)
    assert not np.isnan(processed).any(), "There should be no NaNs after imputation"

def test_prediction_structure():
    # This requires model to be trained and artifacts to exist.
    # We assume training ran successfully in previous step.
    try:
        predictor = DiabetesPredictor()
    except Exception:
        pytest.skip("Model artifacts not found, skipping prediction test")
    
    patient = {
        'Pregnancies': 1,
        'Glucose': 100,
        'BloodPressure': 70,
        'SkinThickness': 20,
        'Insulin': 80,
        'BMI': 25.0,
        'Age': 30
    }
    
    result = predictor.predict_patient(patient)
    assert 'outcome' in result
    assert 'probability' in result
    assert result['outcome'] in [0, 1]
    assert 0 <= result['probability'] <= 1

def test_advice_generation():
    predictor = DiabetesPredictor()
    
    # Case: Diabetic High Risk
    patient_risk = {'Glucose': 200, 'BMI': 35}
    advice = predictor.generate_advice(patient_risk, prediction=1)
    assert any("High Risk" in a for a in advice)
    assert any("Glucose" in a for a in advice)
    assert any("BMI" in a for a in advice)
    
    # Case: Low Risk
    patient_ok = {'Glucose': 90, 'BMI': 22}
    advice = predictor.generate_advice(patient_ok, prediction=0)
    assert any("Low Risk" in a for a in advice)
