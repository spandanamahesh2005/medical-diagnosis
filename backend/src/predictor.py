import pandas as pd
import numpy as np
import os
from joblib import load
from backend.src.data_processor import DiabetesPreprocessor
from backend.src.utils import DATASETS, MODEL_DIR, DATA_DIR

class DiabetesPredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.imputers = {}
        self.encoders = {}
        self.train_data = {}
        self.preprocessors = {}
        
        # Load diabetes model (only dataset now)
        for name, config in DATASETS.items():
            self._load_dataset_artifacts(name, config)

    def _load_dataset_artifacts(self, name, config):
        path_model = os.path.join(MODEL_DIR, config['model_file'])
        path_scaler = os.path.join(MODEL_DIR, config['scaler_file'])
        path_imputer = os.path.join(MODEL_DIR, config['imputer_file'])
        path_encoder = os.path.join(MODEL_DIR, config['encoder_file'])
        path_train_data = os.path.join(MODEL_DIR, config['train_data_file'])
        
        if os.path.exists(path_model) and os.path.exists(path_scaler):
            self.models[name] = load(path_model)
            # Init preprocessor
            pp = DiabetesPreprocessor(dataset_name=name)
            pp.load_artifacts(path_imputer, path_scaler, path_encoder)
            self.preprocessors[name] = pp
            
            if os.path.exists(path_train_data):
                self.train_data[name] = load(path_train_data)
            
            print(f"✓ Loaded {name} model artifacts")
        else:
            print(f"⚠ Warning: Model artifacts for {name} not found.")

    def predict_patient(self, patient_dict, dataset_name='diabetes'):
        """
        Predicts diabetes risk for a patient based on clinical features.
        Returns prediction, probability, and processed features.
        """
        if dataset_name not in self.models:
            raise RuntimeError(f"Model for {dataset_name} not loaded.")

        preprocessor = self.preprocessors[dataset_name]
        model = self.models[dataset_name]
        config = DATASETS[dataset_name]

        # Convert to DataFrame with only required features
        features = config['features']
        input_data = {k: patient_dict.get(k) for k in features}
        
        input_df = pd.DataFrame([input_data])
        
        # Preprocess
        processed_input_np = preprocessor.preprocess(input_df, training=False)
        
        # Predict
        prediction = model.predict(processed_input_np)[0]
        probability = model.predict_proba(processed_input_np)[0][1]
        
        result = {
            "outcome": int(prediction),
            "probability": float(probability),
            "processed_features": processed_input_np.iloc[0].to_dict()
        }
        
        return result

    def get_neighbors(self, processed_features, dataset_name='diabetes', n=5):
        """
        Retrieve similar medical cases from training data (nearest neighbors).
        """
        if dataset_name not in self.models or dataset_name not in self.train_data:
            return []
        
        model = self.models[dataset_name]
        train_df = self.train_data[dataset_name]
        target_col = DATASETS[dataset_name]['target']
        feature_cols = DATASETS[dataset_name]['features']
        
        X_train = train_df[feature_cols]
        y_train = train_df['Outcome']
        
        query = pd.DataFrame([processed_features])
        
        distances, indices = model.kneighbors(query, n_neighbors=n)
        
        neighbors = []
        for i in range(n):
            idx = indices[0][i]
            dist = distances[0][i]
            neighbor_data = X_train.iloc[idx].to_dict()
            neighbor_data['Target'] = int(y_train.iloc[idx])
            neighbor_data['Distance'] = float(dist)
            neighbors.append(neighbor_data)
            
        return neighbors

    def generate_advice(self, patient_dict, prediction, dataset_name='diabetes'):
        """
        Generate personalized medical advice based on clinical parameters.
        All advice is medical/educational in nature.
        """
        advice = []
        
        # Main prediction message
        if prediction == 1:
            advice.append("⚠️ **ELEVATED DIABETES RISK**: The model indicates elevated risk of Type 2 diabetes.")
            advice.append("→ **Action**: Schedule an appointment with your primary care physician or endocrinologist.")
        else:
            advice.append("✅ **LOWER DIABETES RISK**: The model indicates lower risk of Type 2 diabetes at this time.")
            advice.append("→ **Action**: Continue preventive care and maintain healthy lifestyle habits.")
        
        advice.append("")
        advice.append("**Clinical Risk Factors Analysis:**")
        
        # Glucose analysis
        glucose = patient_dict.get('Glucose', 0)
        if glucose > 180:
            advice.append("🔴 **Glucose (>180 mg/dL)**: Critical level. Requires immediate medical attention.")
        elif glucose > 140:
            advice.append("🟠 **Glucose (140-180 mg/dL)**: Elevated. Discuss treatment options with your doctor.")
        elif glucose >= 100:
            advice.append("🟡 **Glucose (100-140 mg/dL)**: Impaired fasting glucose. Monitor closely.")
        else:
            advice.append("🟢 **Glucose (<100 mg/dL)**: Within normal fasting range.")
        
        # BMI analysis
        bmi = patient_dict.get('BMI', 0)
        if bmi > 35:
            advice.append("🔴 **BMI (>35)**: Severe obesity. Weight management is critical for diabetes prevention.")
        elif bmi > 30:
            advice.append("🟠 **BMI (30-35)**: Obese. Weight loss of 5-10% can significantly reduce diabetes risk.")
        elif bmi >= 25:
            advice.append("🟡 **BMI (25-30)**: Overweight. Aim for gradual weight loss through diet and exercise.")
        else:
            advice.append("🟢 **BMI (<25)**: Normal weight range.")
        
        # Blood Pressure analysis
        bp = patient_dict.get('BloodPressure', 0)
        if bp > 160:
            advice.append("🔴 **Blood Pressure (>160 mmHg)**: Hypertensive. Requires medical intervention.")
        elif bp > 140:
            advice.append("🟠 **Blood Pressure (140-160 mmHg)**: Stage 2 Hypertension. Consult physician.")
        elif bp > 130:
            advice.append("🟡 **Blood Pressure (130-140 mmHg)**: Stage 1 Hypertension. Lifestyle changes recommended.")
        else:
            advice.append("🟢 **Blood Pressure (<130 mmHg)**: Within normal range.")
        
        # HbA1c analysis
        hba1c = patient_dict.get('HbA1c', 0)
        if hba1c > 8.0:
            advice.append("🔴 **HbA1c (>8%)**: Indicates poor glycemic control. Intensive management needed.")
        elif hba1c > 6.5:
            advice.append("🟠 **HbA1c (6.5-8%)**: Diabetic range. Close medical supervision required.")
        elif hba1c >= 5.7:
            advice.append("🟡 **HbA1c (5.7-6.5%)**: Pre-diabetic range. Early intervention critical.")
        else:
            advice.append("🟢 **HbA1c (<5.7%)**: Normal glycemic control.")
        
        # Age analysis
        age = patient_dict.get('Age', 0)
        if age >= 45:
            advice.append(f"⚠️ **Age ({age} years)**: Increased diabetes risk with age. Regular screening recommended.")
        
        # Physical Activity
        activity = patient_dict.get('PhysicalActivityLevel', '').lower()
        if 'low' in activity:
            advice.append("→ **Physical Activity**: Low. Aim for 150 min/week of moderate exercise to improve insulin sensitivity.")
        elif 'moderate' in activity:
            advice.append("→ **Physical Activity**: Moderate. Maintain current level and gradually increase intensity.")
        elif 'high' in activity:
            advice.append("→ **Physical Activity**: High. Excellent for metabolic health. Continue current exercise routine.")
        
        # Smoking status
        smoking = patient_dict.get('SmokingStatus', '').lower()
        if 'current' in smoking:
            advice.append("🚫 **Smoking Status**: Current. Smoking significantly increases diabetes and cardiovascular complications. Consider cessation programs.")
        elif 'former' in smoking:
            advice.append("✓ **Smoking Status**: Former. Good decision for health. Maintain smoke-free status.")
        
        # Alcohol consumption
        alcohol = patient_dict.get('AlcoholConsumption', '').lower()
        if 'heavy' in alcohol:
            advice.append("⚠️ **Alcohol**: Heavy consumption. Reduce intake to protect pancreatic and liver function.")
        elif 'moderate' in alcohol:
            advice.append("✓ **Alcohol**: Moderate consumption is acceptable. Continue limiting to guidelines.")
        
        # Family history
        family_history = patient_dict.get('FamilyHistory', '').lower()
        if 'yes' in family_history:
            advice.append("👨‍👩‍👧 **Family History**: Positive for diabetes. Genetics play a role—even more reason for prevention.")
        
        # Sleep duration
        sleep = patient_dict.get('SleepDuration', 0)
        if sleep < 6 or sleep > 9:
            advice.append(f"😴 **Sleep Duration ({sleep:.1f} hrs)**: Aim for 7-9 hours per night for optimal metabolic health.")
        else:
            advice.append(f"😴 **Sleep Duration ({sleep:.1f} hrs)**: Within optimal range. Continue maintaining good sleep hygiene.")
        
        advice.append("")
        advice.append("**Next Steps:**")
        advice.append("1. Consult with your physician about comprehensive metabolic testing (fasting glucose, HbA1c, lipid panel)")
        advice.append("2. Consider referral to a registered dietitian for personalized nutrition counseling")
        advice.append("3. Develop a structured exercise program with your healthcare provider")
        advice.append("4. Monitor blood glucose regularly if recommended by your doctor")
        advice.append("5. Follow up with your healthcare team every 6-12 months for risk reassessment")
        
        advice.append("")
        advice.append("**⚕️ DISCLAIMER**: This model provides educational predictions based on clinical data and should NOT be used for medical diagnosis. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for proper evaluation, diagnosis, and personalized medical care. If you are experiencing symptoms of diabetes or other health concerns, seek immediate medical attention.")
        
        return advice
