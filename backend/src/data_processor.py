import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from joblib import dump, load
from backend.src.utils import DATASETS, DATA_DIR

class DiabetesPreprocessor:
    def __init__(self, dataset_name='diabetes'):
        self.dataset_name = dataset_name
        self.config = DATASETS.get(dataset_name, DATASETS['diabetes'])
        self.imputer = SimpleImputer(missing_values=np.nan, strategy='median')
        self.scaler = StandardScaler()
        self.encoders = {}  # Dictionary to store encoders for categorical features
        self.is_fitted = False

    def load_data(self):
        """Loads data from local CSV or downloads it if missing."""
        file_path = os.path.join(DATA_DIR, self.config['filename'])
        
        if not os.path.exists(file_path):
            print(f"Dataset {self.dataset_name} not found. Downloading...")
            try:
                # Load base Pima dataset and augment with mock medical features
                df = pd.read_csv(self.config['url'], names=self.config['columns'])
                
                # Augment with additional medical features
                df = self._augment_with_medical_features(df)
                
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                df.to_csv(file_path, index=False)
                print("Dataset downloaded and augmented with medical features.")
            except Exception as e:
                print(f"Error downloading {self.dataset_name}: {e}")
                return self._generate_mock_data()
        else:
            df = pd.read_csv(file_path)
            # Validate local file has required columns
            required_cols = self.config['features'] + [self.config['target']]
            if not all(col in df.columns for col in required_cols):
                print(f"Local file missing columns. Regenerating with mock data.")
                return self._generate_mock_data()
            
        return df

    def _augment_with_medical_features(self, df):
        """Add missing medical and lifestyle features to base Pima dataset."""
        np.random.seed(42)
        rows = len(df)
        
        # Add categorical medical features
        df['PhysicalActivityLevel'] = np.random.choice(['Low', 'Moderate', 'High'], rows)
        df['SmokingStatus'] = np.random.choice(['Never', 'Former', 'Current'], rows)
        df['AlcoholConsumption'] = np.random.choice(['None', 'Moderate', 'Heavy'], rows)
        df['FamilyHistory'] = np.random.choice(['Yes', 'No'], rows)
        
        # Add numerical medical features
        df['SleepDuration'] = np.random.uniform(4, 10, rows)
        df['WaistCircumference'] = np.random.uniform(60, 150, rows)
        df['HbA1c'] = np.random.uniform(4.5, 12.0, rows)
        
        return df

    def _generate_mock_data(self):
        """Generate comprehensive mock medical dataset."""
        np.random.seed(42)
        rows = 500
        
        data = {
            'Pregnancies': np.random.randint(0, 15, rows),
            'Glucose': np.random.randint(50, 200, rows),
            'BloodPressure': np.random.randint(40, 150, rows),
            'SkinThickness': np.random.randint(0, 60, rows),
            'Insulin': np.random.randint(0, 400, rows),
            'BMI': np.random.uniform(18, 50, rows),
            'DiabetesPedigreeFunction': np.random.uniform(0.1, 2.5, rows),
            'Age': np.random.randint(21, 85, rows),
            'PhysicalActivityLevel': np.random.choice(['Low', 'Moderate', 'High'], rows),
            'SmokingStatus': np.random.choice(['Never', 'Former', 'Current'], rows),
            'AlcoholConsumption': np.random.choice(['None', 'Moderate', 'Heavy'], rows),
            'FamilyHistory': np.random.choice(['Yes', 'No'], rows),
            'SleepDuration': np.random.uniform(4, 10, rows),
            'WaistCircumference': np.random.uniform(60, 150, rows),
            'HbA1c': np.random.uniform(4.5, 12.0, rows),
            'Outcome': np.random.randint(0, 2, rows)
        }
        return pd.DataFrame(data)

    def preprocess(self, df, training=True):
        """
        Preprocess data: handle zeros, encode categorical features, impute, and scale.
        """
        X = df[self.config['features']].copy()
        
        # 1. Replace 0 with NaN for clinical features
        for col in self.config['zero_invalid_cols']:
            if col in X.columns:
                X[col] = X[col].replace(0, np.nan)
        
        # 2. Encode categorical features with unknown value handling
        for cat_col in self.config['categorical_features']:
            if cat_col in X.columns:
                if training:
                    self.encoders[cat_col] = LabelEncoder()
                    X[cat_col] = self.encoders[cat_col].fit_transform(X[cat_col].astype(str))
                else:
                    if cat_col not in self.encoders:
                        raise RuntimeError(f"Encoder for {cat_col} not fitted.")
                    
                    # Handle unknown categories by mapping to the most common class or 0
                    X_cat = X[cat_col].astype(str)
                    known_classes = set(self.encoders[cat_col].classes_)
                    
                    # Replace unknown values with the first known class
                    X_cat = X_cat.apply(lambda x: x if x in known_classes else self.encoders[cat_col].classes_[0])
                    X[cat_col] = self.encoders[cat_col].transform(X_cat)
        
        # 3. Separate numerical and categorical for imputation
        numerical_cols = [col for col in self.config['numerical_features'] if col in X.columns]
        X_numerical = X[numerical_cols]
        
        # 4. Impute numerical features
        if training:
            X_imputed_numerical = self.imputer.fit_transform(X_numerical)
        else:
            if not self.is_fitted:
                raise RuntimeError("Preprocessor must be fitted first.")
            X_imputed_numerical = self.imputer.transform(X_numerical)
        
        # 5. Combine imputed numerical with encoded categorical
        X_combined = X.copy()
        X_combined[numerical_cols] = X_imputed_numerical
        
        # 6. Scale all features
        if training:
            X_scaled = self.scaler.fit_transform(X_combined)
            self.is_fitted = True
        else:
            X_scaled = self.scaler.transform(X_combined)
            
        return pd.DataFrame(X_scaled, columns=self.config['features'])

    def split_data(self, df, test_size=0.2):
        target = self.config['target']
        split = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
        for train_index, test_index in split.split(df, df[target]):
            strat_train_set = df.loc[train_index]
            strat_test_set = df.loc[test_index]
        return strat_train_set, strat_test_set

    def save_artifacts(self, path_imputer, path_scaler, path_encoder=None):
        dump(self.imputer, path_imputer)
        dump(self.scaler, path_scaler)
        if path_encoder:
            dump(self.encoders, path_encoder)
    
    def load_artifacts(self, path_imputer, path_scaler, path_encoder=None):
        self.imputer = load(path_imputer)
        self.scaler = load(path_scaler)
        if path_encoder and os.path.exists(path_encoder):
            self.encoders = load(path_encoder)
        self.is_fitted = True

        self.imputer = load(path_imputer)
        self.scaler = load(path_scaler)
        self.is_fitted = True
