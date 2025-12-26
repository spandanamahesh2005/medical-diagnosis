import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, 
    confusion_matrix, classification_report, roc_curve
)
from joblib import dump
import os
import json

from backend.src.data_processor import DiabetesPreprocessor
from backend.src.utils import DATASETS, MODEL_DIR, DATA_DIR, BASE_DIR

def plot_decision_boundary(X, y, model, filename, title, feature_names=None):
    """
    Plots decision boundary for 2D data.
    X: 2D feature array (already scaled)
    y: Target labels
    model: Trained 2D KNN model
    """
    # Create color maps
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA'])  # Red/Green background
    cmap_bold = ListedColormap(['#FF0000', '#00AA00'])   # Red/Green points

    X_mat = X.values if hasattr(X, "values") else X
    
    # Meshgrid with reasonable bounds
    x_min, x_max = X_mat[:, 0].min() - 0.5, X_mat[:, 0].max() + 0.5
    y_min, y_max = X_mat[:, 1].min() - 0.5, X_mat[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                         np.arange(y_min, y_max, 0.05))
    
    # Predict on mesh
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(mesh_points)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.6)
    
    # Scatter plot of actual points
    y_vals = y.values if hasattr(y, 'values') else y
    plt.scatter(X_mat[:, 0], X_mat[:, 1], c=y_vals, cmap=cmap_bold, 
               edgecolor='k', s=30, alpha=0.8)
    
    plt.title(title, fontsize=14, fontweight='bold')
    if feature_names:
        plt.xlabel(feature_names[0], fontsize=12)
        plt.ylabel(feature_names[1], fontsize=12)
    else:
        plt.xlabel('Component 1', fontsize=12)
        plt.ylabel('Component 2', fontsize=12)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def train_pipeline():
    print("Starting Diabetes Risk Prediction Model Training Pipeline...")
    print("=" * 60)
    
    metrics_data = {}

    for name, config in DATASETS.items():
        print(f"\n{'='*60}")
        print(f"Processing Dataset: {name.upper()}")
        print(f"{'='*60}")
        
        path_model = os.path.join(MODEL_DIR, config['model_file'])
        path_scaler = os.path.join(MODEL_DIR, config['scaler_file'])
        path_imputer = os.path.join(MODEL_DIR, config['imputer_file'])
        path_encoder = os.path.join(MODEL_DIR, config['encoder_file'])
        path_train_data = os.path.join(MODEL_DIR, config['train_data_file'])
        
        preprocessor = DiabetesPreprocessor(dataset_name=name)
        df = preprocessor.load_data()
        
        print(f"Dataset shape: {df.shape}")
        print(f"Features: {config['features']}")
        
        # Split data
        train_df, test_df = preprocessor.split_data(df)
        target_col = config['target']
        y_train = train_df[target_col]
        y_test = test_df[target_col]
        
        print(f"Train set: {train_df.shape}, Test set: {test_df.shape}")
        
        # --- 1. Main Model Training (All Features) ---
        print("\nTraining KNN on all features...")
        X_train_processed = preprocessor.preprocess(train_df, training=True)
        X_test_processed = preprocessor.preprocess(test_df, training=False)
        
        knn = KNeighborsClassifier()
        param_grid = {'n_neighbors': np.arange(1, 22, 2)}
        grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='accuracy')
        grid_search.fit(X_train_processed, y_train)
        
        best_model = grid_search.best_estimator_
        
        # Compute metrics
        y_pred = best_model.predict(X_test_processed)
        y_prob = best_model.predict_proba(X_test_processed)[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "best_k": int(grid_search.best_params_['n_neighbors'])
        }
        metrics_data[name] = metrics
        
        print(f"\n{'Models Metrics':^40}")
        print(f"Best k: {metrics['best_k']}")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1']:.4f}")
        print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
        
        # Save model artifacts
        os.makedirs(MODEL_DIR, exist_ok=True)
        dump(best_model, path_model)
        preprocessor.save_artifacts(path_imputer, path_scaler, path_encoder)
        X_train_processed['Outcome'] = y_train.reset_index(drop=True)
        dump(X_train_processed, path_train_data)
        
        print("\nArtifacts saved successfully.")
        
        # --- 2. Visualization using PCA(2) ---
        print("\nGenerating 2D decision boundary visualization using PCA(2)...")
        
        # Remove Outcome column if present before PCA
        X_train_pca_input = X_train_processed.drop(columns=['Outcome'], errors='ignore')
        X_test_pca_input = X_test_processed.drop(columns=['Outcome'], errors='ignore')
        
        pca = PCA(n_components=2, random_state=42)
        X_train_2d = pca.fit_transform(X_train_pca_input)
        X_test_2d = pca.transform(X_test_pca_input)
        
        print(f"PCA Explained Variance: {pca.explained_variance_ratio_}")
        
        # Train 2D KNN model
        knn_2d = KNeighborsClassifier(n_neighbors=metrics['best_k'])
        knn_2d.fit(X_train_2d, y_train)
        
        # Create 2D DataFrames for plotting
        X_train_2d_df = pd.DataFrame(X_train_2d, columns=['PC1', 'PC2'])
        X_test_2d_df = pd.DataFrame(X_test_2d, columns=['PC1', 'PC2'])
        
        # Plot Training Set
        plot_decision_boundary(
            X_train_2d_df, y_train, knn_2d, 
            os.path.join(BASE_DIR, 'diabetes_decision_train.png'),
            f'Diabetes Prediction - Training Set (PCA Components)',
            feature_names=['First Principal Component', 'Second Principal Component']
        )
        
        # Plot Test Set
        plot_decision_boundary(
            X_test_2d_df, y_test, knn_2d, 
            os.path.join(BASE_DIR, 'diabetes_decision_test.png'),
            f'Diabetes Prediction - Test Set (PCA Components)',
            feature_names=['First Principal Component', 'Second Principal Component']
        )
        
        print("Decision boundary plots saved.")
        
        # --- 3. Confusion Matrix ---
        print("\nGenerating confusion matrix...")
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=['Non-Diabetic', 'Diabetic'],
                   yticklabels=['Non-Diabetic', 'Diabetic'])
        plt.title(f'Confusion Matrix - Diabetes Prediction', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(BASE_DIR, 'diabetes_confusion_matrix.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        print("Confusion matrix saved.")
        
        # --- 4. Classification Report ---
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['Non-Diabetic', 'Diabetic']))

    # Save Metrics JSON
    with open(os.path.join(BASE_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics_data, f, indent=4)
    
    print(f"\n{'='*60}")
    print("Training Pipeline Complete - All artifacts saved.")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    train_pipeline()
