"""
Machine Learning Model Training Script
Trains a model on mental health dataset to predict stress levels
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


def load_processed_dataset():
    """Load preprocessed dataset"""
    try:
        df = pd.read_csv('ml_model/processed_data.csv')
        print(f"Loaded processed dataset: {df.shape}")
        return df
    except FileNotFoundError:
        print("Processed dataset not found. Running preprocessing...")
        from ml_model.preprocess_data import main as preprocess_main
        df = preprocess_main()
        return df


def create_synthetic_dataset(n_samples=1000):
    """
    Create a synthetic mental health dataset for training
    In production, replace this with actual dataset from Kaggle/GitHub
    """
    np.random.seed(42)
    
    # Generate synthetic data based on realistic patterns
    data = {
        # Mental health indicators (0-3 scale)
        'anxiety_frequency': np.random.randint(0, 4, n_samples),
        'overwhelm_feeling': np.random.randint(0, 4, n_samples),
        'irritability': np.random.randint(0, 4, n_samples),
        'concentration_difficulty': np.random.randint(0, 4, n_samples),
        
        # Sleep indicators
        'sleep_hours': np.random.choice([0, 1, 2], n_samples, p=[0.4, 0.4, 0.2]),
        'sleep_quality': np.random.choice([0, 1, 2], n_samples, p=[0.5, 0.3, 0.2]),
        
        # Physical health
        'physical_symptoms': np.random.choice([0, 1, 2], n_samples, p=[0.5, 0.3, 0.2]),
        'exercise_frequency': np.random.randint(0, 4, n_samples),
        'energy_levels': np.random.randint(0, 4, n_samples),
        'appetite_changes': np.random.choice([0, 1, 2, 3], n_samples, p=[0.4, 0.3, 0.2, 0.1]),
        
        # Lifestyle
        'work_pressure': np.random.choice([0, 1, 2], n_samples, p=[0.4, 0.4, 0.2]),
        'break_frequency': np.random.randint(0, 4, n_samples),
        'hobby_engagement': np.random.randint(0, 4, n_samples),
        
        # Social
        'social_isolation': np.random.choice([0, 1, 2], n_samples, p=[0.5, 0.3, 0.2]),
        'support_system': np.random.choice([0, 1, 2, 3], n_samples, p=[0.3, 0.3, 0.2, 0.2]),
    }
    
    df = pd.DataFrame(data)
    
    # Calculate total stress score
    df['total_score'] = df.sum(axis=1)
    
    # Classify stress levels based on score
    def classify_stress(score):
        if score <= 12:
            return 'Low Stress'
        elif score <= 25:
            return 'Moderate Stress'
        else:
            return 'High Stress'
    
    df['stress_level'] = df['total_score'].apply(classify_stress)
    
    return df


def prepare_features(df):
    """Prepare features for training"""
    # Select feature columns (exclude target and total_score)
    feature_cols = [col for col in df.columns if col not in ['stress_level', 'total_score']]
    X = df[feature_cols].values
    y = df['stress_level'].values
    
    return X, y, feature_cols


def handle_class_imbalance(X_train, y_train, method='smote'):
    """
    Handle class imbalance using various techniques
    
    Methods:
    - 'smote': Synthetic Minority Oversampling
    - 'adasyn': Adaptive Synthetic Sampling
    - 'smoteenn': SMOTE + Edited Nearest Neighbours
    - 'undersample': Random Undersampling
    - 'none': No balancing (use class_weight instead)
    """
    print(f"\nHandling class imbalance using: {method.upper()}")
    
    # Check class distribution before
    unique, counts = np.unique(y_train, return_counts=True)
    print("Before balancing:")
    for u, c in zip(unique, counts):
        print(f"  {u}: {c} ({c/len(y_train)*100:.2f}%)")
    
    if method == 'smote':
        try:
            smote = SMOTE(random_state=42, k_neighbors=3)
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        except Exception as e:
            print(f"SMOTE failed (likely too few samples): {e}")
            print("Falling back to ADASYN...")
            adasyn = ADASYN(random_state=42, n_neighbors=2)
            X_resampled, y_resampled = adasyn.fit_resample(X_train, y_train)
    elif method == 'adasyn':
        adasyn = ADASYN(random_state=42, n_neighbors=2)
        X_resampled, y_resampled = adasyn.fit_resample(X_train, y_train)
    elif method == 'smoteenn':
        smoteenn = SMOTEENN(random_state=42)
        X_resampled, y_resampled = smoteenn.fit_resample(X_train, y_train)
    elif method == 'undersample':
        # Undersample majority classes to match minority
        rus = RandomUnderSampler(random_state=42)
        X_resampled, y_resampled = rus.fit_resample(X_train, y_train)
    else:
        # No resampling
        X_resampled, y_resampled = X_train, y_train
    
    # Check class distribution after
    unique, counts = np.unique(y_resampled, return_counts=True)
    print("\nAfter balancing:")
    for u, c in zip(unique, counts):
        print(f"  {u}: {c} ({c/len(y_resampled)*100:.2f}%)")
    
    return X_resampled, y_resampled


def train_model(X, y, use_balancing=True, balancing_method='smote'):
    """Train Random Forest model with proper class imbalance handling"""
    # Split data with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Handle class imbalance
    if use_balancing:
        X_train_balanced, y_train_balanced = handle_class_imbalance(
            X_train, y_train, method=balancing_method
        )
    else:
        X_train_balanced, y_train_balanced = X_train, y_train
    
    # Train model with balanced class weights
    print("\nTraining Random Forest model with balanced class weights...")
    model = RandomForestClassifier(
        n_estimators=200,  # Increased for better performance
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced',  # Additional balancing
        n_jobs=-1  # Use all CPU cores
    )
    
    model.fit(X_train_balanced, y_train_balanced)
    
    # Evaluate with multiple metrics
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Per-class metrics
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    precision_macro = precision_score(y_test, y_pred, average='macro')
    recall_macro = recall_score(y_test, y_pred, average='macro')
    
    print(f"\n{'='*60}")
    print("MODEL EVALUATION METRICS")
    print(f"{'='*60}")
    print(f"Overall Accuracy: {accuracy:.2%}")
    print(f"Macro F1-Score: {f1_macro:.2%} (Better for imbalanced data)")
    print(f"Weighted F1-Score: {f1_weighted:.2%}")
    print(f"Macro Precision: {precision_macro:.2%}")
    print(f"Macro Recall: {recall_macro:.2%}")
    
    print(f"\n{'='*60}")
    print("PER-CLASS PERFORMANCE (Most Important for Imbalanced Data)")
    print(f"{'='*60}")
    print(classification_report(y_test, y_pred, target_names=['High Stress', 'Low Stress', 'Moderate Stress']))
    
    print(f"\n{'='*60}")
    print("CONFUSION MATRIX")
    print(f"{'='*60}")
    cm = confusion_matrix(y_test, y_pred)
    print("Rows = Actual, Columns = Predicted")
    print(f"\n{'':15} {'High':>10} {'Low':>10} {'Moderate':>10}")
    classes = ['High Stress', 'Low Stress', 'Moderate Stress']
    for i, class_name in enumerate(classes):
        print(f"{class_name:15} {cm[i][0]:>10} {cm[i][1]:>10} {cm[i][2]:>10}")
    
    # Calculate per-class accuracy
    print(f"\n{'='*60}")
    print("PER-CLASS ACCURACY")
    print(f"{'='*60}")
    for i, class_name in enumerate(classes):
        class_mask = y_test == class_name
        if class_mask.sum() > 0:
            class_acc = (y_pred[class_mask] == y_test[class_mask]).mean()
            print(f"{class_name:15}: {class_acc:.2%} ({class_mask.sum()} samples)")
    
    return model, X_train, X_test, y_train, y_test


def save_model(model, feature_cols):
    """Save trained model and feature names"""
    os.makedirs('ml_model', exist_ok=True)
    
    # Save model
    model_path = 'ml_model/stress_classifier.pkl'
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")
    
    # Save feature names
    feature_path = 'ml_model/feature_names.pkl'
    joblib.dump(feature_cols, feature_path)
    print(f"Feature names saved to {feature_path}")
    
    return model_path, feature_path


def main():
    """Main training pipeline"""
    print("=" * 60)
    print("Mental Health Stress Level Classifier Training")
    print("Using Real Kaggle Mental Health Dataset")
    print("=" * 60)
    
    # Load processed dataset
    df = load_processed_dataset()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nStress level distribution:")
    print(df['stress_level'].value_counts())
    print(f"\nPercentage distribution:")
    print(df['stress_level'].value_counts(normalize=True) * 100)
    
    # Prepare features
    X, y, feature_cols = prepare_features(df)
    print(f"\nFeatures: {len(feature_cols)}")
    print(f"Feature names: {feature_cols}")
    
    # Train model with class imbalance handling
    print(f"\n{'='*60}")
    print("CLASS IMBALANCE ANALYSIS")
    print(f"{'='*60}")
    print("The dataset has severe class imbalance:")
    print("  - High Stress: Only 0.36% of data")
    print("  - This makes accuracy misleading!")
    print("\nUsing SMOTE (Synthetic Minority Oversampling) to balance classes...")
    
    model, X_train, X_test, y_train, y_test = train_model(
        X, y, 
        use_balancing=True, 
        balancing_method='smote'  # Options: 'smote', 'adasyn', 'smoteenn', 'undersample'
    )
    
    # Save model
    model_path, feature_path = save_model(model, feature_cols)
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    print(f"\nModel saved to: {model_path}")
    print(f"Feature names saved to: {feature_path}")
    print(f"\nThe model is now ready to use in your Flask app!")


if __name__ == '__main__':
    main()
