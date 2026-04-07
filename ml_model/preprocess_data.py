"""
Data Preprocessing Module
Processes the Kaggle mental health dataset and maps it to our questionnaire format
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib


def load_dataset(file_path='Mental Health Dataset.csv'):
    """Load the mental health dataset"""
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    return df


def clean_data(df):
    """Clean and preprocess the dataset"""
    print("\nCleaning data...")
    
    # Create a copy
    df_clean = df.copy()
    
    # Remove duplicates
    initial_len = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    print(f"Removed {initial_len - len(df_clean)} duplicate rows")
    
    # Handle missing values
    print("\nHandling missing values...")
    for col in df_clean.columns:
        if df_clean[col].isnull().sum() > 0:
            print(f"  {col}: {df_clean[col].isnull().sum()} missing values")
            # Fill with mode for categorical
            if df_clean[col].dtype == 'object':
                mode_val = df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown'
                df_clean[col] = df_clean[col].fillna(mode_val)
    
    return df_clean


def map_to_questionnaire_features(df):
    """
    Map Kaggle dataset features to our 15-question questionnaire format
    
    Mapping strategy:
    - Growing_Stress -> anxiety/overwhelm (Q1, Q2)
    - Mood_Swings -> irritability (Q3)
    - Days_Indoors -> sleep issues (Q4, Q5)
    - Coping_Struggles -> physical symptoms (Q6)
    - Work_Interest -> exercise (Q7)
    - Social_Weakness -> social isolation (Q8)
    - Mental_Health_History -> work pressure (Q9)
    - Days_Indoors -> breaks (Q10)
    - Coping_Struggles -> concentration (Q11)
    - treatment -> energy levels (Q12)
    - care_options -> support system (Q13)
    - Changes_Habits -> hobbies (Q14)
    - family_history -> appetite changes (Q15)
    """
    print("\nMapping dataset features to questionnaire format...")
    
    # Initialize feature columns matching our 15 questions
    features = {
        'anxiety_frequency': [],
        'overwhelm_feeling': [],
        'irritability': [],
        'sleep_hours': [],
        'sleep_quality': [],
        'physical_symptoms': [],
        'exercise_frequency': [],
        'social_isolation': [],
        'work_pressure': [],
        'break_frequency': [],
        'concentration_difficulty': [],
        'energy_levels': [],
        'support_system': [],
        'hobby_engagement': [],
        'appetite_changes': []
    }
    
    # Map Growing_Stress to anxiety and overwhelm
    def map_stress(value):
        if pd.isna(value) or value == 'No':
            return 0
        elif value == 'Maybe':
            return 1
        elif value == 'Yes':
            return 2
        else:
            return 1
    
    features['anxiety_frequency'] = df['Growing_Stress'].apply(map_stress).values
    features['overwhelm_feeling'] = df['Growing_Stress'].apply(map_stress).values
    
    # Map Mood_Swings to irritability
    def map_mood_swings(value):
        if pd.isna(value) or value == 'Low':
            return 0
        elif value == 'Medium':
            return 1
        elif value == 'High':
            return 2
        else:
            return 1
    
    features['irritability'] = df['Mood_Swings'].apply(map_mood_swings).values
    
    # Map Days_Indoors to sleep issues
    def map_days_indoors(value):
        if pd.isna(value):
            return 1
        if '1-14' in str(value) or '15-30' in str(value):
            return 1  # Moderate sleep disruption
        elif '31-60' in str(value) or '60+' in str(value):
            return 2  # Severe sleep disruption
        else:
            return 0
    
    features['sleep_hours'] = df['Days_Indoors'].apply(map_days_indoors).values
    features['sleep_quality'] = df['Days_Indoors'].apply(map_days_indoors).values
    
    # Map Coping_Struggles to physical symptoms and concentration
    def map_coping(value):
        if pd.isna(value) or value == 'No':
            return 0
        elif value == 'Yes':
            return 2
        else:
            return 1
    
    features['physical_symptoms'] = df['Coping_Struggles'].apply(map_coping).values
    features['concentration_difficulty'] = df['Coping_Struggles'].apply(map_coping).values
    
    # Map Work_Interest to exercise
    def map_work_interest(value):
        if pd.isna(value) or value == 'Yes':
            return 0  # Has work interest = active
        elif value == 'No':
            return 2  # No work interest = less active
        else:
            return 1
    
    features['exercise_frequency'] = df['Work_Interest'].apply(map_work_interest).values
    
    # Map Social_Weakness to social isolation
    def map_social(value):
        if pd.isna(value) or value == 'No':
            return 0
        elif value == 'Yes':
            return 2
        else:
            return 1
    
    features['social_isolation'] = df['Social_Weakness'].apply(map_social).values
    
    # Map Mental_Health_History to work pressure
    def map_history(value):
        if pd.isna(value) or value == 'No':
            return 0
        elif value == 'Yes':
            return 2
        else:
            return 1
    
    features['work_pressure'] = df['Mental_Health_History'].apply(map_history).values
    
    # Map Days_Indoors to break frequency (inverse relationship)
    def map_breaks(value):
        if pd.isna(value):
            return 1
        if '1-14' in str(value):
            return 1  # Some breaks
        elif '15-30' in str(value):
            return 2  # Few breaks
        elif '31-60' in str(value) or '60+' in str(value):
            return 3  # Very few breaks
        else:
            return 0
    
    features['break_frequency'] = df['Days_Indoors'].apply(map_breaks).values
    
    # Map treatment to energy levels
    def map_treatment(value):
        if pd.isna(value) or value == 'No':
            return 2  # No treatment = lower energy
        elif value == 'Yes':
            return 0  # Getting treatment = better energy
        else:
            return 1
    
    features['energy_levels'] = df['treatment'].apply(map_treatment).values
    
    # Map care_options to support system
    def map_care(value):
        if pd.isna(value) or value == 'No' or value == 'Not sure':
            return 2  # No clear support
        elif value == 'Yes':
            return 0  # Has support
        else:
            return 1
    
    features['support_system'] = df['care_options'].apply(map_care).values
    
    # Map Changes_Habits to hobby engagement
    def map_habits(value):
        if pd.isna(value) or value == 'No':
            return 2  # No habit changes = less engagement
        elif value == 'Yes':
            return 0  # Changing habits = active engagement
        else:
            return 1
    
    features['hobby_engagement'] = df['Changes_Habits'].apply(map_habits).values
    
    # Map family_history to appetite changes
    def map_family(value):
        if pd.isna(value) or value == 'No':
            return 0  # No family history = normal appetite
        elif value == 'Yes':
            return 1  # Family history = potential changes
        else:
            return 0
    
    features['appetite_changes'] = df['family_history'].apply(map_family).values
    
    # Create DataFrame
    features_df = pd.DataFrame(features)
    
    return features_df


def create_target_variable(df, features_df):
    """Create stress level target variable based on features"""
    print("\nCreating target variable (stress level)...")
    
    # Calculate total stress score
    total_score = features_df.sum(axis=1)
    
    # Classify stress levels
    def classify_stress(score):
        if score <= 12:
            return 'Low Stress'
        elif score <= 25:
            return 'Moderate Stress'
        else:
            return 'High Stress'
    
    stress_level = total_score.apply(classify_stress)
    
    # Add to features dataframe
    features_df['total_score'] = total_score
    features_df['stress_level'] = stress_level
    
    print(f"\nStress level distribution:")
    print(stress_level.value_counts())
    print(f"\nScore statistics:")
    print(f"  Mean: {total_score.mean():.2f}")
    print(f"  Min: {total_score.min()}")
    print(f"  Max: {total_score.max()}")
    
    return features_df


def save_processed_data(features_df, output_path='ml_model/processed_data.csv'):
    """Save processed data"""
    import os
    os.makedirs('ml_model', exist_ok=True)
    features_df.to_csv(output_path, index=False)
    print(f"\nProcessed data saved to {output_path}")
    return output_path


def main():
    """Main preprocessing pipeline"""
    print("=" * 60)
    print("Mental Health Dataset Preprocessing")
    print("=" * 60)
    
    # Load dataset
    df = load_dataset('Mental Health Dataset.csv')
    
    # Clean data
    df_clean = clean_data(df)
    
    # Map to questionnaire features
    features_df = map_to_questionnaire_features(df_clean)
    
    # Create target variable
    features_df = create_target_variable(df_clean, features_df)
    
    # Save processed data
    save_processed_data(features_df)
    
    print("\n" + "=" * 60)
    print("Preprocessing completed successfully!")
    print("=" * 60)
    
    return features_df


if __name__ == '__main__':
    main()
