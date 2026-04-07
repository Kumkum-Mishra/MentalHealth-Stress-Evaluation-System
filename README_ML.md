# Machine Learning Model Integration

## Overview
This project now uses a **trained machine learning model** to dynamically predict mental health stress levels based on user questionnaire responses. The model was trained on a real Kaggle mental health dataset with **290,051 samples**.

## Model Performance
- **Accuracy: 97.04%**
- **Training Dataset: 290,051 samples** from Kaggle Mental Health Dataset
- **Algorithm: Random Forest Classifier**
- **Classes: Low Stress, Moderate Stress, High Stress**

## Dataset Information
- **Source**: Kaggle Mental Health Dataset
- **Original Features**: 17 columns including:
  - Growing_Stress
  - Mood_Swings
  - Days_Indoors
  - Coping_Struggles
  - Work_Interest
  - Social_Weakness
  - Mental_Health_History
  - treatment
  - care_options
  - And more...

## Feature Mapping
The Kaggle dataset features are mapped to our 15-question questionnaire:
1. **anxiety_frequency** ← Growing_Stress
2. **overwhelm_feeling** ← Growing_Stress
3. **irritability** ← Mood_Swings
4. **sleep_hours** ← Days_Indoors
5. **sleep_quality** ← Days_Indoors
6. **physical_symptoms** ← Coping_Struggles
7. **exercise_frequency** ← Work_Interest
8. **social_isolation** ← Social_Weakness
9. **work_pressure** ← Mental_Health_History
10. **break_frequency** ← Days_Indoors
11. **concentration_difficulty** ← Coping_Struggles
12. **energy_levels** ← treatment
13. **support_system** ← care_options
14. **hobby_engagement** ← Changes_Habits
15. **appetite_changes** ← family_history

## Files Structure
```
ml_model/
├── preprocess_data.py      # Data preprocessing pipeline
├── train_model.py          # Model training script
├── predict.py              # Prediction module
├── processed_data.csv      # Preprocessed dataset
├── stress_classifier.pkl   # Trained model
└── feature_names.pkl      # Feature names mapping
```

## How It Works

### 1. Preprocessing (`ml_model/preprocess_data.py`)
- Loads the Kaggle mental health dataset
- Cleans data (removes duplicates, handles missing values)
- Maps dataset features to our 15-question format
- Creates target variable (stress level classification)
- Saves processed data

### 2. Training (`ml_model/train_model.py`)
- Loads preprocessed data
- Splits into train/test sets (80/20)
- Trains Random Forest Classifier
- Evaluates model performance
- Saves trained model and feature names

### 3. Prediction (`ml_model/predict.py`)
- Loads trained model on Flask app startup
- Maps user questionnaire responses to model features
- Makes predictions with confidence scores
- Falls back to rule-based if model unavailable

### 4. Integration (`app.py`)
- Uses ML model predictions when available
- Shows model confidence in reports
- Maintains backward compatibility with rule-based system

## Usage

### Training the Model
```bash
# Step 1: Preprocess the dataset
python ml_model/preprocess_data.py

# Step 2: Train the model
python train_model.py
```

### Using in Flask App
The model is automatically loaded when the Flask app starts. No additional configuration needed!

## Model Details

### Classification Report
```
                 precision    recall  f1-score   support

    High Stress       1.00      1.00      1.00       210
     Low Stress       0.93      0.99      0.96     19191
Moderate Stress       0.99      0.96      0.98     38610

       accuracy                           0.97     58011
```

### Class Distribution
- **Moderate Stress**: 66.56% (193,049 samples)
- **Low Stress**: 33.08% (95,954 samples)
- **High Stress**: 0.36% (1,048 samples)

## Benefits of ML Model
1. **Dynamic Predictions**: Based on real-world data patterns
2. **High Accuracy**: 97% accuracy on test set
3. **Confidence Scores**: Provides prediction confidence
4. **Scalable**: Can be retrained with more data
5. **Data-Driven**: Uses actual mental health patterns from 290K+ samples

## Future Improvements
- Retrain with more recent data
- Add more features from the dataset
- Implement ensemble methods
- Add model versioning
- Real-time model updates
