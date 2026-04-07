# Complete Project Guide - Mental Health Stress Evaluation System

## Project Overview

This is a **Python-based Mental Health Stress Evaluation System** that uses **Machine Learning** to dynamically predict stress levels. The system:

- Uses a **trained ML model(Random Forest)** (97% accuracy) based on real Kaggle mental health data
- Asks 15 questions based on actual dataset features
- Provides dynamic, data-driven predictions (not statistical rules)
- Saves assessment history locally
- Provides personalized recommendations

### Key Features
 **ML-Powered Predictions** - Trained on 290,051 real mental health samples  
 **Dynamic Question Framework** - Questions match dataset features exactly  
 **High Accuracy** - 97.04% model accuracy  
 **Confidence Scores** - Shows prediction confidence  
 **Assessment History** - Saves all assessments locally  
 **Beautiful UI** - Modern, responsive design  

---

## System Architecture

```
User → Flask Web App → ML Model → Prediction → Report
         ↓
    Local Storage (JSON)
```

### Flow Diagram:
1. **User visits** → Welcome page
2. **Starts assessment** → Answers 15 questions
3. **Responses collected** → Mapped to ML model features
4. **ML model predicts** → Stress level with confidence
5. **Report generated** → Shows prediction + recommendations
6. **Data saved** → Stored in `assessments_data.json`

---

## Dataset Information

### Source
- **Dataset**: Kaggle Mental Health Dataset
- **File**: `Mental Health Dataset.csv`
- **Total Rows**: 292,364
- **After Cleaning**: 290,051 samples
- **Features**: 17 original columns

### Original Dataset Features
1. `Timestamp` - When survey was taken
2. `Gender` - Gender of respondent
3. `Country` - Country of respondent
4. `Occupation` - Job type
5. `self_employed` - Self-employment status
6. `family_history` - Family mental health history
7. `treatment` - Currently receiving treatment
8. `Days_Indoors` - Days spent indoors
9. `Growing_Stress` - Is stress growing?
10. `Changes_Habits` - Made habit changes?
11. `Mental_Health_History` - Past mental health issues
12. `Mood_Swings` - Level of mood swings
13. `Coping_Struggles` - Struggling with coping
14. `Work_Interest` - Interest in work
15. `Social_Weakness` - Social isolation
16. `mental_health_interview` - Interview willingness
17. `care_options` - Access to care

### Data Distribution
- **Moderate Stress**: 66.56% (193,049 samples)
- **Low Stress**: 33.08% (95,954 samples)
- **High Stress**: 0.36% (1,048 samples)

---

## Machine Learning Model

### Model Details
- **Algorithm**: Random Forest Classifier
- **Training Samples**: 290,051
- **Test Samples**: 58,011 (20% split)
- **Accuracy**: **97.04%**
- **Classes**: Low Stress, Moderate Stress, High Stress

### Model Performance
```
                 precision    recall  f1-score   support

    High Stress       1.00      1.00      1.00       210
     Low Stress       0.93      0.99      0.96     19191
Moderate Stress       0.99      0.96      0.98     38610

       accuracy                           0.97     58011
```

### Model Files
- `ml_model/stress_classifier.pkl` - Trained model
- `ml_model/feature_names.pkl` - Feature mapping
- `ml_model/processed_data.csv` - Preprocessed dataset

### How Model Makes Predictions
1. User answers 15 questions
2. Responses mapped to 15 model features
3. Model processes features → Predicts stress level
4. Returns: Prediction + Confidence + Probabilities

---

##  Questionnaire Design

### Question Mapping to Dataset

The 15 questions are **directly mapped** to dataset features:

| Q# | Question | Dataset Feature | Model Feature |
|----|----------|----------------|---------------|
| 1 | Is your stress growing? | Growing_Stress | anxiety_frequency |
| 2 | Do you feel overwhelmed? | Growing_Stress | overwhelm_feeling |
| 3 | Mood swings level? | Mood_Swings | irritability |
| 4 | Days spent indoors? | Days_Indoors | sleep_hours |
| 5 | Sleep quality affected? | Days_Indoors | sleep_quality |
| 6 | Coping struggles? | Coping_Struggles | physical_symptoms |
| 7 | Work interest? | Work_Interest | exercise_frequency |
| 8 | Social weakness? | Social_Weakness | social_isolation |
| 9 | Mental health history? | Mental_Health_History | work_pressure |
| 10 | Break frequency? | Days_Indoors | break_frequency |
| 11 | Concentration struggles? | Coping_Struggles | concentration_difficulty |
| 12 | Receiving treatment? | treatment | energy_levels |
| 13 | Care options access? | care_options | support_system |
| 14 | Habit changes? | Changes_Habits | hobby_engagement |
| 15 | Family history? | family_history | appetite_changes |

### Why This Design?
- **Direct mapping** ensures ML model gets exact features it was trained on
- **Dataset-based questions** = Better predictions
- **No statistical rules** - Pure ML predictions

---

## Installation & Setup

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Prepare Dataset
Place `Mental Health Dataset.csv` in project root (already done)

### Step 3: Preprocess Data
```bash
python ml_model/preprocess_data.py
```
This will:
- Load and clean the dataset
- Map features to questionnaire format
- Create target variables
- Save processed data

### Step 4: Train Model
```bash
python train_model.py
```
This will:
- Load processed data
- Train Random Forest model
- Evaluate performance
- Save model files

### Step 5: Run Application
```bash
python app.py
```

### Step 6: Access Application
Open browser: `http://localhost:5000`

---

## How It Works

### 1. User Journey
```
Welcome Page
    ↓
Enter Name (Optional)
    ↓
Answer 15 Questions
    ↓
ML Model Predicts Stress Level
    ↓
View Report with:
  - Predicted Stress Level
  - Confidence Score
  - Key Factors
  - Health Impact
  - Recommendations
    ↓
Assessment Saved to History
```

### 2. Prediction Process

**Step 1: Response Collection**
```python
User answers → Responses stored in session
```

**Step 2: Feature Mapping**
```python
Responses → Mapped to 15 model features
```

**Step 3: ML Prediction**
```python
Features → ML Model → Prediction + Confidence
```

**Step 4: Report Generation**
```python
Prediction → Analysis → Recommendations → Report
```

### 3. Data Flow

```
Questionnaire Responses
    ↓
Feature Extraction (15 features)
    ↓
ML Model (Random Forest)
    ↓
Prediction: Low/Moderate/High Stress
    ↓
Confidence Score + Probabilities
    ↓
Report Generation
    ↓
Local Storage (JSON)
```

---

## File Structure

```
Mental-Health-Stress-Evaluation-System-main/
│
├── app.py                          # Main Flask application
├── train_model.py                  # Quick training script
├── requirements.txt                # Python dependencies
├── Mental Health Dataset.csv       # Original Kaggle dataset
├── assessments_data.json          # Saved assessments (auto-created)
│
├── data/
│   └── questions.py                # 15 questions (dataset-based)
│
├── ml_model/
│   ├── preprocess_data.py         # Data preprocessing pipeline
│   ├── train_model.py             # Model training script
│   ├── predict.py                 # ML prediction module
│   ├── stress_classifier.pkl      # Trained model (97% accuracy)
│   ├── feature_names.pkl          # Feature mapping
│   └── processed_data.csv         # Preprocessed dataset
│
├── templates/
│   ├── base.html                  # Base template
│   ├── welcome.html               # Welcome page (dynamic)
│   ├── questionnaire.html         # Question flow
│   ├── report.html                # Results report
│   └── dashboard.html              # Assessment history
│
├── utils/
│   ├── stress_analysis.py         # Analysis functions
│   ├── local_storage.py           # JSON storage
│   └── supabase_client.py        # Database client (optional)
│
└── supabase/
    └── migrations/                # Database schema (optional)
```

---

## Key Components Explained

### 1. `app.py` - Main Application
**Purpose**: Flask web server and routing

**Key Functions**:
- `welcome()` - Welcome page
- `start()` - Begin assessment
- `questionnaire()` - Show questions
- `answer()` - Process answers
- `report()` - Generate report using ML model
- `dashboard()` - Show history

**ML Integration**:
```python
predictor = get_predictor()  # Load ML model
ml_prediction = predictor.predict(responses)  # Predict
```

### 2. `ml_model/predict.py` - Prediction Module
**Purpose**: Load model and make predictions

**Key Class**: `StressPredictor`
- `load_model()` - Loads trained model
- `map_responses_to_features()` - Maps Q&A to features
- `predict()` - Makes ML prediction

**How it works**:
1. Loads `stress_classifier.pkl`
2. Maps 15 responses → 15 features
3. Model predicts → Returns stress level + confidence

### 3. `ml_model/preprocess_data.py` - Data Preprocessing
**Purpose**: Clean and prepare dataset

**Steps**:
1. Load CSV file
2. Remove duplicates
3. Handle missing values
4. Map dataset features → questionnaire features
5. Create target variable (stress level)
6. Save processed data

### 4. `ml_model/train_model.py` - Model Training
**Purpose**: Train ML model

**Process**:
1. Load processed data
2. Split train/test (80/20)
3. Train Random Forest
4. Evaluate performance
5. Save model

### 5. `data/questions.py` - Questions
**Purpose**: Define 15 questions matching dataset

**Structure**:
- Each question has:
  - `id` - Question number
  - `text` - Question text
  - `dataset_feature` - Original dataset column
  - `model_feature` - ML model feature name
  - `options` - Answer choices with scores

### 6. `utils/stress_analysis.py` - Analysis Functions
**Purpose**: Generate recommendations and analysis

**Functions**:
- `identify_key_factors()` - Find stress factors
- `get_health_impact()` - Health effects
- `get_risk_status()` - Risk level
- `generate_ai_recommendations()` - Personalized tips

### 7. `utils/local_storage.py` - Data Storage
**Purpose**: Save assessments locally

**Functions**:
- `save_assessment_local()` - Save to JSON
- `get_assessments_local()` - Load history
- `get_assessment_by_id_local()` - Get specific assessment

---

## 🏃 Running the Application

### Development Mode
```bash
python app.py
```
- Server runs on `http://localhost:5000`
- Auto-reloads on code changes
- Debug mode enabled

### Production Mode
```bash
# Install gunicorn
pip install gunicorn

# Run with gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Access URLs
- **Local**: `http://localhost:5000`
- **Network**: `http://YOUR_IP:5000`

---

## 🎓 Training the Model

### First Time Setup
```bash
# 1. Preprocess dataset
python ml_model/preprocess_data.py

# 2. Train model
python train_model.py
```

### Retraining
If you want to retrain with new data:
1. Update `Mental Health Dataset.csv`
2. Run preprocessing again
3. Train model again
4. Model files will be updated

### Model Output
After training, you'll see:
- Model accuracy
- Classification report
- Confusion matrix
- Saved model files

---

## How ML Predictions Work

### Example Flow

**User Answers**:
- Q1: "Yes" (Growing_Stress = 2)
- Q2: "Yes" (Growing_Stress = 2)
- Q3: "High" (Mood_Swings = 2)
- ... (all 15 questions)

**Feature Mapping**:
```python
anxiety_frequency = 2
overwhelm_feeling = 2
irritability = 2
sleep_hours = 1
...
```

**ML Model Prediction**:
```python
Input: [2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1]
Output: "High Stress"
Confidence: 0.95 (95%)
```

**Report Shows**:
- Stress Level: **High Stress**
- AI Model Confidence: **95%**
- Key Factors: [list]
- Recommendations: [personalized]

---

## Troubleshooting

### Model Not Loading
**Error**: "Model files not found"

**Solution**:
```bash
# Train the model first
python train_model.py
```

### Dataset Not Found
**Error**: "FileNotFoundError: Mental Health Dataset.csv"

**Solution**:
- Ensure `Mental Health Dataset.csv` is in project root
- Check file name (case-sensitive)

### Port Already in Use
**Error**: "Address already in use"

**Solution**:
```bash
# Change port in app.py
app.run(debug=True, host='0.0.0.0', port=5001)
```

### Predictions Not Working
**Check**:
1. Model files exist in `ml_model/`
2. Feature mapping is correct
3. Responses match question format

---

## Model vs Rule-Based

### Before (Rule-Based)
- Used fixed score thresholds
- No learning from data
- Static predictions

### Now (ML Model)
- **Trained on 290K+ real samples**
- **Learns patterns from data**
- **Dynamic predictions**
- **97% accuracy**
- **Confidence scores**

---

## Key Differences

### Questions
- **Before**: Generic mental health questions
- **Now**: **Directly mapped to dataset features**

### Predictions
- **Before**: Statistical rules (if score > X then Y)
- **Now**: **ML model predictions from trained data**

### Accuracy
- **Before**: Based on assumptions
- **Now**: **97.04% validated accuracy**

---

## Future Improvements

1. **More Data**: Retrain with larger dataset
2. **Better Features**: Add more dataset columns
3. **Model Updates**: Try different algorithms
4. **Real-time Learning**: Update model with new assessments
5. **A/B Testing**: Compare model versions

---

## Summary

This system:
 Uses **real Kaggle mental health dataset**  
 Trains **ML model with 97% accuracy**  
 Asks **15 questions matching dataset features**  
 Makes **dynamic ML predictions** (not rules)  
 Shows **confidence scores**  
 Saves **assessment history**  
 Provides **personalized recommendations**  

**Everything is connected and working together!**

---

## Need Help?

1. Check model files exist: `ml_model/stress_classifier.pkl`
2. Verify dataset is in root: `Mental Health Dataset.csv`
3. Run preprocessing: `python ml_model/preprocess_data.py`
4. Train model: `python train_model.py`
5. Start app: `python app.py`

---

**Project Status**:  Complete and Functional  
**Model Accuracy**: 97.04%  
**Dataset**: 290,051 samples  
**Questions**: 15 (dataset-based)  
**Predictions**: ML-powered (not statistical)
