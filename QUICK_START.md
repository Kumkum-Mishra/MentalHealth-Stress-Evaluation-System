# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the Model (First Time Only)
```bash
# Preprocess dataset
python ml_model/preprocess_data.py

# Train model
python train_model.py
```

### Step 3: Run the Application
```bash
python app.py
```

Then open: **http://localhost:5000**

---

## ✅ What's Working

- ✅ **ML Model**: Trained on 290K+ real samples (97% accuracy)
- ✅ **15 Questions**: Based on actual dataset features
- ✅ **Dynamic Predictions**: ML model (not statistical rules)
- ✅ **Assessment History**: Saved locally
- ✅ **Confidence Scores**: Shows prediction confidence

---

## 📋 Key Files

- `app.py` - Main Flask application
- `ml_model/stress_classifier.pkl` - Trained ML model
- `data/questions.py` - 15 questions (dataset-based)
- `Mental Health Dataset.csv` - Original dataset
- `assessments_data.json` - Saved assessments

---

## 🔍 How It Works

1. User answers 15 questions
2. Responses → Mapped to ML model features
3. ML model predicts → Stress level + confidence
4. Report generated → Shows prediction
5. Assessment saved → Local JSON file

---

## 📖 Full Documentation

See `COMPLETE_PROJECT_GUIDE.md` for detailed explanation of everything!

---

## 🎯 Questions Match Dataset

All 15 questions are directly mapped to Kaggle dataset features:
- Growing_Stress → Q1, Q2
- Mood_Swings → Q3
- Days_Indoors → Q4, Q5, Q10
- Coping_Struggles → Q6, Q11
- Work_Interest → Q7
- Social_Weakness → Q8
- Mental_Health_History → Q9
- treatment → Q12
- care_options → Q13
- Changes_Habits → Q14
- family_history → Q15

---

**Everything is connected and ready to use!** 🎉
