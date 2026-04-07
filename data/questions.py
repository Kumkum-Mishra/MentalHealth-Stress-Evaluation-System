"""
Questions Data Module
Questions based on actual Kaggle Mental Health Dataset features
Mapped to match the trained ML model features exactly
Simple, straightforward questions with relatable options
"""

QUESTIONS = [
    {
        'id': 1,
        'text': 'Is your stress growing or increasing?',
        'category': 'mental',
        'dataset_feature': 'Growing_Stress',
        'model_feature': 'anxiety_frequency',
        'options': [
            {'text': 'No', 'score': 0},
            {'text': 'Maybe', 'score': 1},
            {'text': 'Yes', 'score': 2}
        ]
    },
    {
        'id': 2,
        'text': 'Do you feel overwhelmed by stress?',
        'category': 'mental',
        'dataset_feature': 'Growing_Stress',
        'model_feature': 'overwhelm_feeling',
        'options': [
            {'text': 'No', 'score': 0},
            {'text': 'Maybe', 'score': 1},
            {'text': 'Yes', 'score': 2}
        ]
    },
    {
        'id': 3,
        'text': 'How would you describe your mood swings?',
        'category': 'mental',
        'dataset_feature': 'Mood_Swings',
        'model_feature': 'irritability',
        'options': [
            {'text': 'Low', 'score': 0},
            {'text': 'Medium', 'score': 1},
            {'text': 'High', 'score': 2}
        ]
    },
    {
        'id': 4,
        'text': 'How many hours of sleep do you get per night?',
        'category': 'sleep',
        'dataset_feature': 'Days_Indoors',
        'model_feature': 'sleep_hours',
        'options': [
            {'text': '7-8 hours (Normal)', 'score': 0},
            {'text': '5-6 hours (Reduced)', 'score': 1},
            {'text': 'Less than 5 hours (Very low)', 'score': 2}
        ]
    },
    {
        'id': 5,
        'text': 'How would you rate your sleep quality?',
        'category': 'sleep',
        'dataset_feature': 'Days_Indoors',
        'model_feature': 'sleep_quality',
        'options': [
            {'text': 'Good (Restful sleep)', 'score': 0},
            {'text': 'Fair (Sometimes restless)', 'score': 1},
            {'text': 'Poor (Frequently disturbed)', 'score': 2}
        ]
    },
    {
        'id': 6,
        'text': 'Are you struggling with coping mechanisms?',
        'category': 'physical',
        'dataset_feature': 'Coping_Struggles',
        'model_feature': 'physical_symptoms',
        'options': [
            {'text': 'No', 'score': 0},
            {'text': 'Yes', 'score': 2}
        ]
    },
    {
        'id': 7,
        'text': 'Do you have interest in work/activities?',
        'category': 'lifestyle',
        'dataset_feature': 'Work_Interest',
        'model_feature': 'exercise_frequency',
        'options': [
            {'text': 'Yes', 'score': 0},
            {'text': 'No', 'score': 2}
        ]
    },
    {
        'id': 8,
        'text': 'Do you experience social weakness or isolation?',
        'category': 'social',
        'dataset_feature': 'Social_Weakness',
        'model_feature': 'social_isolation',
        'options': [
            {'text': 'No', 'score': 0},
            {'text': 'Yes', 'score': 2}
        ]
    },
    {
        'id': 9,
        'text': 'Do you have a history of mental health issues?',
        'category': 'mental',
        'dataset_feature': 'Mental_Health_History',
        'model_feature': 'work_pressure',
        'options': [
            {'text': 'No', 'score': 0},
            {'text': 'Yes', 'score': 2}
        ]
    },
    {
        'id': 10,
        'text': 'How often do you take breaks during work or study?',
        'category': 'lifestyle',
        'dataset_feature': 'Days_Indoors',
        'model_feature': 'break_frequency',
        'options': [
            {'text': 'Regularly every hour', 'score': 0},
            {'text': 'Every 2-3 hours', 'score': 1},
            {'text': 'Rarely (few times a day)', 'score': 2},
            {'text': 'Never or almost never', 'score': 3}
        ]
    },
    {
        'id': 11,
        'text': 'Do you struggle with concentration?',
        'category': 'mental',
        'dataset_feature': 'Coping_Struggles',
        'model_feature': 'concentration_difficulty',
        'options': [
            {'text': 'No', 'score': 0},
            {'text': 'Yes', 'score': 2}
        ]
    },
    {
        'id': 12,
        'text': 'Are you currently receiving treatment?',
        'category': 'physical',
        'dataset_feature': 'treatment',
        'model_feature': 'energy_levels',
        'options': [
            {'text': 'Yes (Getting help)', 'score': 0},
            {'text': 'No (Not getting help)', 'score': 2}
        ]
    },
    {
        'id': 13,
        'text': 'Do you have access to care options?',
        'category': 'social',
        'dataset_feature': 'care_options',
        'model_feature': 'support_system',
        'options': [
            {'text': 'Yes', 'score': 0},
            {'text': 'No', 'score': 2},
            {'text': 'Not sure', 'score': 2}
        ]
    },
    {
        'id': 14,
        'text': 'Have you made changes to your habits?',
        'category': 'lifestyle',
        'dataset_feature': 'Changes_Habits',
        'model_feature': 'hobby_engagement',
        'options': [
            {'text': 'Yes (Active changes)', 'score': 0},
            {'text': 'No (No changes)', 'score': 2}
        ]
    },
    {
        'id': 15,
        'text': 'Do you have a family history of mental health issues?',
        'category': 'physical',
        'dataset_feature': 'family_history',
        'model_feature': 'appetite_changes',
        'options': [
            {'text': 'No', 'score': 0},
            {'text': 'Yes', 'score': 1}
        ]
    }
]
