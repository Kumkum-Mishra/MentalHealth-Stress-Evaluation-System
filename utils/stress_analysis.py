"""
Stress Analysis Module
Contains all the logic for analyzing stress levels and generating recommendations
"""


QUESTION_MAX_SCORES = {
    1: 2, 2: 2, 3: 2, 4: 2, 5: 2,
    6: 2, 7: 2, 8: 2, 9: 2, 10: 3,
    11: 2, 12: 2, 13: 2, 14: 2, 15: 1
}


DIMENSION_QUESTION_MAP = {
    'Sleep': [4, 5],
    'Work/Study Pressure': [2, 7, 9, 10, 11, 14],
    'Social Life': [8, 13],
    'Physical Health': [6, 12, 15],
    'Emotional State': [1, 3]
}


QUESTION_LABELS = {
    1: 'Increasing stress feelings',
    2: 'Feeling overwhelmed',
    3: 'Mood instability',
    4: 'Reduced sleep hours',
    5: 'Poor sleep quality',
    6: 'Coping struggles',
    7: 'Low work/activity interest',
    8: 'Social isolation',
    9: 'Mental health history burden',
    10: 'Insufficient breaks',
    11: 'Concentration difficulty',
    12: 'No active treatment support',
    13: 'Limited care access',
    14: 'Limited positive habit change',
    15: 'Family mental health history'
}


def calculate_stress_level(score: int) -> str:
    """Calculate stress level based on total score (max 45 for 15 questions)"""
    if 0 <= score <= 12:
        return 'Low Stress'
    elif 13 <= score <= 25:
        return 'Moderate Stress'
    else:
        return 'High Stress'


def identify_key_factors(responses: list) -> list:
    """Identify key stress factors from responses"""
    factors = []
    
    factor_mapping = {
        1: 'Feeling worried or anxious often',
        2: 'Feeling overwhelmed by tasks',
        3: 'Getting easily frustrated or irritated',
        4: 'Not getting enough sleep',
        5: 'Sleep quality is poor',
        6: 'Headaches or body pain from stress',
        7: 'Not exercising much',
        8: 'Feeling alone or isolated',
        9: 'Hard to handle work or study pressure',
        10: 'Not taking enough breaks',
        11: 'Trouble focusing or making decisions',
        12: 'Low energy and feeling tired',
        13: 'Lack of people to talk to',
        14: 'Not doing things you enjoy',
        15: 'Appetite changes due to stress'
    }
    
    for response in responses:
        if response['score'] >= 2:
            question_num = response['question_number']
            if question_num in factor_mapping:
                factors.append(factor_mapping[question_num])
    
    if not factors:
        factors.append('No major stress issues found - you\'re doing well!')
    
    return factors


def _percentage_to_level(percentage: float) -> str:
    """Convert percentage stress burden to a human-readable level."""
    if percentage < 30:
        return 'Low'
    if percentage < 60:
        return 'Moderate'
    if percentage < 80:
        return 'High'
    return 'Very High'


def compute_stress_dimensions(responses: list) -> dict:
    """Compute a 5-dimension stress vector from questionnaire responses."""
    score_by_question = {
        response['question_number']: response.get('score', 0)
        for response in responses
    }

    dimensions = {}
    for dimension_name, question_numbers in DIMENSION_QUESTION_MAP.items():
        dimension_score = sum(score_by_question.get(q_num, 0) for q_num in question_numbers)
        max_dimension_score = sum(QUESTION_MAX_SCORES.get(q_num, 0) for q_num in question_numbers)
        percentage = round((dimension_score / max_dimension_score) * 100, 1) if max_dimension_score else 0.0
        dimensions[dimension_name] = {
            'score': dimension_score,
            'maxScore': max_dimension_score,
            'percentage': percentage,
            'level': _percentage_to_level(percentage)
        }

    return dimensions


def get_top_contributors(responses: list, limit: int = 3) -> list:
    """Return top contributing stress drivers from answered questions."""
    contributions = []

    for response in responses:
        question_number = response['question_number']
        max_score = QUESTION_MAX_SCORES.get(question_number, 1)
        score = response.get('score', 0)
        if score <= 0:
            continue

        weighted_impact = (score / max_score) * 100 if max_score else 0
        contributions.append({
            'question_number': question_number,
            'label': QUESTION_LABELS.get(question_number, response.get('question_text', 'Unknown factor')),
            'impact': round(weighted_impact, 1),
            'dimension': next(
                (name for name, q_nums in DIMENSION_QUESTION_MAP.items() if question_number in q_nums),
                'General'
            )
        })

    contributions.sort(key=lambda item: item['impact'], reverse=True)
    return contributions[:limit]


def compute_stress_trend(current_score: int, previous_assessment: dict = None) -> dict:
    """Compute stress trend against previous assessment if available."""
    if not previous_assessment:
        return {
            'status': 'No baseline yet',
            'delta': 0,
            'message': 'Take another assessment later to see your trend.'
        }

    previous_score = previous_assessment.get('stress_score', 0)
    delta = current_score - previous_score

    if delta >= 5:
        return {
            'status': 'Increasing',
            'delta': delta,
            'message': 'Your stress appears to be rising compared to your previous check.'
        }
    if delta <= -5:
        return {
            'status': 'Improving',
            'delta': delta,
            'message': 'Your stress appears to be improving compared to your previous check.'
        }

    return {
        'status': 'Stable',
        'delta': delta,
        'message': 'Your stress level is relatively stable compared to your previous check.'
    }


def get_health_impact(stress_level: str, factors: list) -> list:
    """Get health impact based on stress level - simplified language"""
    impacts = []
    
    if stress_level == 'High Stress':
        impacts = [
            'Hard to focus and get things done',
            'Feeling tired all the time',
            'Mood changes frequently',
            'Getting sick more often',
            'Trouble sleeping'
        ]
    elif stress_level == 'Moderate Stress':
        impacts = [
            'Sometimes hard to focus',
            'Feeling tired',
            'Mood changes sometimes'
        ]
    else:
        impacts = [
            'You\'re doing well overall',
            'Keep up the good habits'
        ]
    
    return impacts


def get_risk_status(stress_level: str) -> str:
    """Get risk status based on stress level"""
    status_map = {
        'High Stress': 'Immediate Attention Required',
        'Moderate Stress': 'Needs Attention',
        'Low Stress': 'Healthy Range'
    }
    return status_map.get(stress_level, 'Unknown')


def analyze_stress(responses: list) -> dict:
    """
    Main function to analyze stress from questionnaire responses
    
    Args:
        responses: List of response dictionaries with question_number, score, etc.
    
    Returns:
        Dictionary containing score, level, keyFactors, healthImpact, riskStatus
    """
    total_score = sum(response['score'] for response in responses)
    stress_level = calculate_stress_level(total_score)
    key_factors = identify_key_factors(responses)
    health_impact = get_health_impact(stress_level, key_factors)
    risk_status = get_risk_status(stress_level)
    
    return {
        'score': total_score,
        'level': stress_level,
        'keyFactors': key_factors,
        'healthImpact': health_impact,
        'riskStatus': risk_status
    }


def generate_ai_recommendations(responses: list, analysis: dict) -> list:
    """
    Generate dynamic, personalized recommendations based on all responses and analysis
    
    Args:
        responses: List of response dictionaries
        analysis: Stress analysis dictionary
    
    Returns:
        List of recommendation dictionaries with category, icon, and suggestions
    """
    recommendations = []
    
    # Create a response map for easier access
    response_map = {r['question_number']: r for r in responses}
    
    # Extract key indicators from all 15 questions
    has_anxiety = response_map.get(1, {}).get('score', 0) >= 2
    has_overwhelm = response_map.get(2, {}).get('score', 0) >= 2
    has_irritability = response_map.get(3, {}).get('score', 0) >= 2
    poor_sleep_hours = response_map.get(4, {}).get('score', 0) >= 1
    poor_sleep_quality = response_map.get(5, {}).get('score', 0) >= 1
    physical_symptoms = response_map.get(6, {}).get('score', 0) >= 1
    low_exercise = response_map.get(7, {}).get('score', 0) >= 2
    social_isolation = response_map.get(8, {}).get('score', 0) >= 1
    work_pressure = response_map.get(9, {}).get('score', 0) >= 1
    insufficient_breaks = response_map.get(10, {}).get('score', 0) >= 2
    concentration_issues = response_map.get(11, {}).get('score', 0) >= 2
    low_energy = response_map.get(12, {}).get('score', 0) >= 2
    lack_support = response_map.get(13, {}).get('score', 0) >= 2
    no_hobbies = response_map.get(14, {}).get('score', 0) >= 2
    appetite_changes = response_map.get(15, {}).get('score', 0) >= 1
    
    # Calculate category-specific scores for more personalized recommendations
    mental_score = sum([response_map.get(i, {}).get('score', 0) for i in [1, 2, 3, 11]])
    sleep_score = sum([response_map.get(i, {}).get('score', 0) for i in [4, 5]])
    physical_score = sum([response_map.get(i, {}).get('score', 0) for i in [6, 7, 12, 15]])
    lifestyle_score = sum([response_map.get(i, {}).get('score', 0) for i in [9, 10, 14]])
    social_score = sum([response_map.get(i, {}).get('score', 0) for i in [8, 13]])
    
    # Dynamic Mental Well-being recommendations based on specific issues
    if mental_score > 0:
        mental_suggestions = []
        if has_anxiety:
            mental_suggestions.append('Practice daily mindfulness or meditation for 10-15 minutes to reduce anxiety')
            mental_suggestions.append('Try the 4-7-8 breathing technique: inhale 4s, hold 7s, exhale 8s')
        if has_overwhelm:
            mental_suggestions.append('Break large tasks into smaller, manageable steps')
            mental_suggestions.append('Use a task list and prioritize - focus on one thing at a time')
        if has_irritability:
            mental_suggestions.append('Take short breaks when feeling frustrated - step away for 5 minutes')
            mental_suggestions.append('Practice emotional regulation techniques like counting to 10')
        if concentration_issues:
            mental_suggestions.append('Minimize distractions - use focus techniques like Pomodoro (25 min work, 5 min break)')
            mental_suggestions.append('Practice single-tasking instead of multitasking')
        
        if not mental_suggestions:
            mental_suggestions = [
                'Keep a stress journal to identify triggers and patterns',
                'Practice daily mindfulness for 10-15 minutes',
                'Try deep breathing exercises when feeling stressed'
            ]
        
        recommendations.append({
            'category': 'Mental Well-being',
            'icon': 'brain',
            'suggestions': mental_suggestions[:6]  # Limit to 6 most relevant
        })
    
    # Dynamic Physical Health recommendations
    if physical_score > 0 or sleep_score > 0:
        physical_suggestions = []
        
        if poor_sleep_hours or poor_sleep_quality:
            physical_suggestions.append('Establish a consistent sleep schedule - go to bed and wake up at the same time daily')
            physical_suggestions.append('Create a relaxing bedtime routine (reading, warm bath, no screens 1 hour before bed)')
            physical_suggestions.append('Keep your bedroom cool (65-68°F), dark, and quiet')
            if poor_sleep_quality:
                physical_suggestions.append('Avoid caffeine after 2 PM and limit alcohol before bedtime')
        
        if low_exercise:
            physical_suggestions.append('Start with light exercise: 20-30 minute walks, 3-4 times per week')
            physical_suggestions.append('Try gentle yoga or stretching in the morning to boost energy')
            physical_suggestions.append('Aim for at least 150 minutes of moderate activity per week')
        
        if low_energy:
            physical_suggestions.append('Eat balanced meals with protein, complex carbs, and healthy fats')
            physical_suggestions.append('Stay hydrated - drink 8-10 glasses of water daily')
            physical_suggestions.append('Consider a short 10-15 minute power nap if possible')
        
        if physical_symptoms:
            physical_suggestions.append('Practice progressive muscle relaxation to reduce tension')
            physical_suggestions.append('Apply heat or cold packs to areas of discomfort')
            physical_suggestions.append('Consider gentle massage or stretching exercises')
        
        if appetite_changes:
            physical_suggestions.append('Eat regular, balanced meals even if appetite is low')
            physical_suggestions.append('Keep healthy snacks available for when you do feel hungry')
            physical_suggestions.append('Stay hydrated - sometimes thirst is mistaken for hunger')
        
        if not physical_suggestions:
            physical_suggestions = [
                'Maintain regular exercise routine',
                'Prioritize 7-8 hours of quality sleep',
                'Stay hydrated throughout the day'
            ]
        
        recommendations.append({
            'category': 'Physical Health',
            'icon': 'activity',
            'suggestions': physical_suggestions[:6]
        })
    
    # Dynamic Social & Lifestyle recommendations
    if social_score > 0 or lifestyle_score > 0:
        lifestyle_suggestions = []
        
        if lack_support or social_isolation:
            lifestyle_suggestions.append('Reach out to friends or family members - schedule regular catch-ups')
            lifestyle_suggestions.append('Join a club, group, or community activity that interests you')
            lifestyle_suggestions.append('Consider joining online communities or support groups')
            if lack_support:
                lifestyle_suggestions.append('Consider speaking with a counselor or therapist for professional support')
        
        if work_pressure or insufficient_breaks:
            lifestyle_suggestions.append('Take short breaks every hour during work/study - stand up and stretch')
            lifestyle_suggestions.append('Set clear boundaries between work and personal time')
            lifestyle_suggestions.append('Practice saying "no" to avoid overcommitment')
            if insufficient_breaks:
                lifestyle_suggestions.append('Use the Pomodoro technique: 25 min work, 5 min break')
        
        if no_hobbies:
            lifestyle_suggestions.append('Dedicate time weekly to activities you enjoy - even 30 minutes helps')
            lifestyle_suggestions.append('Try a new hobby or revisit an old one you used to love')
            lifestyle_suggestions.append('Engage in creative activities like drawing, writing, or music')
        
        if not lifestyle_suggestions:
            lifestyle_suggestions = [
                'Schedule regular social interactions',
                'Take breaks during work/study',
                'Set boundaries between work and personal time'
            ]
        
        recommendations.append({
            'category': 'Social & Lifestyle',
            'icon': 'users',
            'suggestions': lifestyle_suggestions[:6]
        })
    
    # Professional Support for High Stress
    if analysis['level'] == 'High Stress':
        recommendations.append({
            'category': 'Professional Support',
            'icon': 'heart',
            'suggestions': [
                'Consider consulting with a mental health professional',
                'Explore therapy options (CBT, mindfulness-based stress reduction)',
                'Talk to your doctor about your stress levels',
                'Look into employee assistance programs if available',
                'Join a support group for stress management'
            ]
        })
    
    # Maintenance Tips for Low Stress
    if analysis['level'] == 'Low Stress':
        recommendations.append({
            'category': 'Maintenance Tips',
            'icon': 'check-circle',
            'suggestions': [
                'Continue your current healthy habits',
                'Stay consistent with sleep and exercise routines',
                'Maintain social connections',
                'Practice preventive stress management techniques',
                'Regular self-assessment to catch early warning signs'
            ]
        })
    
    return recommendations
