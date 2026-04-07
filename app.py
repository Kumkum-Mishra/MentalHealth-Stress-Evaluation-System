from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from datetime import datetime
import os
from dotenv import load_dotenv
from utils.stress_analysis import analyze_stress, generate_ai_recommendations, identify_key_factors, get_health_impact, get_risk_status, compute_stress_dimensions, get_top_contributors, compute_stress_trend
from utils.supabase_client import get_supabase_client, is_supabase_configured
from utils.local_storage import save_assessment_local, get_assessments_local, get_assessment_by_id_local
from utils.llm_recommendations import get_llm_generator
from ml_model.predict import get_predictor
from data.questions import QUESTIONS

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

# Initialize Supabase client (will be None if not configured)
supabase = get_supabase_client()


def get_previous_assessment(user_name):
    """Get most recent previous assessment for a user, if available."""
    if not user_name:
        return None

    if is_supabase_configured() and supabase:
        try:
            result = supabase.table('assessments').select('*').eq('user_name', user_name).eq('completed', True).order('created_at', desc=True).limit(1).execute()
            if result.data:
                return result.data[0]
        except Exception as e:
            print(f'Error loading previous assessment from Supabase: {e}')

    try:
        local_assessments = get_assessments_local(100)
        for assessment in local_assessments:
            if assessment.get('user_name') == user_name and assessment.get('completed'):
                return assessment
    except Exception as e:
        print(f'Error loading previous assessment from local storage: {e}')

    return None


@app.route('/')
def welcome():
    """Welcome page - entry point of the application"""
    return render_template('welcome.html')


@app.route('/start', methods=['POST'])
def start():
    """Start the assessment with user name"""
    name = request.form.get('name', '').strip()
    session['user_name'] = name if name else 'Anonymous'
    session['responses'] = []
    return redirect(url_for('questionnaire', question_num=1))


@app.route('/questionnaire/<int:question_num>')
def questionnaire(question_num):
    """Display questionnaire question"""
    if question_num < 1 or question_num > len(QUESTIONS):
        return redirect(url_for('welcome'))
    
    question = QUESTIONS[question_num - 1]
    progress = (question_num / len(QUESTIONS)) * 100
    user_name = session.get('user_name', 'there')
    
    return render_template(
        'questionnaire.html',
        question=question,
        question_num=question_num,
        total_questions=len(QUESTIONS),
        progress=progress,
        user_name=user_name
    )


@app.route('/answer', methods=['POST'])
def answer():
    """Process answer and move to next question or complete"""
    question_num = int(request.form.get('question_num'))
    selected_option = int(request.form.get('selected_option'))
    
    question = QUESTIONS[question_num - 1]
    selected_option_data = question['options'][selected_option]
    
    # Store response in session
    if 'responses' not in session:
        session['responses'] = []
    
    response = {
        'question_number': question['id'],
        'question_text': question['text'],
        'answer_text': selected_option_data['text'],
        'score': selected_option_data['score'],
        'category': question['category']
    }
    
    session['responses'].append(response)
    session.modified = True
    
    # Move to next question or complete
    if question_num < len(QUESTIONS):
        return redirect(url_for('questionnaire', question_num=question_num + 1))
    else:
        return redirect(url_for('report'))


@app.route('/back', methods=['POST'])
def back():
    """Go back to previous question"""
    question_num = int(request.form.get('question_num'))
    if question_num > 1:
        # Remove last response
        if 'responses' in session and session['responses']:
            session['responses'] = session['responses'][:-1]
            session.modified = True
        return redirect(url_for('questionnaire', question_num=question_num - 1))
    return redirect(url_for('welcome'))


@app.route('/report')
def report():
    """Display assessment report"""
    if 'responses' not in session or not session['responses']:
        return redirect(url_for('welcome'))
    
    responses = session['responses']
    user_name = session.get('user_name', 'Anonymous')
    
    # Get ML model prediction (Trained model with 99% accuracy, class imbalance handled)
    predictor = get_predictor()
    ml_prediction = predictor.predict(responses)
    
    # Verify ML model is being used
    if ml_prediction['method'] != 'ml_model':
        print("WARNING: ML model not available, using fallback")
    
    # Use ML model prediction (primary method - 99% accuracy)
    stress_level = ml_prediction['stress_level']
    total_score = sum(r['score'] for r in responses)
    key_factors = identify_key_factors(responses)
    dimensions = compute_stress_dimensions(responses)
    top_contributors = get_top_contributors(responses)
    previous_assessment = get_previous_assessment(user_name)
    trend = compute_stress_trend(total_score, previous_assessment)
    health_impact = get_health_impact(stress_level, key_factors)
    risk_status = get_risk_status(stress_level)
    
    analysis = {
        'score': total_score,
        'level': stress_level,
        'keyFactors': key_factors,
        'dimensions': dimensions,
        'topContributors': top_contributors,
        'trend': trend,
        'healthImpact': health_impact,
        'riskStatus': risk_status,
        'confidence': ml_prediction['confidence'],
        'method': 'ml_model',
        'probabilities': ml_prediction.get('probabilities', {})
    }
    
    # Generate personalized recommendations using LLM (if available) or fallback to rule-based
    # LLM has 15-second timeout - if it takes longer, automatically use fast rule-based recommendations
    recommendations = None
    use_llm = False
    
    # Check if LLM should be used (disabled by default for faster report response)
    use_llm_enabled = os.environ.get('USE_LLM_RECOMMENDATIONS', 'false').lower() == 'true'
    
    if use_llm_enabled:
        try:
            llm_generator = get_llm_generator()
            if llm_generator.use_local_llm or llm_generator.api_key:
                # Try LLM - it has built-in 15-second timeout
                recommendations = llm_generator.generate_personalized_recommendations(
                    responses, analysis, user_name
                )
                use_llm = bool(recommendations)  # Only mark as used if we got results
        except Exception as e:
            print(f"LLM generation error: {e}. Using fast rule-based recommendations.")
            recommendations = None
    
    # Use fallback if LLM didn't work, returned empty, or is disabled
    if not recommendations:
        recommendations = generate_ai_recommendations(responses, analysis)
    
    # Save to database with local fallback
    save_success = False
    if is_supabase_configured() and supabase:
        save_success = save_assessment(responses, analysis, recommendations, user_name)

    if not save_success:
        save_assessment_local(responses, analysis, recommendations, user_name)
    
    # use_llm is already set above
    
    return render_template(
        'report.html',
        analysis=analysis,
        recommendations=recommendations,
        user_name=user_name,
        date=datetime.now().strftime('%B %d, %Y'),
        use_llm_recommendations=use_llm
    )


@app.route('/dashboard')
def dashboard():
    """Display assessment history dashboard"""
    assessments = []
    
    if is_supabase_configured() and supabase:
        try:
            result = supabase.table('assessments').select('*').eq('completed', True).order('created_at', desc=True).limit(20).execute()
            assessments = result.data if result.data else []
            if not assessments:
                assessments = get_assessments_local(20)
        except Exception as e:
            print(f'Error loading assessments from Supabase: {e}')
            # Fallback to local storage
            assessments = get_assessments_local(20)
    else:
        # Use local storage
        assessments = get_assessments_local(20)
    
    return render_template('dashboard.html', assessments=assessments)


@app.route('/view-report/<assessment_id>')
def view_report(assessment_id):
    """View a specific assessment report"""
    assessment = None
    
    if is_supabase_configured() and supabase:
        try:
            # Get assessment from Supabase
            assessment_result = supabase.table('assessments').select('*').eq('id', assessment_id).single().execute()
            assessment = assessment_result.data
        except Exception as e:
            print(f'Error loading assessment from Supabase: {e}')
            # Fallback to local storage
            assessment = get_assessment_by_id_local(assessment_id)
    else:
        # Use local storage
        assessment = get_assessment_by_id_local(assessment_id)
    
    if not assessment:
        return redirect(url_for('dashboard'))
    
    # Build analysis object with health impact
    from utils.stress_analysis import get_health_impact, get_risk_status
    key_factors = assessment.get('key_factors', [])
    stress_level = assessment['stress_level']
    
    analysis = {
        'score': assessment['stress_score'],
        'level': stress_level,
        'keyFactors': key_factors,
        'dimensions': assessment.get('dimension_scores', {}),
        'topContributors': assessment.get('top_contributors', []),
        'trend': {'status': 'Saved report', 'delta': 0, 'message': 'Trend is shown on the latest completed assessment.'},
        'healthImpact': get_health_impact(stress_level, key_factors),
        'riskStatus': get_risk_status(stress_level)
    }
    
    recommendations = assessment.get('recommendations', [])
    user_name = assessment.get('user_name', 'Anonymous')
    
    # Parse date (handle both ISO format and other formats)
    try:
        if 'T' in assessment['created_at']:
            date = datetime.fromisoformat(assessment['created_at'].replace('Z', '+00:00')).strftime('%B %d, %Y')
        else:
            date = datetime.fromisoformat(assessment['created_at']).strftime('%B %d, %Y')
    except:
        date = datetime.now().strftime('%B %d, %Y')
    
    return render_template(
        'report.html',
        analysis=analysis,
        recommendations=recommendations,
        user_name=user_name,
        date=date
    )


@app.route('/start-new')
def start_new():
    """Reset session and start new assessment"""
    session.clear()
    return redirect(url_for('welcome'))


def save_assessment(responses, analysis, recommendations, user_name):
    """Save assessment to Supabase database"""
    if not supabase:
        return False
    
    try:
        # Insert assessment
        assessment_data = {
            'user_name': user_name,
            'stress_score': analysis['score'],
            'stress_level': analysis['level'],
            'key_factors': analysis['keyFactors'],
            'recommendations': recommendations,
            'completed': True
        }
        
        assessment_result = supabase.table('assessments').insert(assessment_data).execute()
        
        if assessment_result.data:
            assessment_id = assessment_result.data[0]['id']
            
            # Insert responses
            responses_data = [{
                'assessment_id': assessment_id,
                'question_number': r['question_number'],
                'question_text': r['question_text'],
                'answer_text': r['answer_text'],
                'score': r['score'],
                'category': r['category']
            } for r in responses]
            
            supabase.table('assessment_responses').insert(responses_data).execute()
            return True
        return False
    except Exception as e:
        print(f'Error saving assessment: {e}')
        return False


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
