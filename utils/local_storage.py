"""
Local Storage Module
Saves assessments to local JSON file when Supabase is not configured
"""

import json
import os
from datetime import datetime
from typing import List, Dict, Optional
import uuid


STORAGE_FILE = 'assessments_data.json'


def ensure_storage_file():
    """Create storage file if it doesn't exist"""
    if not os.path.exists(STORAGE_FILE):
        with open(STORAGE_FILE, 'w') as f:
            json.dump([], f)


def load_assessments() -> List[Dict]:
    """Load all assessments from local storage"""
    ensure_storage_file()
    try:
        with open(STORAGE_FILE, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return []


def save_assessment_local(
    responses: List[Dict],
    analysis: Dict,
    recommendations: List[Dict],
    user_name: str
) -> Optional[str]:
    """
    Save assessment to local JSON file
    
    Returns:
        Assessment ID if successful, None otherwise
    """
    try:
        ensure_storage_file()
        assessments = load_assessments()
        
        # Create assessment record
        assessment_id = str(uuid.uuid4())
        assessment = {
            'id': assessment_id,
            'user_name': user_name,
            'stress_score': analysis['score'],
            'stress_level': analysis['level'],
            'key_factors': analysis['keyFactors'],
            'dimension_scores': analysis.get('dimensions', {}),
            'top_contributors': analysis.get('topContributors', []),
            'recommendations': recommendations,
            'created_at': datetime.now().isoformat(),
            'completed': True,
            'responses': responses  # Store responses directly in assessment
        }
        
        assessments.append(assessment)
        
        # Save to file
        with open(STORAGE_FILE, 'w') as f:
            json.dump(assessments, f, indent=2)
        
        return assessment_id
    except Exception as e:
        print(f'Error saving assessment to local storage: {e}')
        return None


def get_assessments_local(limit: int = 20) -> List[Dict]:
    """Get recent assessments from local storage"""
    try:
        assessments = load_assessments()
        # Sort by created_at descending and limit
        assessments.sort(key=lambda x: x.get('created_at', ''), reverse=True)
        return assessments[:limit]
    except Exception as e:
        print(f'Error loading assessments from local storage: {e}')
        return []


def get_assessment_by_id_local(assessment_id: str) -> Optional[Dict]:
    """Get a specific assessment by ID"""
    try:
        assessments = load_assessments()
        for assessment in assessments:
            if assessment.get('id') == assessment_id:
                return assessment
        return None
    except Exception as e:
        print(f'Error loading assessment from local storage: {e}')
        return None
