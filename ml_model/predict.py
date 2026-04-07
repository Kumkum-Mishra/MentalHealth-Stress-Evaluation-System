"""
ML Model Prediction Module
Loads trained model and makes predictions on user responses
"""

import joblib
import numpy as np
import os
from typing import List, Dict


class StressPredictor:
    """Class to handle stress level predictions using trained ML model"""
    
    def __init__(self):
        self.model = None
        self.feature_names = None
        self.load_model()
    
    def load_model(self):
        """Load trained model and feature names"""
        try:
            model_path = os.path.join('ml_model', 'stress_classifier.pkl')
            feature_path = os.path.join('ml_model', 'feature_names.pkl')
            
            if os.path.exists(model_path) and os.path.exists(feature_path):
                self.model = joblib.load(model_path)
                self.feature_names = joblib.load(feature_path)
                print(f"Model loaded successfully. Features: {len(self.feature_names)}")
            else:
                print("Model files not found. Please train the model first.")
                self.model = None
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
    
    def map_responses_to_features(self, responses: List[Dict]) -> np.ndarray:
        """
        Map questionnaire responses to model features
        
        Args:
            responses: List of response dictionaries with question_number, score, category
        
        Returns:
            numpy array of feature values
        """
        # Create a mapping from question number to feature name
        question_to_feature = {
            1: 'anxiety_frequency',
            2: 'overwhelm_feeling',
            3: 'irritability',
            4: 'sleep_hours',
            5: 'sleep_quality',
            6: 'physical_symptoms',
            7: 'exercise_frequency',
            8: 'social_isolation',
            9: 'work_pressure',
            10: 'break_frequency',
            11: 'concentration_difficulty',
            12: 'energy_levels',
            13: 'support_system',
            14: 'hobby_engagement',
            15: 'appetite_changes'
        }
        
        # Initialize feature vector with zeros
        features = {name: 0 for name in self.feature_names}
        
        # Map responses to features
        for response in responses:
            q_num = response['question_number']
            score = response['score']
            
            if q_num in question_to_feature:
                feature_name = question_to_feature[q_num]
                if feature_name in features:
                    # Direct mapping: score from question goes to feature
                    features[feature_name] = score
        
        # Convert to array in the correct order
        feature_array = np.array([features[name] for name in self.feature_names])
        
        return feature_array.reshape(1, -1)
    
    def predict(self, responses: List[Dict]) -> Dict:
        """
        Predict stress level from questionnaire responses
        
        Args:
            responses: List of response dictionaries
        
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            # Fallback to rule-based if model not available
            return self._fallback_prediction(responses)
        
        try:
            # Map responses to features
            features = self.map_responses_to_features(responses)
            
            # Make prediction
            prediction = self.model.predict(features)[0]
            
            # Get prediction probabilities
            probabilities = self.model.predict_proba(features)[0]
            classes = self.model.classes_
            
            # Create probability dictionary
            prob_dict = {class_name: float(prob) for class_name, prob in zip(classes, probabilities)}
            
            return {
                'stress_level': prediction,
                'confidence': float(max(probabilities)),
                'probabilities': prob_dict,
                'method': 'ml_model'
            }
        except Exception as e:
            print(f"Error making prediction: {e}")
            return self._fallback_prediction(responses)
    
    def _fallback_prediction(self, responses: List[Dict]) -> Dict:
        """Fallback prediction if model unavailable - should not happen in production"""
        # Calculate score and classify
        total_score = sum(r['score'] for r in responses)
        if total_score <= 12:
            stress_level = 'Low Stress'
        elif total_score <= 25:
            stress_level = 'Moderate Stress'
        else:
            stress_level = 'High Stress'
        
        return {
            'stress_level': stress_level,
            'confidence': 0.70,  # Lower confidence for fallback
            'probabilities': {
                stress_level: 0.70
            },
            'method': 'fallback'
        }


# Global predictor instance
_predictor = None


def get_predictor() -> StressPredictor:
    """Get or create global predictor instance"""
    global _predictor
    if _predictor is None:
        _predictor = StressPredictor()
    return _predictor
