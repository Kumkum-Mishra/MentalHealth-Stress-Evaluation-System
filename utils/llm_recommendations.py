"""
LLM-based Personalized Recommendation Generator
Supports both local LLM (Ollama) and API-based LLMs (OpenAI, etc.)
"""

import os
import json
from typing import List, Dict, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class LLMRecommendationGenerator:
    """Generate personalized recommendations using LLM"""
    
    def __init__(self):
        # Default to local LLM (Ollama) - auto-detect
        self.use_local_llm = os.environ.get('USE_LOCAL_LLM', 'true').lower() == 'true'
        self.local_llm_url = os.environ.get('LOCAL_LLM_URL', 'http://localhost:11434/api/generate')
        self.local_llm_model = os.environ.get('LOCAL_LLM_MODEL', 'phi3')
        self.api_key = os.environ.get('OPENAI_API_KEY', '')
        self.api_url = os.environ.get('LLM_API_URL', 'https://api.openai.com/v1/chat/completions')
        self.model_name = os.environ.get('LLM_MODEL', 'gpt-3.5-turbo')
        self.timeout = int(os.environ.get('LLM_TIMEOUT', '5'))  # Default 5 seconds
        
        # Auto-detect Ollama if enabled
        if self.use_local_llm:
            if self._check_ollama_available():
                print(f"Ollama detected! Using model: {self.local_llm_model} (timeout: {self.timeout}s)")
            else:
                print("Ollama not available, will use fallback recommendations")
                self.use_local_llm = False
    
    def _check_ollama_available(self) -> bool:
        """Check if Ollama is running and accessible"""
        try:
            import requests
            response = requests.get('http://localhost:11434/api/tags', timeout=2)
            return response.status_code == 200
        except:
            return False
    
    def generate_personalized_recommendations(
        self, 
        responses: List[Dict], 
        analysis: Dict,
        user_name: str = "User"
    ) -> List[Dict]:
        """
        Generate personalized recommendations using LLM
        
        Args:
            responses: User's questionnaire responses
            analysis: Stress analysis results
            user_name: User's name
        
        Returns:
            List of personalized recommendation dictionaries
        """
        # Prepare context for LLM
        context = self._prepare_context(responses, analysis, user_name)
        
        # Generate recommendations
        if self.use_local_llm:
            recommendations = self._generate_with_local_llm(context)
        elif self.api_key:
            recommendations = self._generate_with_api(context)
        else:
            # Fallback to rule-based if no LLM available
            recommendations = self._fallback_recommendations(responses, analysis)
        
        return recommendations
    
    def _prepare_context(self, responses: List[Dict], analysis: Dict, user_name: str) -> str:
        """Prepare context string for LLM - optimized for speed"""
        # Extract key information - keep it concise
        stress_level = analysis.get('level', 'Unknown')
        key_factors = analysis.get('keyFactors', [])[:3]  # Only top 3
        score = analysis.get('score', 0)
        
        # Build concise response summary - only high-scoring responses
        high_stress_responses = [r for r in responses if r.get('score', 0) >= 2][:5]
        if not high_stress_responses:
            high_stress_responses = responses[:5]
        
        response_summary = [f"{r['answer_text']}" for r in high_stress_responses]
        
        # Short, optimized prompt for faster generation
        context = f"""Mental health recommendations. User: {user_name}. Stress: {stress_level} ({score}/45). Issues: {', '.join(key_factors)}. Key responses: {', '.join(response_summary[:3])}.

Generate 3-4 categories with 3-4 suggestions each. Use simple language. Return ONLY JSON:
{{
    "recommendations": [
        {{"category": "Mental Well-being", "icon": "brain", "suggestions": ["suggestion 1", "suggestion 2", "suggestion 3"]}},
        {{"category": "Physical Health", "icon": "activity", "suggestions": ["suggestion 1", "suggestion 2", "suggestion 3"]}},
        {{"category": "Social & Lifestyle", "icon": "users", "suggestions": ["suggestion 1", "suggestion 2", "suggestion 3"]}}
    ]
}}"""
        return context
    
    def _generate_with_local_llm(self, context: str) -> List[Dict]:
        """Generate recommendations using local LLM (Ollama)"""
        try:
            import requests
            
            payload = {
                "model": self.local_llm_model,
                "prompt": context,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "num_predict": 300  # Limit response length for faster generation
                }
            }
            
            print(f"Calling local LLM ({self.local_llm_model}) for personalized recommendations...")
            response = requests.post(
                self.local_llm_url,
                json=payload,
                timeout=self.timeout  # Configurable timeout - fallback if too slow
            )
            
            if response.status_code == 200:
                result = response.json()
                text = result.get('response', '')
                print(f"LLM response received ({len(text)} characters)")
                recommendations = self._parse_llm_response(text)
                if recommendations:
                    print(f"Successfully generated {len(recommendations)} personalized recommendation categories")
                return recommendations
            else:
                print(f"Local LLM error: {response.status_code} - {response.text}")
                return []
        except ImportError:
            print("requests library not available for local LLM")
            return []
        except requests.exceptions.Timeout:
            print("LLM request timed out (>15s). Using fallback recommendations for faster response.")
            return []
        except requests.exceptions.ConnectionError:
            print("Cannot connect to Ollama. Make sure it's running: ollama serve")
            return []
        except Exception as e:
            print(f"Error with local LLM: {e}. Using fallback recommendations.")
            return []
    
    def _generate_with_api(self, context: str) -> List[Dict]:
        """Generate recommendations using API (OpenAI, etc.)"""
        try:
            import requests
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": "You are a helpful mental health expert."},
                    {"role": "user", "content": context}
                ],
                "temperature": 0.7,
                "max_tokens": 1000
            }
            
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                text = result['choices'][0]['message']['content']
                return self._parse_llm_response(text)
            else:
                print(f"API error: {response.status_code}")
                return []
        except ImportError:
            print("requests library not available for API")
            return []
        except Exception as e:
            print(f"Error with API: {e}")
            return []
    
    def _parse_llm_response(self, text: str) -> List[Dict]:
        """Parse LLM response and extract recommendations"""
        try:
            # Try to extract JSON from response
            # LLM might wrap JSON in markdown code blocks
            if '```json' in text:
                json_start = text.find('```json') + 7
                json_end = text.find('```', json_start)
                text = text[json_start:json_end].strip()
            elif '```' in text:
                json_start = text.find('```') + 3
                json_end = text.find('```', json_start)
                text = text[json_start:json_end].strip()
            
            # Try to find JSON object
            if '{' in text:
                json_start = text.find('{')
                json_end = text.rfind('}') + 1
                text = text[json_start:json_end]
            
            data = json.loads(text)
            return data.get('recommendations', [])
        except json.JSONDecodeError as e:
            print(f"Failed to parse LLM response as JSON: {e}")
            print(f"Response text: {text[:200]}")
            return []
        except Exception as e:
            print(f"Error parsing LLM response: {e}")
            return []
    
    def _fallback_recommendations(self, responses: List[Dict], analysis: Dict) -> List[Dict]:
        """Fallback to rule-based recommendations if LLM unavailable"""
        from utils.stress_analysis import generate_ai_recommendations
        return generate_ai_recommendations(responses, analysis)


# Global instance
_llm_generator = None


def get_llm_generator() -> LLMRecommendationGenerator:
    """Get or create global LLM generator instance"""
    global _llm_generator
    if _llm_generator is None:
        _llm_generator = LLMRecommendationGenerator()
    return _llm_generator
