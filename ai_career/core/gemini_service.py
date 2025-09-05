# core/gemini_service.py
import google.generativeai as genai
import json
import logging
from django.conf import settings

logger = logging.getLogger(__name__)

def initialize_gemini():
    """Initialize Gemini API with proper error handling"""
    try:
        api_key = getattr(settings, 'GEMINI_API_KEY', '')
        if not api_key:
            logger.warning("GEMINI_API_KEY not found in settings")
            return None
            
        genai.configure(api_key=api_key)
        return genai.GenerativeModel('gemini-2.0-flash')  # Use gemini-pro instead of gemini-2.0
    except Exception as e:
        logger.error(f"Gemini initialization failed: {e}")
        return None

def get_available_models():
    """Get list of available models (for debugging)"""
    try:
        api_key = getattr(settings, 'GEMINI_API_KEY', '')
        if not api_key:
            return []
        genai.configure(api_key=api_key)
        return [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        return []

def analyze_resume_match(resume_text, job_desc, match_score, common_keywords, missing_skills):
    """Get detailed analysis from Gemini"""
    
    model = initialize_gemini()
    if not model:
        return get_fallback_analysis()
    
    prompt = f"""
    As a career advisor, analyze this job match comprehensively:
    
    Resume (first 1000 chars): {resume_text[:1000]}...
    Job Description (first 1000 chars): {job_desc[:1000]}...
    
    Match Score: {match_score}%
    Common Keywords: {', '.join(common_keywords[:10]) if common_keywords else 'None'}
    Missing Skills: {', '.join(missing_skills[:10]) if missing_skills else 'None'}
    
    Provide a JSON response with exactly this structure:
    {{
        "match_assessment": "Strong Match/Moderate Match/Needs Improvement",
        "detailed_analysis": "2-3 sentences explaining the match quality",
        "strengths": ["Top 2-3 strengths from the resume"],
        "improvement_areas": ["2-3 specific areas for improvement"],
        "recommendations": ["3 actionable recommendations to improve match score"],
        "next_steps": "1-2 sentences on what to do next"
    }}
    
    Keep responses professional and actionable. Use JSON format only.
    """
    
    try:
        # Add safety settings to reduce blocking
        safety_settings = [
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"}
        ]
        
        response = model.generate_content(
            prompt, 
            safety_settings=safety_settings,
            generation_config={"temperature": 0.7, "max_output_tokens": 1000}
        )
        
        # Clean and parse JSON response
        clean_response = response.text.strip()
        if clean_response.startswith('```json'):
            clean_response = clean_response[7:-3]  # Remove ```json and ```
        elif clean_response.startswith('```'):
            clean_response = clean_response[3:-3]  # Remove ```
        
        gemini_analysis = json.loads(clean_response)
        return gemini_analysis
        
    except json.JSONDecodeError as e:
        logger.error(f"Gemini JSON parsing error: {e}")
        logger.error(f"Raw response: {response.text if 'response' in locals() else 'No response'}")
        return get_fallback_analysis()
        
    except Exception as e:
        logger.error(f"Gemini analysis error: {e}")
        return get_fallback_analysis()

def get_fallback_analysis():
    """Fallback analysis when Gemini fails"""
    return {
        "match_assessment": "Analysis Unavailable",
        "detailed_analysis": "Unable to generate detailed analysis at this time.",
        "strengths": ["Resume submitted successfully"],
        "improvement_areas": ["Add more relevant keywords", "Include specific skills"],
        "recommendations": [
            "Review your resume for relevant keywords",
            "Ensure skills match job requirements",
            "Consider tailoring your resume for this role"
        ],
        "next_steps": "Try submitting again or check your Gemini API key."
    }

def generate_interview_questions(job_desc, missing_skills):
    """Generate potential interview questions based on job description and gaps"""
    
    model = initialize_gemini()
    if not model:
        return ["Could you tell me about your experience?"]
    
    prompt = f"""
    Based on this job description and missing skills, generate 5 potential interview questions:
    
    Job Description: {job_desc[:500]}...
    Missing Skills: {', '.join(missing_skills[:5]) if missing_skills else 'None mentioned'}
    
    Provide only a JSON array of questions:
    ["Question 1", "Question 2", "Question 3", "Question 4", "Question 5"]
    """
    
    try:
        safety_settings = [
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
        ]
        
        response = model.generate_content(
            prompt,
            safety_settings=safety_settings,
            generation_config={"temperature": 0.7, "max_output_tokens": 500}
        )
        
        clean_response = response.text.strip()
        if clean_response.startswith('```json'):
            clean_response = clean_response[7:-3]
        elif clean_response.startswith('```'):
            clean_response = clean_response[3:-3]
            
        questions = json.loads(clean_response)
        return questions if isinstance(questions, list) else ["Could you describe your relevant experience?"]
        
    except Exception as e:
        logger.error(f"Interview questions generation error: {e}")
        return ["Could you tell me about your experience?", "Why are you interested in this role?"]