# core/views.py (updated)
import os
import logging
from django.shortcuts import render
from django.core.files.storage import default_storage
from .utils import extract_text_from_file, preprocess_text
from .gemini_service import analyze_resume_match, generate_interview_questions
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

logger = logging.getLogger(__name__)

def home(request):
    context = {}
        
    # Debug: Check available models
    if request.method == "GET" and request.GET.get('debug_models'):
        from .gemini_service import get_available_models
        available_models = get_available_models()
        context['debug_models'] = available_models
        return render(request, 'index.html', context)
    
    if request.method == "POST":
        try:
            resume_file = request.FILES.get("resume")
            job_desc = request.POST.get("job_description", "")
            
            resume_text = ""
            
            if resume_file:
                # Save file temporarily
                file_path = default_storage.save("temp/" + resume_file.name, resume_file)
                full_path = os.path.join(default_storage.location, file_path)
                
                # Extract text
                resume_text = extract_text_from_file(full_path)
                
                # Clean up temporary file
                if os.path.exists(full_path):
                    os.remove(full_path)
            
            # Preprocess both texts
            resume_text = preprocess_text(resume_text)
            job_desc = preprocess_text(job_desc)
            
            # Check if we have content to process
            if not resume_text.strip() and not job_desc.strip():
                context['error'] = "Please provide both resume and job description."
                return render(request, 'index.html', context)
            
            # Calculate similarity
            vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
            tfidf_matrix = vectorizer.fit_transform([resume_text, job_desc])
            similarity = cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])[0][0]
            score = round(similarity * 100, 2)
            
            # Get keywords
            all_features = vectorizer.get_feature_names_out()
            resume_tfidf = tfidf_matrix[0].toarray()[0]
            jd_tfidf = tfidf_matrix[1].toarray()[0]
            
            # Get top keywords for each
            resume_keywords_idx = np.argsort(resume_tfidf)[::-1][:15]
            jd_keywords_idx = np.argsort(jd_tfidf)[::-1][:15]
            
            resume_keywords = [all_features[i] for i in resume_keywords_idx if resume_tfidf[i] > 0]
            jd_keywords = [all_features[i] for i in jd_keywords_idx if jd_tfidf[i] > 0]
            
            # Find common and missing keywords
            common_keywords = list(set(resume_keywords) & set(jd_keywords))
            missing_skills = list(set(jd_keywords) - set(resume_keywords))
            
            # Gemini Analysis
            gemini_analysis = analyze_resume_match(
                resume_text, job_desc, score, 
                common_keywords, missing_skills
            )
            
            # Interview Questions
            interview_questions = generate_interview_questions(job_desc, missing_skills)
            
            context.update({
                'match_score': score,
                'common_keywords': common_keywords[:10],
                'missing_skills': missing_skills[:10],
                'resume_text_length': len(resume_text),
                'jd_text_length': len(job_desc),
                'gemini_analysis': gemini_analysis,
                'interview_questions': interview_questions,
                'debug_info': {
                    'resume_extracted': len(resume_text) > 0,
                    'jd_provided': len(job_desc) > 0,
                }
            })
            
        except Exception as e:
            logger.error(f"Error processing request: {e}")
            context['error'] = f"An error occurred: {str(e)}"
    
    return render(request, 'index.html', context)