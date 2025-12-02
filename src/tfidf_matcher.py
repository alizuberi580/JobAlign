"""
TF-IDF Matching Module for Resume Screener Application

This module implements TF-IDF vectorization to compare job descriptions with resumes
and calculate relevance scores.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class TFIDFMatcher:
    """Class to handle TF-IDF matching between job descriptions and resumes"""
    
    def __init__(self):
        """Initialize the TF-IDF matcher"""
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),  # Use both unigrams and bigrams
            max_features=10000
        )
        self.job_desc_vector = None
        self.resume_vectors = None
        self.resume_texts = None
    
    def fit_job_description(self, job_description_text):
        """
        Process the job description and create its TF-IDF vector
        
        Args:
            job_description_text (str): Text content of the job description
            
        Returns:
            self: The fitted matcher object
        """
        if not job_description_text:
            raise ValueError("Job description text cannot be empty")
        
        # Fit the vectorizer on the job description
        self.vectorizer.fit([job_description_text])
        
        # Transform the job description to get its vector
        self.job_desc_vector = self.vectorizer.transform([job_description_text])
        
        return self
    
    def transform_resumes(self, resume_texts):
        """
        Transform resume texts to TF-IDF vectors
        
        Args:
            resume_texts (list): List of resume text contents
            
        Returns:
            self: The transformer object with resume vectors
        """
        if not resume_texts:
            raise ValueError("Resume texts list cannot be empty")
        
        # Store the resume texts
        self.resume_texts = resume_texts
        
        # Transform the resumes to get their vectors
        self.resume_vectors = self.vectorizer.transform(resume_texts)
        
        return self
    
    def get_similarity_scores(self):
        """
        Calculate similarity scores between job description and resumes
        
        Returns:
            list: List of similarity scores for each resume
        """
        if self.job_desc_vector is None:
            raise ValueError("Job description not fitted. Call fit_job_description first.")
        
        if self.resume_vectors is None:
            raise ValueError("Resumes not transformed. Call transform_resumes first.")
        
        # Calculate cosine similarity between job description and each resume
        similarity_scores = cosine_similarity(self.job_desc_vector, self.resume_vectors)
        
        # Convert to a list and flatten the array
        return similarity_scores[0].tolist()
    
    def get_top_terms(self, text, n=10):
        """
        Get the top N terms with highest TF-IDF scores from a text
        
        Args:
            text (str): Text to analyze
            n (int): Number of top terms to return
            
        Returns:
            list: List of top N terms with highest TF-IDF scores
        """
        if not text:
            return []
        
        # Transform the text to get its vector
        text_vector = self.vectorizer.transform([text])
        
        # Get feature names (terms)
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Get the TF-IDF scores for each term in the text
        tfidf_scores = text_vector.toarray()[0]
        
        # Create a list of (term, score) tuples
        term_scores = [(feature_names[i], tfidf_scores[i]) for i in range(len(feature_names)) if tfidf_scores[i] > 0]
        
        # Sort by score in descending order and take top N
        top_terms = sorted(term_scores, key=lambda x: x[1], reverse=True)[:n]
        
        return top_terms
    
    def get_matching_skills(self, job_skills, resume_skills):
        """
        Find matching skills between job description and resume
        
        Args:
            job_skills (list): List of skills extracted from job description
            resume_skills (list): List of skills extracted from resume
            
        Returns:
            dict: Dictionary with matching skills, missing skills, and match percentage
        """
        if not job_skills:
            return {
                "matching_skills": [],
                "missing_skills": [],
                "match_percentage": 0.0
            }
        
        # Find matching skills
        matching_skills = [skill for skill in resume_skills if skill.lower() in [s.lower() for s in job_skills]]
        
        # Find missing skills
        missing_skills = [skill for skill in job_skills if skill.lower() not in [s.lower() for s in resume_skills]]
        
        # Calculate match percentage
        match_percentage = (len(matching_skills) / len(job_skills)) * 100 if job_skills else 0.0
        
        return {
            "matching_skills": matching_skills,
            "missing_skills": missing_skills,
            "match_percentage": match_percentage
        }
    
    def generate_interview_questions(self, job_description, resume, matching_skills, n=5):
        """
        Generate interview questions based on job description and resume
        
        Args:
            job_description (str): Job description text
            resume (str): Resume text
            matching_skills (list): List of matching skills
            n (int): Number of questions to generate
            
        Returns:
            list: List of generated interview questions
        """
        questions = []
        
        # Add skill-based questions
        for skill in matching_skills[:min(n, len(matching_skills))]:
            questions.append(f"Can you describe a project where you used {skill}?")
        
        # Add general questions if we need more
        general_questions = [
            "Tell me about your most challenging project and how you overcame obstacles.",
            "How do you stay updated with the latest developments in your field?",
            "Describe a situation where you had to learn a new technology quickly.",
            "How do you approach problem-solving in your work?",
            "Can you explain how you collaborate with team members on projects?"
        ]
        
        # Add general questions if we don't have enough skill-based questions
        remaining = n - len(questions)
        if remaining > 0:
            questions.extend(general_questions[:remaining])
        
        return questions[:n]


if __name__ == "__main__":
    # Test the TF-IDF matcher
    matcher = TFIDFMatcher()
    
    # Example usage
    # job_desc = "Looking for a Python developer with experience in machine learning and SQL."
    # resumes = [
    #     "Experienced Python developer with skills in TensorFlow and SQL database design.",
    #     "Java developer with 5 years of experience in web development."
    # ]
    # 
    # matcher.fit_job_description(job_desc)
    # matcher.transform_resumes(resumes)
    # scores = matcher.get_similarity_scores()
    # print(f"Similarity scores: {scores}")
