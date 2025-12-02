"""
Test module for the TF-IDF matcher

This script tests the TFIDFMatcher class with sample job descriptions and resumes
"""

import os
import sys

# Add the parent directory to the path so we can import the modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tfidf_matcher import TFIDFMatcher

def test_tfidf_matcher():
    """Test the TFIDFMatcher class"""
    print("Testing TFIDFMatcher...")
    
    # Sample job description and resumes
    job_desc = """
    Senior Software Engineer
    
    We are looking for a Senior Software Engineer with strong experience in Python, 
    machine learning, and SQL. The ideal candidate should have knowledge of TensorFlow 
    or PyTorch and experience with cloud platforms like AWS or Azure. 
    
    Requirements:
    - 5+ years of experience in software development
    - Strong Python programming skills
    - Experience with machine learning frameworks
    - SQL database design and optimization
    - Git version control
    - Experience with cloud platforms (AWS, Azure, GCP)
    
    Nice to have:
    - Experience with Docker and Kubernetes
    - Knowledge of CI/CD pipelines
    - Frontend development skills (React, Angular)
    """
    
    resumes = [
        """
        John Doe
        Software Engineer
        
        Skills:
        - Python (7 years)
        - Machine Learning (TensorFlow, scikit-learn)
        - SQL (PostgreSQL, MySQL)
        - AWS (EC2, S3, Lambda)
        - Git, GitHub
        - Docker
        
        Experience:
        - Senior Developer at XYZ Corp (2020-Present)
          Developed machine learning models for predictive analytics
          Designed and optimized SQL databases
          Implemented CI/CD pipelines
        
        - Data Scientist at ABC Inc (2018-2020)
          Built and deployed machine learning models
          Worked with large datasets using Python and SQL
        
        Education:
        - MS in Computer Science, University of Technology (2018)
        - BS in Computer Science, State University (2016)
        """,
        
        """
        Jane Smith
        Frontend Developer
        
        Skills:
        - JavaScript, HTML, CSS
        - React, Angular
        - Node.js
        - Git
        - UI/UX Design
        
        Experience:
        - Frontend Developer at Web Solutions (2019-Present)
          Developed responsive web applications using React
          Collaborated with UX designers to implement user interfaces
        
        - Junior Developer at Tech Startup (2017-2019)
          Built and maintained company website
          Implemented frontend features using JavaScript and CSS
        
        Education:
        - BS in Web Development, Digital University (2017)
        """
    ]
    
    # Initialize the matcher
    matcher = TFIDFMatcher()
    
    # Fit the job description
    print("Fitting job description...")
    matcher.fit_job_description(job_desc)
    
    # Transform the resumes
    print("Transforming resumes...")
    matcher.transform_resumes(resumes)
    
    # Get similarity scores
    scores = matcher.get_similarity_scores()
    print(f"Similarity scores: {scores}")
    
    # Get top terms from job description
    top_terms = matcher.get_top_terms(job_desc, n=10)
    print(f"Top terms in job description: {top_terms}")
    
    # Test matching skills
    job_skills = ["Python", "Machine Learning", "SQL", "AWS", "Git", "Docker"]
    resume1_skills = ["Python", "Machine Learning", "SQL", "AWS", "Git", "Docker"]
    resume2_skills = ["JavaScript", "React", "Angular", "Git", "Node.js"]
    
    match1 = matcher.get_matching_skills(job_skills, resume1_skills)
    match2 = matcher.get_matching_skills(job_skills, resume2_skills)
    
    print(f"Resume 1 skill match: {match1['match_percentage']}%")
    print(f"Resume 1 matching skills: {match1['matching_skills']}")
    print(f"Resume 1 missing skills: {match1['missing_skills']}")
    
    print(f"Resume 2 skill match: {match2['match_percentage']}%")
    print(f"Resume 2 matching skills: {match2['matching_skills']}")
    print(f"Resume 2 missing skills: {match2['missing_skills']}")
    
    # Test interview question generation
    questions = matcher.generate_interview_questions(job_desc, resumes[0], match1['matching_skills'], n=3)
    print(f"Generated interview questions: {questions}")
    
    print("TFIDFMatcher tests completed.")

if __name__ == "__main__":
    test_tfidf_matcher()
