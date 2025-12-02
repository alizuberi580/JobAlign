"""
Streamlit UI for Resume Screener Application

This module creates a Streamlit web interface for the Resume Screener application.
"""

import os
import tempfile
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from src.document_parser import DocumentParser
from src.tfidf_matcher import TFIDFMatcher

# Set page configuration
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-bottom: 1rem;
    }
    .card {
        padding: 1.5rem;
        border-radius: 0.5rem;
        background-color: #f8f9fa;
        box-shadow: 0 0.25rem 0.75rem rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    .skill-match {
        font-weight: bold;
        color: #4CAF50;
    }
    .skill-missing {
        font-weight: bold;
        color: #F44336;
    }
    .interview-question {
        padding: 0.5rem;
        background-color: #E3F2FD;
        border-left: 0.25rem solid #1E88E5;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

def save_uploaded_file(uploaded_file):
    """Save uploaded file to a temporary location and return the path"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.getvalue())
            return tmp.name
    except Exception as e:
        st.error(f"Error saving uploaded file: {e}")
        return None

def main():
    """Main function to run the Streamlit app"""
    
    # Header
    st.markdown("<h1 class='main-header'>AI Resume Screener</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'>Upload job descriptions and resumes to find the best matches using TF-IDF</p>", unsafe_allow_html=True)
    
    # Initialize session state variables if they don't exist
    if 'job_description_text' not in st.session_state:
        st.session_state.job_description_text = None
    if 'job_skills' not in st.session_state:
        st.session_state.job_skills = None
    if 'resumes_data' not in st.session_state:
        st.session_state.resumes_data = []
    if 'matcher' not in st.session_state:
        st.session_state.matcher = TFIDFMatcher()
    if 'parser' not in st.session_state:
        st.session_state.parser = DocumentParser()
    
    # Create sidebar for file uploads
    with st.sidebar:
        st.markdown("<h2 class='sub-header'>Upload Files</h2>", unsafe_allow_html=True)
        
        # Job Description Upload
        st.markdown("<h3>Job Description</h3>", unsafe_allow_html=True)
        job_desc_file = st.file_uploader("Upload Job Description", type=["pdf", "docx", "txt"], key="job_desc")
        
        if job_desc_file is not None:
            # Save the uploaded file
            job_desc_path = save_uploaded_file(job_desc_file)
            
            if job_desc_path:
                # Parse the job description
                job_description_text = st.session_state.parser.parse_document(job_desc_path)
                
                # Extract skills from job description
                job_skills = st.session_state.parser.extract_skills(job_description_text)
                
                # Store in session state
                st.session_state.job_description_text = job_description_text
                st.session_state.job_skills = job_skills
                
                # Fit the TF-IDF matcher with the job description
                st.session_state.matcher.fit_job_description(job_description_text)
                
                # Clean up temporary file
                os.unlink(job_desc_path)
                
                st.success(f"Job description processed successfully! Found {len(job_skills)} skills.")
        
        # Resume Upload
        st.markdown("<h3>Resumes</h3>", unsafe_allow_html=True)
        resume_files = st.file_uploader("Upload Resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True, key="resumes")
        
        if resume_files and st.session_state.job_description_text:
            # Process button
            if st.button("Process Resumes"):
                # Clear previous results
                st.session_state.resumes_data = []
                
                resume_texts = []
                resume_skills_list = []
                resume_names = []
                
                with st.spinner("Processing resumes..."):
                    for resume_file in resume_files:
                        # Save the uploaded file
                        resume_path = save_uploaded_file(resume_file)
                        
                        if resume_path:
                            # Parse the resume
                            resume_text = st.session_state.parser.parse_document(resume_path)
                            
                            # Extract skills from resume
                            resume_skills = st.session_state.parser.extract_skills(resume_text)
                            
                            # Add to lists
                            resume_texts.append(resume_text)
                            resume_skills_list.append(resume_skills)
                            resume_names.append(resume_file.name)
                            
                            # Clean up temporary file
                            os.unlink(resume_path)
                
                # Transform resumes with TF-IDF
                st.session_state.matcher.transform_resumes(resume_texts)
                
                # Get similarity scores
                similarity_scores = st.session_state.matcher.get_similarity_scores()
                
                # Process each resume
                for i, (resume_name, resume_text, resume_skills, score) in enumerate(zip(resume_names, resume_texts, resume_skills_list, similarity_scores)):
                    # Get skill matching information
                    skill_match_info = st.session_state.matcher.get_matching_skills(st.session_state.job_skills, resume_skills)
                    
                    # Generate interview questions
                    interview_questions = st.session_state.matcher.generate_interview_questions(
                        st.session_state.job_description_text,
                        resume_text,
                        skill_match_info['matching_skills'],
                        n=5
                    )
                    
                    # Store resume data
                    st.session_state.resumes_data.append({
                        'name': resume_name,
                        'text': resume_text,
                        'skills': resume_skills,
                        'score': score,
                        'skill_match_info': skill_match_info,
                        'interview_questions': interview_questions
                    })
                
                st.success(f"Processed {len(resume_files)} resumes successfully!")
    
    # Main content area
    if st.session_state.job_description_text:
        # Display job description details
        st.markdown("<h2 class='sub-header'>Job Description Details</h2>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<h3>Job Description</h3>", unsafe_allow_html=True)
            st.text_area("", st.session_state.job_description_text, height=200, key="job_desc_display", disabled=True)
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<h3>Required Skills</h3>", unsafe_allow_html=True)
            if st.session_state.job_skills:
                for skill in st.session_state.job_skills:
                    st.markdown(f"- {skill}")
            else:
                st.info("No specific skills detected in the job description.")
            st.markdown("</div>", unsafe_allow_html=True)
    
    # Display resume analysis results
    if st.session_state.resumes_data:
        st.markdown("<h2 class='sub-header'>Resume Analysis Results</h2>", unsafe_allow_html=True)
        
        # Sort resumes by score in descending order
        sorted_resumes = sorted(st.session_state.resumes_data, key=lambda x: x['score'], reverse=True)
        
        # Create a DataFrame for visualization
        df = pd.DataFrame({
            'Resume': [r['name'] for r in sorted_resumes],
            'Relevance Score': [r['score'] * 100 for r in sorted_resumes],
            'Skills Match': [r['skill_match_info']['match_percentage'] for r in sorted_resumes]
        })
        
        # Visualization
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("<h3>Relevance Scores</h3>", unsafe_allow_html=True)
            fig = px.bar(df, x='Resume', y='Relevance Score', 
                         labels={'Resume': 'Resume', 'Relevance Score': 'Relevance Score (%)'},
                         color='Relevance Score', color_continuous_scale='blues')
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("<h3>Skills Match</h3>", unsafe_allow_html=True)
            fig = px.bar(df, x='Resume', y='Skills Match',
                         labels={'Resume': 'Resume', 'Skills Match': 'Skills Match (%)'},
                         color='Skills Match', color_continuous_scale='greens')
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed results for each resume
        st.markdown("<h3>Detailed Results</h3>", unsafe_allow_html=True)
        
        for i, resume_data in enumerate(sorted_resumes):
            with st.expander(f"{i+1}. {resume_data['name']} - Score: {resume_data['score']*100:.2f}%"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("<h4>Resume Content</h4>", unsafe_allow_html=True)
                    st.text_area("", resume_data['text'], height=200, key=f"resume_text_{i}", disabled=True)
                
                with col2:
                    st.markdown("<h4>Skills Analysis</h4>", unsafe_allow_html=True)
                    
                    # Matching skills
                    st.markdown("<p><strong>Matching Skills:</strong></p>", unsafe_allow_html=True)
                    if resume_data['skill_match_info']['matching_skills']:
                        for skill in resume_data['skill_match_info']['matching_skills']:
                            st.markdown(f"<p class='skill-match'>✓ {skill}</p>", unsafe_allow_html=True)
                    else:
                        st.info("No matching skills found.")
                    
                    # Missing skills
                    st.markdown("<p><strong>Missing Skills:</strong></p>", unsafe_allow_html=True)
                    if resume_data['skill_match_info']['missing_skills']:
                        for skill in resume_data['skill_match_info']['missing_skills']:
                            st.markdown(f"<p class='skill-missing'>✗ {skill}</p>", unsafe_allow_html=True)
                    else:
                        st.success("No missing skills!")
                
                # Interview questions
                st.markdown("<h4>Suggested Interview Questions</h4>", unsafe_allow_html=True)
                for question in resume_data['interview_questions']:
                    st.markdown(f"<div class='interview-question'>{question}</div>", unsafe_allow_html=True)
    
    # Display instructions if no job description uploaded
    if not st.session_state.job_description_text:
        st.info("Please upload a job description to get started.")
    
    # Display instructions if job description uploaded but no resumes processed
    if st.session_state.job_description_text and not st.session_state.resumes_data:
        st.info("Please upload resumes and click 'Process Resumes' to analyze them.")
    
    # Footer
    st.markdown("---")
    st.markdown("<p style='text-align: center;'>AI Resume Screener using TF-IDF | Developed with Streamlit</p>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
