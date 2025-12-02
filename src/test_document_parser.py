"""
Test module for the document parser

This script tests the DocumentParser class with sample documents
"""

import os
import sys
import tempfile

# Add the parent directory to the path so we can import the document_parser module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_parser import DocumentParser

def create_sample_files():
    """Create sample files for testing"""
    # Create a temporary directory
    temp_dir = tempfile.mkdtemp()
    
    # Create a sample text file
    txt_path = os.path.join(temp_dir, "sample_resume.txt")
    with open(txt_path, "w") as f:
        f.write("""
        John Doe
        Software Engineer
        
        Skills:
        - Python
        - Machine Learning
        - TensorFlow
        - SQL
        - Git
        
        Experience:
        - Software Engineer at XYZ Corp (2020-Present)
        - Data Scientist at ABC Inc (2018-2020)
        
        Education:
        - MS in Computer Science, University of Technology (2018)
        - BS in Computer Science, State University (2016)
        """)
    
    return temp_dir, txt_path

def test_document_parser():
    """Test the DocumentParser class"""
    print("Testing DocumentParser...")
    
    # Create sample files
    temp_dir, txt_path = create_sample_files()
    
    # Initialize the parser
    parser = DocumentParser()
    
    # Test parsing a text file
    print(f"Parsing text file: {txt_path}")
    text = parser.parse_document(txt_path)
    print(f"Extracted text length: {len(text)}")
    print(f"First 100 characters: {text[:100]}...")
    
    # Test preprocessing
    preprocessed_text = parser.preprocess_text(text)
    print(f"Preprocessed text length: {len(preprocessed_text)}")
    print(f"First 100 characters: {preprocessed_text[:100]}...")
    
    # Test skill extraction
    skills = parser.extract_skills(preprocessed_text)
    print(f"Extracted skills: {skills}")
    
    # Clean up
    os.remove(txt_path)
    os.rmdir(temp_dir)
    
    print("DocumentParser tests completed.")

if __name__ == "__main__":
    test_document_parser()
