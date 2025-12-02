"""
Document Parser Module for Resume Screener Application

This module handles parsing of different document formats:
- PDF (.pdf)
- Word Documents (.docx)
- Text files (.txt)

It extracts text content from these documents for further processing.
"""

import os
import re
import PyPDF2
from docx import Document
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Download necessary NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

class DocumentParser:
    """Class to handle parsing of different document formats"""
    
    def __init__(self):
        """Initialize the document parser"""
        self.supported_formats = ['.pdf', '.docx', '.txt']
    
    def parse_document(self, file_path):
        """
        Parse a document and extract its text content
        
        Args:
            file_path (str): Path to the document file
            
        Returns:
            str: Extracted text content from the document
            
        Raises:
            ValueError: If file format is not supported
        """
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_ext}. Supported formats are: {', '.join(self.supported_formats)}")
        
        if file_ext == '.pdf':
            return self._parse_pdf(file_path)
        elif file_ext == '.docx':
            return self._parse_docx(file_path)
        elif file_ext == '.txt':
            return self._parse_txt(file_path)
    
    def _parse_pdf(self, file_path):
        """Extract text from PDF file"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text()
        except Exception as e:
            print(f"Error parsing PDF file: {e}")
            return ""
        
        return text
    
    def _parse_docx(self, file_path):
        """Extract text from DOCX file"""
        text = ""
        try:
            doc = Document(file_path)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
        except Exception as e:
            print(f"Error parsing DOCX file: {e}")
            return ""
        
        return text
    
    def _parse_txt(self, file_path):
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
        except UnicodeDecodeError:
            # Try with a different encoding if UTF-8 fails
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    text = file.read()
            except Exception as e:
                print(f"Error parsing TXT file: {e}")
                return ""
        except Exception as e:
            print(f"Error parsing TXT file: {e}")
            return ""
        
        return text
    
    def preprocess_text(self, text):
        """
        Preprocess the extracted text
        
        Args:
            text (str): Raw text extracted from document
            
        Returns:
            str: Preprocessed text
        """
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and numbers
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\d+', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_skills(self, text, skill_keywords=None):
        """
        Extract skills from the text based on common skill keywords
        
        Args:
            text (str): Preprocessed text
            skill_keywords (list): List of skill keywords to look for
            
        Returns:
            list: List of skills found in the text
        """
        if not text:
            return []
        
        # Default skill keywords if none provided
        if skill_keywords is None:
            skill_keywords = [
                'python', 'java', 'javascript', 'html', 'css', 'sql', 'nosql', 'mongodb',
                'react', 'angular', 'vue', 'node', 'express', 'django', 'flask', 'spring',
                'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git', 'github',
                'machine learning', 'deep learning', 'data science', 'artificial intelligence',
                'nlp', 'computer vision', 'tensorflow', 'pytorch', 'keras', 'scikit-learn',
                'agile', 'scrum', 'kanban', 'jira', 'confluence', 'project management',
                'leadership', 'communication', 'teamwork', 'problem solving', 'critical thinking',
                'c++', 'c#', 'ruby', 'php', 'swift', 'kotlin', 'rust', 'go', 'scala',
                'hadoop', 'spark', 'tableau', 'power bi', 'excel', 'word', 'powerpoint',
                'linux', 'unix', 'windows', 'macos', 'ios', 'android', 'mobile development',
                'web development', 'frontend', 'backend', 'fullstack', 'devops', 'sre',
                'security', 'networking', 'database', 'cloud', 'microservices', 'rest api',
                'graphql', 'soap', 'json', 'xml', 'yaml', 'markdown', 'latex',
                'testing', 'qa', 'automation', 'ci/cd', 'continuous integration',
                'continuous deployment', 'continuous delivery', 'analytics', 'seo', 'marketing'
            ]
        
        # Extract skills - simplified approach without tokenization to avoid NLTK issues
        skills = []
        text_lower = text.lower()
        
        for skill in skill_keywords:
            if skill.lower() in text_lower:
                skills.append(skill)
        
        return skills


if __name__ == "__main__":
    # Test the document parser
    parser = DocumentParser()
    
    # Example usage
    # text = parser.parse_document("path/to/resume.pdf")
    # preprocessed_text = parser.preprocess_text(text)
    # skills = parser.extract_skills(preprocessed_text)
    # print(f"Extracted skills: {skills}")
