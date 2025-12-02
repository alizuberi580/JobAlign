"""
Main entry point for the Resume Screener Application

This script runs the Streamlit application and ensures all components are properly integrated.
"""

import os
import sys

# Add the project root directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the app module
from app import main

if __name__ == "__main__":
    # The main() function will be called by Streamlit
    pass
