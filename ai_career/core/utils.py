import os
import re
from pdfplumber import open as pdf_open
from docx import Document

def extract_text_from_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    text = ""

    if ext == ".pdf":
        with pdf_open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text()
    elif ext == ".docx":
        doc = Document(file_path)
        for para in doc.paragraphs:
            text += para.text + "\n"
    else:
        with open(file_path, "r") as f:
            text = f.read()

    return text.strip()

def preprocess_text(text):
    """Clean and preprocess text for analysis"""
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and extra whitespace
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    # Remove extra spaces
    text = text.strip()
    
    return text