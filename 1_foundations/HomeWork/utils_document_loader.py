# This utility function reads all text from different types of documents in a folder
# Supported file types: .txt, .pdf, .docx (Word), and .pages (Mac)
# It combines all the text into one big string and returns it

import os  # Helps us access files and folders
from pypdf import PdfReader  # For reading PDF files
from docx import Document  # For reading Microsoft Word .docx files
import subprocess  # Used to extract info from .pages files on Mac
import logging  # To log errors and messages

# Set up logger to show warnings or errors
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_text_from_all_documents(directory="me"):
    all_text = ""  # This will hold all the combined text from different files

    # Loop through all files in the given folder
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)  # Get full path of the file

        # Case 1: Handle plain text files
        if filename.endswith(".txt"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    all_text += f.read() + "\n"
            except Exception as e:
                logger.warning(f"Error reading TXT file {filename}: {e}")

        # Case 2: Handle PDF files
        elif filename.endswith(".pdf"):
            try:
                reader = PdfReader(filepath)
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        all_text += text + "\n"
            except Exception as e:
                logger.warning(f"Error reading PDF file {filename}: {e}")

        # Case 3: Handle Word .docx files
        elif filename.endswith(".docx"):
            try:
                doc = Document(filepath)
                for para in doc.paragraphs:
                    all_text += para.text + "\n"
            except Exception as e:
                logger.warning(f"Error reading DOCX file {filename}: {e}")

        # Case 4: Handle Mac .pages files using system tool
        elif filename.endswith(".pages"):
            try:
                # Use 'mdls' command on Mac to extract text content from Pages file
                output = subprocess.check_output([
                    "mdls", "-name", "kMDItemTextContent", filepath
                ], stderr=subprocess.DEVNULL).decode("utf-8")
                if "=" in output:
                    text_content = output.split("=", 1)[1].strip().strip('"')
                    all_text += text_content + "\n"
            except Exception as e:
                logger.warning(f"Error reading PAGES file {filename}: {e}")

        else:
            logger.info(f"Unsupported file skipped: {filename}")

    # Return everything we collected
    return all_text
