import os
import re

MAX_FILE_SIZE_MB = 5
SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt'}

def validate_uploaded_file(filename: str, file_size_bytes: int) -> tuple[bool, str]:
    """
    Validates file extension and size.
    Returns (is_valid, error_message).
    """
    ext = os.path.splitext(filename)[1].lower()
    
    if ext not in SUPPORTED_EXTENSIONS:
        return False, f"Unsupported file format: {ext}. Please upload a PDF, DOCX, or TXT file."
        
    size_mb = file_size_bytes / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File size exceeds the limit of {MAX_FILE_SIZE_MB}MB. Current size: {size_mb:.2f}MB."
        
    return True, ""

def validate_extracted_text(text: str) -> tuple[bool, str]:
    """
    Validates the text extracted from the CV.
    Check if empty, non-English, or contains gibberish.
    """
    if not text or len(text.strip()) == 0:
        return False, "Extracted text is empty. The PDF/DOCX file may be scanned or image-only."
        
    # Check if text is mostly non-alphabetic
    words = text.split()
    if len(words) < 5:
        return False, "Resume content is too short. Please provide a more complete resume profile."

    # Simple language check: Check for basic English structural words (the, is, and, to, in, of, for, with)
    english_keywords = {'the', 'is', 'and', 'to', 'in', 'of', 'for', 'with', 'at', 'on', 'my', 'he', 'she', 'was', 'as'}
    text_lower = text.lower()
    matches = [word for word in english_keywords if re.search(r'\b' + re.escape(word) + r'\b', text_lower)]
    
    # If less than 2 common English tokens match in a resume, we flag it for user review
    if len(matches) < 2:
        return False, "Resume language could not be verified as English. Please upload an English-language resume."

    return True, ""
