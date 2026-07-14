import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.features.build_features import clean_text
from src.features.pii_scrubber import PIIScrubber

def test_acronym_preservation():
    raw_text = "I develop in C++ and C# and use Node.js and .NET."
    cleaned = clean_text(raw_text)
    
    # Check that mapped placeholders are preserved and stop words are stripped
    assert "cplusplus" in cleaned
    assert "csharp" in cleaned
    assert "nodejs" in cleaned
    assert "dotnet" in cleaned
    
    # Check that standard stop words are deleted
    assert "i" not in cleaned.split()
    assert "and" not in cleaned.split()

def test_layout_noise_removal():
    raw_text = "My resume Page 1 of 5. References available upon request."
    cleaned = clean_text(raw_text)
    assert "page" not in cleaned.split()
    assert "references" not in cleaned.split()
    assert "available" not in cleaned.split()

def test_pii_redaction_regex():
    # Use spacy=False for local unittest verification stability
    scrubber = PIIScrubber(use_spacy=False)
    raw_text = "John Doe, email: john.doe@email.com, contact: +1-234-567-8900"
    
    scrubbed = scrubber.scrub(raw_text)
    
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "[REDACTED_PHONE]" in scrubbed
    assert "john.doe@email.com" not in scrubbed
    assert "234-567-8900" not in scrubbed
