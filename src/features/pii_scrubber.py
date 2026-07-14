import re
import logging

logger = logging.getLogger(__name__)

# Compile regex patterns for performance
EMAIL_REGEX = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+')
PHONE_REGEX = re.compile(r'(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}')
URL_REGEX = re.compile(r'https?://[^\s<>"]+|www\.[^\s<>"]+')

# Simple heuristics for names (fallbacks if SpaCy is not loaded)
# Match patterns like "Name: John Doe" or standard greetings
NAME_HEURISTIC_REGEX = re.compile(r'\b(?:Name|Name\s*:\s*|Name\s*-\s*)\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})', re.IGNORECASE)

class PIIScrubber:
    def __init__(self, use_spacy: bool = True):
        self.use_spacy = use_spacy
        self.nlp = None
        if use_spacy:
            try:
                import spacy
                # Load small model, disable components we don't need for speed
                self.nlp = spacy.load("en_core_web_sm", disable=["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer"])
            except Exception as e:
                logger.warning(f"Could not load SpaCy model for NER: {e}. Falling back to Regex scrubbers.")
                self.use_spacy = False

    def scrub(self, text: str) -> str:
        if not text:
            return ""

        # 1. Scrub Emails
        text = EMAIL_REGEX.sub("[REDACTED_EMAIL]", text)

        # 2. Scrub Phone Numbers
        text = PHONE_REGEX.sub("[REDACTED_PHONE]", text)

        # 3. Scrub URLs/Social Links
        text = URL_REGEX.sub("[REDACTED_URL]", text)

        # 4. Scrub Names using SpaCy if available
        if self.use_spacy and self.nlp:
            try:
                doc = self.nlp(text)
                # We scrub PERSON and GPE (Geopolitical entities - locations)
                tokens = list(text)
                # Work backwards to preserve indices after edits
                entities = sorted(doc.ents, key=lambda e: e.start_char, reverse=True)
                for ent in entities:
                    if ent.label_ == "PERSON":
                        text = text[:ent.start_char] + "[REDACTED_NAME]" + text[ent.end_char:]
                    elif ent.label_ == "GPE":
                        text = text[:ent.start_char] + "[REDACTED_LOCATION]" + text[ent.end_char:]
            except Exception as e:
                logger.error(f"SpaCy NER scrubbing failed: {e}")
        else:
            # Fallback regex name heuristic
            text = NAME_HEURISTIC_REGEX.sub(r'Name: [REDACTED_NAME]', text)

        return text
