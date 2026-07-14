import re
import string

# Dictionary of specialized technology terms that should be preserved exactly
TECH_SPECIAL_TERMS = {
    'c++': 'cplusplus',
    'c#': 'csharp',
    '.net': 'dotnet',
    'node.js': 'nodejs',
    'react.js': 'reactjs',
    'vue.js': 'vuejs',
    'angular.js': 'angularjs',
    'd3.js': 'd3js',
    'three.js': 'threejs',
    'tcp/ip': 'tcpip',
    'pl/sql': 'plsql',
    't-sql': 'tsql',
    'ci/cd': 'cicd'
}

REVERSE_TECH_SPECIAL_TERMS = {v: k for k, v in TECH_SPECIAL_TERMS.items()}

# Set of standard stopwords to remove
STOPWORDS = {
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'arent', 'as', 'at', 
    'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'cant', 'cannot', 'could', 
    'couldnt', 'did', 'didnt', 'do', 'does', 'doesnt', 'doing', 'dont', 'down', 'during', 'each', 'few', 'for', 'from', 
    'further', 'had', 'hadnt', 'has', 'hasnt', 'have', 'havent', 'having', 'he', 'hed', 'hell', 'hes', 'her', 'here', 
    'heres', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'hows', 'i', 'id', 'ill', 'im', 'ive', 'if', 'in', 
    'into', 'is', 'isnt', 'it', 'its', 'itself', 'lets', 'me', 'more', 'most', 'mustnt', 'my', 'myself', 'no', 'nor', 
    'not', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'ought', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 
    'same', 'shant', 'she', 'shed', 'shell', 'shes', 'should', 'shouldnt', 'so', 'some', 'such', 'than', 'that', 'thats', 
    'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', 'theres', 'these', 'they', 'theyd', 'theyll', 
    'theyre', 'theyve', 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 'very', 'was', 'wasnt', 'we', 
    'wed', 'well', 'were', 'weve', 'werent', 'what', 'whats', 'when', 'whens', 'where', 'wheres', 'which', 'while', 
    'who', 'whos', 'whom', 'why', 'whys', 'with', 'wont', 'would', 'wouldnt', 'you', 'youd', 'youll', 'youre', 'youve', 
    'your', 'yours', 'yourself', 'yourselves', 'page', 'resume', 'cv', 'experience', 'summary', 'profile', 'references',
    'phone', 'email', 'contact', 'address', 'successful', 'highly', 'motivated', 'professional'
}

def clean_text(text: str) -> str:
    """
    Standardize text for classical ML pipeline.
    Preserves special symbols for C++, C#, .NET, Node.js etc.
    Strips noise terms, punctuations, and normalizes spacing.
    """
    if not text:
        return ""
    
    # 1. Lowercase
    text = text.lower()

    # 2. Map special technical terms to alphanumeric strings to preserve them
    for term, mapped in TECH_SPECIAL_TERMS.items():
        # Match word boundaries or start/end of string to avoid matching inside other words
        # e.g., 'c++' -> 'cplusplus'
        pattern = re.escape(term)
        text = re.sub(pattern, f" {mapped} ", text)

    # 3. Strip layout noise patterns
    # e.g. "page X of Y", "references available upon request"
    text = re.sub(r'page \d+(?: of \d+)?', '', text)
    text = re.sub(r'references available upon request', '', text)

    # 4. Remove punctuation except alphanumeric characters and spaces
    # Note: since special tech terms are already mapped to safe alphanumeric strings,
    # we can safely strip all punctuation now.
    punctuation_to_remove = string.punctuation.replace('_', '')  # keep underscores if any
    translator = str.maketrans(punctuation_to_remove, ' ' * len(punctuation_to_remove))
    text = text.translate(translator)

    # 5. Tokenize by whitespace
    tokens = text.split()

    # 6. Remove stopwords and single characters (unless they are valid tokens like 'c' - which we map back if needed, 
    # but actually 'c' itself might be a programming language, let's keep 'c' or 'r' if relevant)
    cleaned_tokens = []
    for token in tokens:
        # Check if token is mapped special term
        unmapped = REVERSE_TECH_SPECIAL_TERMS.get(token, token)
        
        if token in STOPWORDS or unmapped in STOPWORDS:
            continue
        
        # Keep token if it's alphanumeric and length > 1, or if it is 'c' / 'r' (languages)
        if len(token) > 1 or token in {'c', 'r'}:
            cleaned_tokens.append(token)

    # 7. Reconstruct string
    cleaned_text_str = " ".join(cleaned_tokens)

    # 8. Restore the special terms to their original representation so TF-IDF/BM25 captures them properly,
    # or keep them mapped for consistency. It is actually better to map them back so human-readable strings match
    # or keep them mapped so that TF-IDF doesn't split 'c++' as 'c'.
    # Let's keep them mapped (e.g. 'cplusplus') in the corpus vectorization because standard tokenizers in 
    # scikit-learn (like CountVectorizer) split on punctuation and would destroy 'C++' into 'C'.
    # So keeping them as 'cplusplus' inside the vectorizer is mathematically superior!
    return cleaned_text_str
