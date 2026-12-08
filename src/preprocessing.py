
import re
from nltk.stem import PorterStemmer


# Common English stopwords
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "does", "do", "did", "how", "what", "which",
    "who", "when", "where", "why", "to", "of",
    "in", "on", "at", "for", "and", "or", "but",
    "with", "from", "by", "it", "this", "that",
    "be", "been", "being", "has", "have", "had",
    "he", "she", "they", "them", "their", "we",
    "you", "your", "i", "me", "my", "our"
}


stemmer = PorterStemmer()


def preprocess_text(text):
    """
    Convert text into normalized tokens:
    1. Lowercase
    2. Tokenization
    3. Stopword removal
    4. Stemming
    """

    words = re.findall(r"\b[a-z0-9]+\b", text.lower())

    words = [
        word for word in words
        if word not in STOPWORDS
    ]

    words = [
        stemmer.stem(word)
        for word in words
    ]

    return words
