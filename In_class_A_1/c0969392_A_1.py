
# In-Class Assignment: Text Representation and Similarity

# Import required libraries
import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize, wordpunct_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK resources (Run once)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# -----------------------------
# Sample Dataset
# -----------------------------
documents = {
    "D1": "Data mining involves extracting useful patterns and insights from large datasets. It is a core concept in machine learning and artificial intelligence.",

    "D2": "Machine learning enables computers to learn from data without being explicitly programmed. It powers modern AI applications.",

    "D3": "Natural language processing is a branch of AI that deals with understanding and generating human language.",

    "D4": "The bag-of-words model represents text as numerical vectors, often used for text classification and clustering tasks."
}

# -----------------------------
# Text Preprocessing Function
# -----------------------------
def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()

    # Tokenization
    try:
        tokens = word_tokenize(text)
    except LookupError:
        tokens = wordpunct_tokenize(text)

    # Remove non-alphabetic words
    tokens = [word for word in tokens if word.isalpha()]

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]

    # Stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]

    return " ".join(tokens)

# Preprocess all documents
processed_docs = {key: preprocess_text(text)
                  for key, text in documents.items()}

print("\nPreprocessed Documents:\n")
for key, value in processed_docs.items():
    print(f"{key}: {value}")

# -----------------------------
# Bag of Words Representation
# -----------------------------
print("\n----- Bag of Words (BoW) -----")

bow_vectorizer = CountVectorizer()
bow_matrix = bow_vectorizer.fit_transform(processed_docs.values())

print("\nVocabulary:")
print(bow_vectorizer.get_feature_names_out())

print("\nBoW Matrix:")
print(bow_matrix.toarray())

# -----------------------------
# TF-IDF Representation
# -----------------------------
print("\n----- TF-IDF Representation -----")

tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(processed_docs.values())

print("\nTF-IDF Feature Names:")
print(tfidf_vectorizer.get_feature_names_out())

print("\nTF-IDF Matrix:")
print(tfidf_matrix.toarray())

# -----------------------------
# Document Similarity (Two Inputs)
# -----------------------------
print("\n----- Cosine Similarity Between D1 and D2 -----")

similarity = cosine_similarity(
    tfidf_matrix[0:1],
    tfidf_matrix[1:2]
)

print("Cosine Similarity (D1, D2):", similarity[0][0])

# -----------------------------
# Pairwise Similarity Matrix
# -----------------------------
print("\n----- Pairwise Similarity Matrix -----")

pairwise_sim = cosine_similarity(tfidf_matrix)

doc_names = list(processed_docs.keys())

print("\n      ", doc_names)

for i in range(len(doc_names)):
    print(doc_names[i], pairwise_sim[i])

