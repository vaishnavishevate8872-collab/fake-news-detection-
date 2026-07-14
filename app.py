"""
Fake News Detection System using NLP
A Flask-based web application for detecting fake news using machine learning
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import re
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

app = Flask(__name__)
CORS(app)

# Initialize global variables
model = None
vectorizer = None
model_trained = False

class FakeNewsDetector:
    """
    Fake News Detection Model using NLP and Machine Learning
    """
    
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = None
        self.model = None
        self.accuracy = 0
        self.precision = 0
        self.recall = 0
        self.f1 = 0
        
    def preprocess_text(self, text):
        """
        Preprocess text: lowercase, remove special chars, tokenize, remove stopwords, stem
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and stem
        tokens = [self.stemmer.stem(word) for word in tokens 
                 if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(tokens)
    
    def train_model(self, X_train, X_test, y_train, y_test):
        """
        Train the fake news detection model
        """
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        
        # Create pipeline
        self.model = Pipeline([
            ('tfidf', self.vectorizer),
            ('classifier', MultinomialNB(alpha=0.1))
        ])
        
        # Train model
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        self.recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        self.f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        return {
            'accuracy': float(self.accuracy),
            'precision': float(self.precision),
            'recall': float(self.recall),
            'f1': float(self.f1)
        }
    
    def predict(self, text):
        """
        Predict if text is fake or real news
        """
        if self.model is None:
            return None
        
        preprocessed_text = self.preprocess_text(text)
        prediction = self.model.predict([preprocessed_text])[0]
        confidence = max(self.model.predict_proba([preprocessed_text])[0])
        
        return {
            'prediction': 'FAKE NEWS' if prediction == 1 else 'REAL NEWS',
            'confidence': float(confidence) * 100,
            'label': int(prediction)
        }
    
    def get_metrics(self):
        """
        Get model performance metrics
        """
        return {
            'accuracy': float(self.accuracy),
            'precision': float(self.precision),
            'recall': float(self.recall),
            'f1': float(self.f1)
        }

# Initialize detector
detector = FakeNewsDetector()

def generate_sample_data():
    """
    Generate sample training data for demonstration
    """
    fake_news_samples = [
        "Scientists discover cure for cancer using miracle herb",
        "Celebrity reveals shocking secret never before told",
        "Government hiding truth about aliens",
        "This one weird trick doctors hate will change your life",
        "Breaking: World ending tomorrow according to horoscope",
        "Billionaire gives away entire fortune to random person",
        "Vaccines cause autism says anonymous source",
        "Simple hack will make you rich overnight",
        "Your favorite actor is actually 200 years old",
        "This supplement banned by big pharma",
        "Government mind control device confirmed",
        "Ancient ritual unlocks superhuman powers",
        "Energy drink turns you into superhero",
        "This diet helps you lose 100 pounds in a week",
        "Politician caught in unbelievable scandal",
        "Meteorite to hit earth next week destroying civilization",
        "New technology makes electricity free forever",
        "Mysterious disappearance of world leader",
        "This essential oil cures all diseases",
        "Conspiracy: Moon landing was fake"
    ]
    
    real_news_samples = [
        "New study published in Nature journal shows climate change impact",
        "Federal Reserve announces interest rate decision",
        "Research team develops more efficient solar panels",
        "Company reports quarterly earnings",
        "New legislation passed by parliament",
        "Scientists discover new species in rainforest",
        "University releases latest research findings",
        "Stock market reaches new milestone",
        "International conference discusses global challenges",
        "New medical treatment approved by FDA",
        "Tech company launches new product line",
        "Environmental organization releases annual report",
        "Government announces infrastructure development plan",
        "Sports team wins championship game",
        "Nobel Prize awarded to researcher",
        "New breakthrough in renewable energy",
        "Education reform bill signed into law",
        "Hospital opens new specialized wing",
        "Business merger announcement",
        "Industry association publishes annual survey"
    ]
    
    # Create dataset
    texts = fake_news_samples + real_news_samples
    labels = [1] * len(fake_news_samples) + [0] * len(real_news_samples)
    
    # Preprocess texts
    processed_texts = [detector.preprocess_text(text) for text in texts]
    
    return processed_texts, labels

@app.route('/')
def index():
    """
    Serve the main page
    """
    return render_template('index.html')

@app.route('/api/train', methods=['POST'])
def train():
    """
    Train the model endpoint
    """
    global model_trained
    
    try:
        # Generate sample data
        X, y = generate_sample_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        metrics = detector.train_model(X_train, X_test, y_train, y_test)
        model_trained = True
        
        return jsonify({
            'status': 'success',
            'message': 'Model trained successfully',
            'metrics': metrics,
            'samples_used': len(X)
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict if news is fake or real
    """
    global model_trained
    
    try:
        if not model_trained:
            return jsonify({
                'status': 'error',
                'message': 'Model not trained. Please train the model first.'
            }), 400
        
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({
                'status': 'error',
                'message': 'Please provide text to analyze'
            }), 400
        
        if len(text) < 10:
            return jsonify({
                'status': 'error',
                'message': 'Text must be at least 10 characters long'
            }), 400
        
        result = detector.predict(text)
        
        return jsonify({
            'status': 'success',
            'result': result,
            'text_length': len(text),
            'word_count': len(text.split())
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """
    Get model metrics
    """
    if not model_trained:
        return jsonify({
            'status': 'error',
            'message': 'Model not trained yet'
        }), 400
    
    metrics = detector.get_metrics()
    return jsonify({
        'status': 'success',
        'metrics': metrics
    })

@app.route('/api/preprocess', methods=['POST'])
def preprocess():
    """
    Show preprocessing steps
    """
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({
                'status': 'error',
                'message': 'Please provide text'
            }), 400
        
        preprocessed = detector.preprocess_text(text)
        
        return jsonify({
            'status': 'success',
            'original': text,
            'preprocessed': preprocessed,
            'original_words': len(text.split()),
            'processed_words': len(preprocessed.split())
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

if __name__ == '__main__':
    app.run(debug=True, host='localhost', port=5000)