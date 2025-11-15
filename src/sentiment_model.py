import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import pickle
import os
import re

class SentimentAnalyzer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.model = None
        
    def label_sentiment(self, text):
        """Label sentiment using simple keyword-based approach (no TextBlob needed)"""
        text = str(text).lower()
        
        # Positive keywords
        positive_words = ['great', 'excellent', 'amazing', 'good', 'love', 'awesome', 'fantastic', 
                         'wonderful', 'perfect', 'outstanding', 'superb', 'nice', 'best', 'happy']
        
        # Negative keywords  
        negative_words = ['poor', 'terrible', 'bad', 'horrible', 'awful', 'disappointing', 'disappointed',
                         'worst', 'waste', 'rubbish', 'useless', 'broken', 'failed', 'issue', 'problem']
        
        positive_count = sum(1 for word in positive_words if word in text)
        negative_count = sum(1 for word in negative_words if word in text)
        
        if positive_count > negative_count:
            return 'positive'
        elif negative_count > positive_count:
            return 'negative'
        else:
            return 'neutral'
    
    def prepare_data(self, df):
        """Prepare data for training"""
        # Use keyword-based approach to create initial labels
        df['sentiment'] = df['cleaned_text'].apply(self.label_sentiment)
        
        # Vectorize text
        X = self.vectorizer.fit_transform(df['cleaned_text'])
        y = df['sentiment']
        
        return X, y, df
    
    def train_model(self, X, y):
        """Train the sentiment classification model"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.model.fit(X_train, y_train)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print("=== Model Performance ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return self.model
    
    def predict_sentiment(self, text):
        """Predict sentiment for new text"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Clean text (simple cleaning)
        text_clean = ' '.join([word for word in str(text).lower().split() 
                             if word.isalpha()])
        
        # Vectorize
        text_vec = self.vectorizer.transform([text_clean])
        
        # Predict
        prediction = self.model.predict(text_vec)[0]
        probability = np.max(self.model.predict_proba(text_vec))
        
        return prediction, probability
    
    def save_model(self, filepath):
        """Save model and vectorizer"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'vectorizer': self.vectorizer
            }, f)
    
    def load_model(self, filepath):
        """Load model and vectorizer"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.vectorizer = data['vectorizer']

if __name__ == "__main__":
    # Load cleaned data
    df = pd.read_csv('../data/cleaned_data.csv')
    
    # Initialize and train model
    analyzer = SentimentAnalyzer()
    X, y, labeled_df = analyzer.prepare_data(df)
    
    print("Training sentiment model...")
    analyzer.train_model(X, y)
    
    # Save model
    os.makedirs('../models', exist_ok=True)
    analyzer.save_model('../models/sentiment_model.pkl')
    
    # Save labeled data
    labeled_df.to_csv('../data/cleaned_data.csv', index=False)
    
    print("Model training completed and saved!")