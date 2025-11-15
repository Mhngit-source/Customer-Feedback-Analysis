import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import string

# Download NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True) 
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except:
    print("NLTK data already downloaded")

class DataPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def generate_sample_data(self, num_records=1000):
        """Generate sample customer feedback data"""
        np.random.seed(42)
        
        # Sample feedback templates
        positive_feedbacks = [
            "Great product! I love using it every day.",
            "Excellent customer service, very responsive and helpful.",
            "The quality exceeded my expectations, will buy again.",
            "Amazing features and user-friendly interface.",
            "Fast delivery and good packaging."
        ]
        
        negative_feedbacks = [
            "Poor quality product, stopped working after a week.",
            "Terrible customer service, no response to my complaints.",
            "Not worth the money, very disappointed.",
            "Shipping was delayed by two weeks, unacceptable.",
            "Product doesn't match the description at all."
        ]
        
        neutral_feedbacks = [
            "The product is okay, nothing special.",
            "Average service, could be better.",
            "Received the order on time, product as expected.",
            "Neutral experience, no major issues.",
            "Standard quality product for the price."
        ]
        
        all_feedbacks = positive_feedbacks + negative_feedbacks + neutral_feedbacks
        
        data = []
        for i in range(num_records):
            feedback = np.random.choice(all_feedbacks)
            source = np.random.choice(['email', 'chat', 'social_media'])
            rating = np.random.randint(1, 6)
            
            # Add some variations
            feedback = feedback.replace('.', '!') if np.random.random() > 0.7 else feedback
            feedback = feedback.lower() if np.random.random() > 0.5 else feedback
            
            data.append({
                'feedback_id': i + 1,
                'customer_id': f'CUST{np.random.randint(1000, 9999)}',
                'feedback_text': feedback,
                'source': source,
                'rating': rating,
                'timestamp': pd.Timestamp.now() - pd.Timedelta(days=np.random.randint(1, 30))
            })
        
        return pd.DataFrame(data)
    
    def clean_text(self, text):
        """Clean and preprocess text"""
        if pd.isna(text) or text == "":
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Simple tokenization (avoid NLTK issues)
        tokens = text.split()
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words and token not in string.punctuation]
        
        return ' '.join(tokens)
    
    def preprocess_data(self, df):
        """Main preprocessing function"""
        print("Starting data preprocessing...")
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['feedback_text'])
        
        # Handle missing values
        df['feedback_text'] = df['feedback_text'].fillna('')
        
        # Clean text
        df['cleaned_text'] = df['feedback_text'].apply(self.clean_text)
        
        # Remove rows with empty cleaned text
        df = df[df['cleaned_text'].str.len() > 0]
        
        print(f"Final dataset shape: {df.shape}")
        return df

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    
    # Generate sample data
    print("Generating sample data...")
    raw_data = preprocessor.generate_sample_data(1000)
    raw_data.to_csv('../data/raw_data.csv', index=False)
    
    # Preprocess data
    cleaned_data = preprocessor.preprocess_data(raw_data)
    cleaned_data.to_csv('../data/cleaned_data.csv', index=False)
    
    print("Data preprocessing completed!")
    print(f"Raw data: {len(raw_data)} records")
    print(f"Cleaned data: {len(cleaned_data)} records")