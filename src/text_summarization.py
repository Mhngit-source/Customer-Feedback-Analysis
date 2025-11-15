import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import sent_tokenize
import nltk

nltk.download('punkt')

class TextSummarizer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english')
    
    def extractive_summary(self, text, num_sentences=3):
        """Generate extractive summary using TF-IDF and cosine similarity"""
        try:
            # Tokenize into sentences
            sentences = sent_tokenize(text)
            
            if len(sentences) <= num_sentences:
                return text
            
            # Create TF-IDF matrix
            tfidf_matrix = self.vectorizer.fit_transform(sentences)
            
            # Calculate sentence importance using cosine similarity with document
            doc_vector = tfidf_matrix.mean(axis=0)
            similarities = cosine_similarity(tfidf_matrix, doc_vector)
            
            # Get top sentences
            ranked_sentences = sorted(
                [(similarities[i][0], i, sentence) for i, sentence in enumerate(sentences)],
                reverse=True
            )
            
            # Get top N sentences in original order
            top_indices = sorted([item[1] for item in ranked_sentences[:num_sentences]])
            summary = ' '.join([sentences[i] for i in top_indices])
            
            return summary
            
        except Exception as e:
            return f"Summary generation failed: {str(e)}"
    
    def generate_summaries(self, df, text_column='feedback_text'):
        """Generate summaries for all feedback"""
        summaries = []
        
        for text in df[text_column]:
            if len(str(text).split()) > 50:  # Only summarize long texts
                short_summary = self.extractive_summary(text, num_sentences=2)
                detailed_summary = self.extractive_summary(text, num_sentences=4)
            else:
                short_summary = text
                detailed_summary = text
            
            summaries.append({
                'original_text': text,
                'short_summary': short_summary,
                'detailed_summary': detailed_summary
            })
        
        return pd.DataFrame(summaries)

if __name__ == "__main__":
    # Load data
    df = pd.read_csv('../data/cleaned_data.csv')
    
    # Initialize summarizer
    summarizer = TextSummarizer()
    
    print("Generating summaries...")
    summaries_df = summarizer.generate_summaries(df)
    
    # Add summaries to main dataframe
    df['short_summary'] = summaries_df['short_summary']
    df['detailed_summary'] = summaries_df['detailed_summary']
    
    # Save updated dataframe
    df.to_csv('../data/cleaned_data.csv', index=False)
    
    print("Text summarization completed!")
    print("\nSample summaries:")
    for i in range(3):
        print(f"\nOriginal: {df.iloc[i]['feedback_text'][:100]}...")
        print(f"Short Summary: {df.iloc[i]['short_summary']}")
        print("-" * 50)