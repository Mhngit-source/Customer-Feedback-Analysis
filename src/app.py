import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import sys
import os

# Add parent directory to path
sys.path.append('..')

from data_preprocessing import DataPreprocessor
from sentiment_model import SentimentAnalyzer
from text_summarization import TextSummarizer
from predictive_insights import InsightGenerator

# Page configuration
st.set_page_config(
    page_title="Customer Feedback Analysis",
    page_icon="📊",
    layout="wide"
)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'analyzer' not in st.session_state:
    st.session_state.analyzer = None

class FeedbackAnalysisApp:
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.analyzer = SentimentAnalyzer()
        self.summarizer = TextSummarizer()
        
        # Load pre-trained model
        try:
            self.analyzer.load_model('../models/sentiment_model.pkl')
            st.session_state.analyzer = self.analyzer
        except:
            st.warning("Could not load pre-trained model. Please train the model first.")
    
    def run(self):
        st.title("🤖 Intelligent Customer Feedback Analysis System")
        st.markdown("---")
        
        # Sidebar
        st.sidebar.title("Navigation")
        app_mode = st.sidebar.selectbox(
            "Choose Analysis Mode",
            ["📊 Dashboard", "📁 Data Upload", "🧠 Sentiment Analysis", 
             "📝 Text Summarization", "🔍 Insights & Predictions"]
        )
        
        if app_mode == "📊 Dashboard":
            self.show_dashboard()
        elif app_mode == "📁 Data Upload":
            self.data_upload()
        elif app_mode == "🧠 Sentiment Analysis":
            self.sentiment_analysis()
        elif app_mode == "📝 Text Summarization":
            self.text_summarization()
        elif app_mode == "🔍 Insights & Predictions":
            self.insights_predictions()
    
    def show_dashboard(self):
        st.header("📊 Analysis Dashboard")
        
        if st.session_state.data is None:
            st.info("Please upload data in the 'Data Upload' section first.")
            return
        
        df = st.session_state.data
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Feedbacks", len(df))
        with col2:
            st.metric("Average Rating", f"{df['rating'].mean():.2f}")
        with col3:
            positive_pct = (df['sentiment'] == 'positive').mean() * 100
            st.metric("Positive Sentiment", f"{positive_pct:.1f}%")
        with col4:
            st.metric("Data Sources", df['source'].nunique())
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Sentiment distribution
            sentiment_counts = df['sentiment'].value_counts()
            fig1 = px.pie(values=sentiment_counts.values, 
                         names=sentiment_counts.index,
                         title="Sentiment Distribution")
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Source distribution
            source_counts = df['source'].value_counts()
            fig2 = px.bar(x=source_counts.index, y=source_counts.values,
                         title="Feedback by Source",
                         labels={'x': 'Source', 'y': 'Count'})
            st.plotly_chart(fig2, use_container_width=True)
        
        # Recent feedback
        st.subheader("Recent Feedbacks")
        st.dataframe(df[['feedback_text', 'sentiment', 'rating', 'source']].head(10))
    
    def data_upload(self):
        st.header("📁 Data Upload & Processing")
        
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"Successfully uploaded {len(df)} records")
                
                # Show raw data
                st.subheader("Raw Data Preview")
                st.dataframe(df.head())
                
                if st.button("Process Data"):
                    with st.spinner("Processing data..."):
                        # Preprocess data
                        processed_df = self.preprocessor.preprocess_data(df)
                        
                        # Analyze sentiment
                        if 'sentiment' not in processed_df.columns:
                            X, y, processed_df = self.analyzer.prepare_data(processed_df)
                        
                        # Generate summaries
                        summaries_df = self.summarizer.generate_summaries(processed_df)
                        processed_df['short_summary'] = summaries_df['short_summary']
                        processed_df['detailed_summary'] = summaries_df['detailed_summary']
                        
                        st.session_state.data = processed_df
                        
                    st.success("Data processing completed!")
                    st.subheader("Processed Data Preview")
                    st.dataframe(processed_df.head())
                    
                    # Download processed data
                    csv = processed_df.to_csv(index=False)
                    st.download_button(
                        label="Download Processed Data",
                        data=csv,
                        file_name="processed_feedback.csv",
                        mime="text/csv"
                    )
                        
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
        
        else:
            st.info("Please upload a CSV file with customer feedback data")
    
    def sentiment_analysis(self):
        st.header("🧠 Real-time Sentiment Analysis")
        
        # Single text analysis
        st.subheader("Analyze Single Feedback")
        user_input = st.text_area("Enter customer feedback text:")
        
        if user_input and st.session_state.analyzer:
            if st.button("Analyze Sentiment"):
                try:
                    sentiment, confidence = st.session_state.analyzer.predict_sentiment(user_input)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Predicted Sentiment", sentiment)
                    with col2:
                        st.metric("Confidence", f"{confidence:.2%}")
                    
                    # Color code based on sentiment
                    if sentiment == 'positive':
                        st.success("✅ Positive feedback detected")
                    elif sentiment == 'negative':
                        st.error("❌ Negative feedback detected")
                    else:
                        st.info("⚪ Neutral feedback detected")
                        
                except Exception as e:
                    st.error(f"Analysis error: {str(e)}")
        
        # Batch analysis
        st.subheader("Batch Analysis")
        if st.session_state.data is not None:
            df = st.session_state.data
            
            # Sentiment distribution
            sentiment_summary = df['sentiment'].value_counts()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.bar(x=sentiment_summary.index, y=sentiment_summary.values,
                           title="Sentiment Distribution",
                           labels={'x': 'Sentiment', 'y': 'Count'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Sentiment by source
                sentiment_source = pd.crosstab(df['source'], df['sentiment'])
                fig = px.bar(sentiment_source, barmode='group',
                           title="Sentiment by Source")
                st.plotly_chart(fig, use_container_width=True)
    
    def text_summarization(self):
        st.header("📝 AI Text Summarization")
        
        if st.session_state.data is None:
            st.info("Please upload and process data first.")
            return
        
        df = st.session_state.data
        
        # Select feedback to summarize
        st.subheader("Summarize Individual Feedback")
        feedback_options = df['feedback_text'].tolist()
        selected_feedback = st.selectbox("Select feedback to summarize:", feedback_options[:20])
        
        if selected_feedback:
            original_text = selected_feedback
            short_summary = self.summarizer.extractive_summary(original_text, 2)
            detailed_summary = self.summarizer.extractive_summary(original_text, 4)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Text")
                st.text_area("", original_text, height=200, key="original")
            
            with col2:
                st.subheader("Summaries")
                st.text_area("Short Summary", short_summary, height=90)
                st.text_area("Detailed Summary", detailed_summary, height=90)
        
        # Bulk summaries
        st.subheader("All Summaries")
        if st.button("Generate All Summaries"):
            with st.spinner("Generating summaries..."):
                summaries_df = self.summarizer.generate_summaries(df)
                st.dataframe(summaries_df[['original_text', 'short_summary']].head(10))
    
    def insights_predictions(self):
        st.header("🔍 Predictive Insights & Analytics")
        
        if st.session_state.data is None:
            st.info("Please upload and process data first.")
            return
        
        df = st.session_state.data
        
        # Generate insights
        insight_gen = InsightGenerator(df)
        
        # Key insights
        st.subheader("📈 Key Performance Indicators")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_feedbacks = len(df)
            st.metric("Total Feedbacks", total_feedbacks)
        
        with col2:
            avg_rating = df['rating'].mean()
            st.metric("Average Rating", f"{avg_rating:.2f}")
        
        with col3:
            positive_pct = (df['sentiment'] == 'positive').mean() * 100
            st.metric("Positive Rate", f"{positive_pct:.1f}%")
        
        with col4:
            negative_pct = (df['sentiment'] == 'negative').mean() * 100
            st.metric("Negative Rate", f"{negative_pct:.1f}%")
        
        # Generate comprehensive dashboard
        st.subheader("📊 Analytics Dashboard")
        fig = insight_gen.generate_visualizations()
        st.plotly_chart(fig, use_container_width=True)
        
        # Insights report
        st.subheader("📋 Detailed Insights Report")
        if st.button("Generate Insights Report"):
            with st.spinner("Generating comprehensive report..."):
                report = insight_gen.generate_insights_report()
                
                # Display report
                st.text_area("Insights Report", report, height=400)
                
                # Download report
                st.download_button(
                    label="Download Insights Report",
                    data=report,
                    file_name="AI_insights_report.txt",
                    mime="text/plain"
                )

if __name__ == "__main__":
    app = FeedbackAnalysisApp()
    app.run()