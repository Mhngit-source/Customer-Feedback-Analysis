#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main execution script for Customer Feedback Analysis System
Run this script to execute the complete pipeline
"""

import os
import sys
import subprocess

def run_script(script_name, description):
    """Run a Python script with error handling"""
    print("\n" + "="*50)
    print(f"🚀 {description}")
    print("="*50)
    
    try:
        result = subprocess.run([sys.executable, script_name], 
                              cwd='src', check=True, capture_output=True, text=True)
        print("✅ Success!")
        if result.stdout:
            print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {script_name}:")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")
        return False
    
    return True

def main():
    """Main execution function"""
    print("🤖 INTELLIGENT CUSTOMER FEEDBACK ANALYSIS SYSTEM")
    print("Starting complete pipeline execution...")
    
    # Create necessary directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Step 1: Data preprocessing
    if not run_script('data_preprocessing.py', 'Step 1: Data Generation & Preprocessing'):
        return
    
    # Step 2: Sentiment analysis
    if not run_script('sentiment_model.py', 'Step 2: Sentiment Analysis Model Training'):
        return
    
    # Step 3: Text summarization
    if not run_script('text_summarization.py', 'Step 3: Text Summarization'):
        return
    
    # Step 4: Predictive insights
    if not run_script('predictive_insights.py', 'Step 4: Predictive Insights Generation'):
        return
    
    print("\n" + "="*50)
    print("🎉 PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("="*50)
    print("\n📁 Generated Files:")
    print("✅ data/raw_data.csv - Raw sample data")
    print("✅ data/cleaned_data.csv - Preprocessed data")
    print("✅ models/sentiment_model.pkl - Trained ML model")
    print("✅ AI_insights_report.pdf - Analysis insights")
    
    print("\n🚀 To run the web application:")
    print("   streamlit run src/app.py")
    
    print("\n📊 Project Structure:")
    print("""
    customer-feedback-analysis/
    ├── data/              # Data files
    ├── src/               # Source code
    ├── models/            # ML models
    ├── requirements.txt   # Dependencies
    └── README.md         # Documentation
    """)

if __name__ == "__main__":
    main()
