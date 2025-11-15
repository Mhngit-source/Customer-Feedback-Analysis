import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class InsightGenerator:
    def __init__(self, df):
        self.df = df
        if 'timestamp' in df.columns:
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        
    def generate_visualizations(self):
        """Generate comprehensive visualizations"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Sentiment Distribution', 'Feedback Sources', 
                          'Rating Distribution', 'Daily Feedback Trend'),
            specs=[[{"type": "pie"}, {"type": "bar"}],
                   [{"type": "histogram"}, {"type": "scatter"}]]
        )
        
        # Sentiment distribution
        sentiment_counts = self.df['sentiment'].value_counts()
        fig.add_trace(
            go.Pie(labels=sentiment_counts.index, values=sentiment_counts.values),
            row=1, col=1
        )
        
        # Source distribution
        source_counts = self.df['source'].value_counts()
        fig.add_trace(
            go.Bar(x=source_counts.index, y=source_counts.values),
            row=1, col=2
        )
        
        # Rating distribution
        fig.add_trace(
            go.Histogram(x=self.df['rating'], nbinsx=5),
            row=2, col=1
        )
        
        # Daily trend (if timestamp exists)
        if 'timestamp' in self.df.columns:
            daily_counts = self.df.groupby(self.df['timestamp'].dt.date).size()
            fig.add_trace(
                go.Scatter(x=daily_counts.index, y=daily_counts.values, mode='lines+markers'),
                row=2, col=2
        )
        
        fig.update_layout(height=800, showlegend=False, title_text="Customer Feedback Analysis Dashboard")
        return fig
    
    def generate_insights_report(self):
        """Generate comprehensive insights report without emojis"""
        insights = []
        
        # Basic statistics
        total_feedbacks = len(self.df)
        avg_rating = self.df['rating'].mean()
        sentiment_dist = self.df['sentiment'].value_counts(normalize=True)
        
        insights.append("=== CUSTOMER FEEDBACK ANALYSIS REPORT ===")
        insights.append(f"Total Feedbacks Analyzed: {total_feedbacks}")
        insights.append(f"Average Rating: {avg_rating:.2f}/5")
        insights.append(f"Positive Sentiment: {sentiment_dist.get('positive', 0)*100:.1f}%")
        insights.append(f"Negative Sentiment: {sentiment_dist.get('negative', 0)*100:.1f}%")
        insights.append(f"Neutral Sentiment: {sentiment_dist.get('neutral', 0)*100:.1f}%")
        
        # Source analysis
        source_analysis = self.df.groupby('source')['sentiment'].value_counts(normalize=True)
        insights.append("\n=== SOURCE ANALYSIS ===")
        for source in self.df['source'].unique():
            source_data = source_analysis.get(source, {})
            insights.append(f"{source.upper()}:")
            for sentiment in ['positive', 'negative', 'neutral']:
                percent = source_data.get(sentiment, 0) * 100
                insights.append(f"  {sentiment}: {percent:.1f}%")
        
        # Common issues (for negative feedback)
        negative_feedbacks = self.df[self.df['sentiment'] == 'negative']
        if len(negative_feedbacks) > 0:
            insights.append("\n=== COMMON ISSUES (from negative feedback) ===")
            # Get top 5 most common negative feedbacks
            common_issues = negative_feedbacks['feedback_text'].value_counts().head(5)
            for issue, count in common_issues.items():
                insights.append(f"- {issue}: {count} occurrences")
        
        # Rating vs Sentiment correlation
        rating_sentiment = self.df.groupby('rating')['sentiment'].value_counts(normalize=True)
        insights.append("\n=== RATING vs SENTIMENT CORRELATION ===")
        for rating in sorted(self.df['rating'].unique()):
            rating_data = rating_sentiment.get(rating, {})
            insights.append(f"Rating {rating}:")
            for sentiment in ['positive', 'negative', 'neutral']:
                percent = rating_data.get(sentiment, 0) * 100
                insights.append(f"  {sentiment}: {percent:.1f}%")
        
        # Predictions for next month
        insights.append("\n=== PREDICTIONS & RECOMMENDATIONS ===")
        negative_percentage = sentiment_dist.get('negative', 0) * 100
        if negative_percentage > 30:
            insights.append("ALERT: High negative feedback detected! Immediate action required.")
            insights.append("Recommended actions:")
            insights.append("1. Review common issues and address root causes")
            insights.append("2. Implement customer satisfaction improvement plan")
            insights.append("3. Enhance quality control measures")
        elif negative_percentage > 15:
            insights.append("WARNING: Moderate negative feedback level. Monitor closely.")
            insights.append("Recommended actions:")
            insights.append("1. Analyze negative feedback patterns")
            insights.append("2. Improve customer service training")
            insights.append("3. Proactive customer outreach")
        else:
            insights.append("GOOD: Feedback levels maintained. Continue current practices.")
        
        # Predicted trend (simple projection)
        current_positive = sentiment_dist.get('positive', 0) * 100
        if current_positive > 70:
            trend = "improving"
        elif current_positive > 50:
            trend = "stable"
        else:
            trend = "declining"
            
        insights.append(f"Predicted customer satisfaction trend for next month: {trend}")
        
        return "\n".join(insights)

if __name__ == "__main__":
    try:
        # Load data
        df = pd.read_csv('../data/cleaned_data.csv')
        
        # Generate insights
        insight_gen = InsightGenerator(df)
        
        print("Generating visualizations...")
        fig = insight_gen.generate_visualizations()
        fig.write_html("../AI_insights_report.html")
        
        print("Generating insights report...")
        report = insight_gen.generate_insights_report()
        
        # Save report as text file (avoid PDF encoding issues)
        with open("../AI_insights_report.txt", "w", encoding="utf-8") as f:
            f.write(report)
        
        # Also create a simple version without special characters
        simple_report = report.replace('✅', '[OK]').replace('⚠️', '[WARN]').replace('🚨', '[ALERT]')
        with open("../AI_insights_report_simple.txt", "w", encoding="utf-8") as f:
            f.write(simple_report)
        
        print("Insights generation completed!")
        print("\nKey Insights Summary:")
        print("-" * 50)
        lines = report.split('\n')[:15]  # Show first 15 lines
        for line in lines:
            print(line)
            
    except Exception as e:
        print(f"Error in predictive_insights.py: {e}")
        print("Make sure data_preprocessing.py ran successfully first!")