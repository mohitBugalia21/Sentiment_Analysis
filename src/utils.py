"""
Utility functions for sentiment analysis tool
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
from typing import List, Dict, Tuple
import numpy as np
from collections import Counter

from config.config import Config


class SentimentVisualizer:
    """Class for creating sentiment analysis visualizations"""
    
    def __init__(self, config: Config = None):
        """
        Initialize visualizer
        
        Args:
            config: Configuration object
        """
        self.config = config or Config()
        plt.style.use('seaborn-v0_8')
        
    def plot_sentiment_distribution(self, results: List[Dict], 
                                  save_path: str = None, 
                                  interactive: bool = False) -> None:
        """
        Plot sentiment distribution
        
        Args:
            results: List of sentiment analysis results
            save_path: Path to save the plot
            interactive: Whether to create interactive plot
        """
        # Count sentiments
        sentiments = [r['sentiment'] for r in results]
        sentiment_counts = Counter(sentiments)
        
        if interactive:
            # Create interactive plot with Plotly
            fig = px.pie(
                values=list(sentiment_counts.values()),
                names=list(sentiment_counts.keys()),
                title="Sentiment Distribution",
                color_discrete_sequence=self.config.COLOR_PALETTE
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            
            if save_path:
                fig.write_html(save_path.replace('.png', '.html'))
            fig.show()
        else:
            # Create static plot with matplotlib
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.config.FIGURE_SIZE)
            
            # Pie chart
            ax1.pie(sentiment_counts.values(), labels=sentiment_counts.keys(), 
                   autopct='%1.1f%%', colors=self.config.COLOR_PALETTE)
            ax1.set_title('Sentiment Distribution')
            
            # Bar chart
            bars = ax2.bar(sentiment_counts.keys(), sentiment_counts.values(), 
                          color=self.config.COLOR_PALETTE)
            ax2.set_title('Sentiment Counts')
            ax2.set_ylabel('Count')
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}', ha='center', va='bottom')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
    
    def plot_confidence_distribution(self, results: List[Dict], 
                                   save_path: str = None) -> None:
        """
        Plot confidence score distribution by sentiment
        
        Args:
            results: List of sentiment analysis results
            save_path: Path to save the plot
        """
        df = pd.DataFrame(results)
        
        plt.figure(figsize=self.config.FIGURE_SIZE)
        
        # Box plot
        sns.boxplot(data=df, x='sentiment', y='confidence', 
                   palette=self.config.COLOR_PALETTE)
        plt.title('Confidence Score Distribution by Sentiment')
        plt.ylabel('Confidence Score')
        plt.xlabel('Sentiment')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_word_cloud(self, texts: List[str], sentiment: str = 'all',
                         save_path: str = None) -> None:
        """
        Create word cloud for given texts
        
        Args:
            texts: List of text strings
            sentiment: Sentiment filter ('positive', 'negative', 'neutral', 'all')
            save_path: Path to save the word cloud
        """
        # Combine all texts
        combined_text = ' '.join(texts)
        
        # Create word cloud
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=100,
            colormap='viridis'
        ).generate(combined_text)
        
        plt.figure(figsize=self.config.FIGURE_SIZE)
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(f'Word Cloud - {sentiment.capitalize()} Sentiment')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame, 
                            save_path: str = None) -> None:
        """
        Plot model comparison results
        
        Args:
            comparison_df: DataFrame with model comparison results
            save_path: Path to save the plot
        """
        # Count agreements/disagreements
        agreements = []
        model_pairs = [('vader', 'textblob')]
        
        if 'ml_sentiment' in comparison_df.columns:
            model_pairs.extend([('vader', 'ml'), ('textblob', 'ml')])
        
        for model1, model2 in model_pairs:
            col1 = f'{model1}_sentiment'
            col2 = f'{model2}_sentiment'
            
            if col1 in comparison_df.columns and col2 in comparison_df.columns:
                agreement = (comparison_df[col1] == comparison_df[col2]).sum()
                total = len(comparison_df)
                agreement_pct = (agreement / total) * 100
                agreements.append({
                    'models': f'{model1} vs {model2}',
                    'agreement_pct': agreement_pct
                })
        
        if agreements:
            df_agreements = pd.DataFrame(agreements)
            
            plt.figure(figsize=(10, 6))
            bars = plt.bar(df_agreements['models'], df_agreements['agreement_pct'],
                          color=self.config.COLOR_PALETTE[0])
            plt.title('Model Agreement Percentage')
            plt.ylabel('Agreement (%)')
            plt.xlabel('Model Comparison')
            plt.xticks(rotation=45)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}%', ha='center', va='bottom')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()


class DataHandler:
    """Class for handling data input/output operations"""
    
    @staticmethod
    def load_csv(file_path: str, text_column: str = 'text') -> pd.DataFrame:
        """
        Load data from CSV file
        
        Args:
            file_path: Path to CSV file
            text_column: Name of the text column
            
        Returns:
            DataFrame with loaded data
        """
        try:
            df = pd.read_csv(file_path)
            if text_column not in df.columns:
                raise ValueError(f"Column '{text_column}' not found in CSV")
            return df
        except Exception as e:
            raise Exception(f"Error loading CSV: {e}")
    
    @staticmethod
    def save_results(results: List[Dict], output_path: str, 
                    format: str = 'csv') -> None:
        """
        Save analysis results to file
        
        Args:
            results: List of sentiment analysis results
            output_path: Path to save results
            format: Output format ('csv', 'json', 'excel')
        """
        df = pd.DataFrame(results)
        
        if format.lower() == 'csv':
            df.to_csv(output_path, index=False)
        elif format.lower() == 'json':
            df.to_json(output_path, orient='records', indent=2)
        elif format.lower() == 'excel':
            df.to_excel(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    @staticmethod
    def create_sample_data(output_path: str, num_samples: int = 100) -> None:
        """
        Create sample social media data for testing
        
        Args:
            output_path: Path to save sample data
            num_samples: Number of sample texts to generate
        """
        sample_texts = [
            # Positive samples
            "I love this new product! It's amazing!",
            "Great customer service, highly recommended!",
            "Best purchase I've made this year!",
            "Absolutely fantastic experience!",
            "This made my day so much better!",
            "Outstanding quality and fast delivery!",
            "Exceeded all my expectations!",
            "Wonderful customer support team!",
            "This is exactly what I was looking for!",
            "Perfect! Couldn't be happier!",
            
            # Negative samples
            "This is the worst product ever!",
            "Terrible customer service, very disappointed.",
            "Complete waste of money!",
            "I hate everything about this!",
            "Never buying from them again!",
            "Poor quality and overpriced!",
            "This ruined my entire day!",
            "Absolutely horrible experience!",
            "Don't waste your time or money!",
            "Completely useless product!",
            
            # Neutral samples
            "It's okay, nothing special though.",
            "Average product, does what it says.",
            "Received my order today.",
            "The product arrived on time.",
            "It works as described.",
            "Standard quality for the price.",
            "Nothing to complain about.",
            "Met my basic expectations.",
            "It's fine, I guess.",
            "Could be better, could be worse.",
        ]
        
        # Extend to desired number of samples
        extended_samples = []
        while len(extended_samples) < num_samples:
            extended_samples.extend(sample_texts)
        
        # Take only the required number
        extended_samples = extended_samples[:num_samples]
        
        # Create DataFrame
        df = pd.DataFrame({
            'text': extended_samples,
            'source': ['twitter'] * len(extended_samples),
            'timestamp': pd.date_range('2024-01-01', periods=len(extended_samples), freq='H')
        })
        
        # Save to CSV
        df.to_csv(output_path, index=False)


class ModelEvaluator:
    """Class for evaluating sentiment analysis models"""
    
    @staticmethod
    def calculate_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
        """
        Calculate evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
    
    @staticmethod
    def cross_validate_models(texts: List[str], labels: List[str], 
                            models: List[str] = None) -> pd.DataFrame:
        """
        Cross-validate multiple models
        
        Args:
            texts: List of texts
            labels: List of corresponding labels
            models: List of model names to evaluate
            
        Returns:
            DataFrame with cross-validation results
        """
        from sklearn.model_selection import cross_val_score
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from src.preprocessor import TextPreprocessor
        
        if models is None:
            models = ['naive_bayes', 'logistic_regression', 'random_forest']
        
        # Preprocess texts
        preprocessor = TextPreprocessor()
        processed_texts = preprocessor.preprocess_batch(texts)
        
        # Vectorize
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        X = vectorizer.fit_transform(processed_texts)
        y = np.array(labels)
        
        results = []
        
        for model_name in models:
            if model_name == 'naive_bayes':
                model = MultinomialNB()
            elif model_name == 'logistic_regression':
                model = LogisticRegression(max_iter=1000)
            elif model_name == 'random_forest':
                model = RandomForestClassifier(n_estimators=100)
            else:
                continue
            
            # Cross-validation
            cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
            
            results.append({
                'model': model_name,
                'mean_accuracy': cv_scores.mean(),
                'std_accuracy': cv_scores.std(),
                'scores': cv_scores.tolist()
            })
        
        return pd.DataFrame(results)


def setup_nltk_data():
    """Download required NLTK data"""
    import nltk
    
    required_data = [
        'punkt', 'stopwords', 'wordnet', 
        'averaged_perceptron_tagger', 'vader_lexicon'
    ]
    
    for data in required_data:
        try:
            nltk.data.find(f'tokenizers/{data}')
        except LookupError:
            try:
                nltk.data.find(f'corpora/{data}')
            except LookupError:
                try:
                    nltk.data.find(f'taggers/{data}')
                except LookupError:
                    try:
                        nltk.data.find(f'sentiment/{data}')
                    except LookupError:
                        print(f"Downloading {data}...")
                        nltk.download(data)


def create_directory_structure():
    """Create the required directory structure"""
    directories = [
        'data',
        'data/trained_models',
        'config',
        'src',
        'tests',
        'notebooks'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


if __name__ == "__main__":
    # Setup when run directly
    setup_nltk_data()
    create_directory_structure()