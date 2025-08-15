"""
Main sentiment analysis module
"""
import os
import pickle
import logging
from typing import List, Dict, Union, Tuple
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from tqdm import tqdm

from src.preprocessor import TextPreprocessor
from config.config import Config

# Set up logging
logging.basicConfig(level=logging.INFO, format=Config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """
    Main sentiment analysis class supporting multiple approaches
    """
    
    def __init__(self, config: Config = None, model_type: str = None):
        """
        Initialize the sentiment analyzer
        
        Args:
            config: Configuration object
            model_type: Type of model to use ("vader", "textblob", "ml")
        """
        self.config = config or Config()
        self.model_type = model_type or self.config.DEFAULT_MODEL
        self.preprocessor = TextPreprocessor(self.config)
        
        # Initialize analyzers
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.ml_model = None
        self.vectorizer = None
        
        # Create directories if they don't exist
        os.makedirs(self.config.MODELS_DIR, exist_ok=True)
        os.makedirs(self.config.DATA_DIR, exist_ok=True)
        
        # Load ML model if it exists and model_type is 'ml'
        if self.model_type == 'ml':
            self._load_ml_model()
    
    def _load_ml_model(self) -> bool:
        """
        Load pre-trained ML model and vectorizer
        
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            if os.path.exists(self.config.ML_MODEL_PATH) and os.path.exists(self.config.VECTORIZER_PATH):
                with open(self.config.ML_MODEL_PATH, 'rb') as f:
                    self.ml_model = pickle.load(f)
                with open(self.config.VECTORIZER_PATH, 'rb') as f:
                    self.vectorizer = pickle.load(f)
                logger.info("ML model and vectorizer loaded successfully")
                return True
        except Exception as e:
            logger.error(f"Error loading ML model: {e}")
        return False
    
    def _save_ml_model(self) -> None:
        """Save trained ML model and vectorizer"""
        try:
            with open(self.config.ML_MODEL_PATH, 'wb') as f:
                pickle.dump(self.ml_model, f)
            with open(self.config.VECTORIZER_PATH, 'wb') as f:
                pickle.dump(self.vectorizer, f)
            logger.info("ML model and vectorizer saved successfully")
        except Exception as e:
            logger.error(f"Error saving ML model: {e}")
    
    def _classify_sentiment(self, compound_score: float) -> str:
        """
        Classify sentiment based on compound score
        
        Args:
            compound_score: Compound sentiment score
            
        Returns:
            Sentiment label ('positive', 'negative', 'neutral')
        """
        if compound_score >= self.config.POSITIVE_THRESHOLD:
            return 'positive'
        elif compound_score <= self.config.NEGATIVE_THRESHOLD:
            return 'negative'
        else:
            return 'neutral'
    
    def analyze_with_vader(self, text: str) -> Dict[str, Union[str, float]]:
        """
        Analyze sentiment using VADER
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary with sentiment and confidence scores
        """
        # VADER works better with original text (with punctuation and capitalization)
        scores = self.vader_analyzer.polarity_scores(text)
        
        sentiment = self._classify_sentiment(scores['compound'])
        confidence = abs(scores['compound'])
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'scores': scores
        }
    
    def analyze_with_textblob(self, text: str) -> Dict[str, Union[str, float]]:
        """
        Analyze sentiment using TextBlob
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary with sentiment and confidence scores
        """
        # Preprocess text for TextBlob
        processed_text = self.preprocessor.preprocess_text(text)
        
        if not processed_text.strip():
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'polarity': 0.0,
                'subjectivity': 0.0
            }
        
        blob = TextBlob(processed_text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        sentiment = self._classify_sentiment(polarity)
        confidence = abs(polarity)
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'polarity': polarity,
            'subjectivity': subjectivity
        }
    
    def analyze_with_ml(self, text: str) -> Dict[str, Union[str, float]]:
        """
        Analyze sentiment using ML model
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary with sentiment and confidence scores
        """
        if self.ml_model is None or self.vectorizer is None:
            raise ValueError("ML model not trained or loaded. Please train the model first.")
        
        # Preprocess text
        processed_text = self.preprocessor.preprocess_text(text)
        
        if not processed_text.strip():
            return {
                'sentiment': 'neutral',
                'confidence': 0.0
            }
        
        # Vectorize text
        text_vector = self.vectorizer.transform([processed_text])
        
        # Predict sentiment
        prediction = self.ml_model.predict(text_vector)[0]
        probabilities = self.ml_model.predict_proba(text_vector)[0]
        
        # Get confidence (highest probability)
        confidence = max(probabilities)
        
        return {
            'sentiment': prediction,
            'confidence': confidence,
            'probabilities': dict(zip(self.ml_model.classes_, probabilities))
        }
    
    def analyze_text(self, text: str) -> Dict[str, Union[str, float]]:
        """
        Analyze sentiment of a single text using the specified model
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary with sentiment analysis results
        """
        if not isinstance(text, str) or not text.strip():
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'text': text
            }
        
        if self.model_type == 'vader':
            result = self.analyze_with_vader(text)
        elif self.model_type == 'textblob':
            result = self.analyze_with_textblob(text)
        elif self.model_type == 'ml':
            result = self.analyze_with_ml(text)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        result['text'] = text
        result['model'] = self.model_type
        
        return result
    
    def analyze_batch(self, texts: List[str], show_progress: bool = True) -> List[Dict]:
        """
        Analyze sentiment for a batch of texts
        
        Args:
            texts: List of text strings
            show_progress: Whether to show progress bar
            
        Returns:
            List of sentiment analysis results
        """
        results = []
        iterator = tqdm(texts, desc="Analyzing sentiment") if show_progress else texts
        
        for text in iterator:
            result = self.analyze_text(text)
            results.append(result)
        
        return results
    
    def train_ml_model(self, texts: List[str], labels: List[str], 
                      model_type: str = 'naive_bayes', test_size: float = 0.2,
                      random_state: int = 42) -> Dict[str, float]:
        """
        Train an ML model for sentiment analysis
        
        Args:
            texts: List of training texts
            labels: List of corresponding sentiment labels
            model_type: Type of ML model ('naive_bayes', 'logistic_regression', 'random_forest')
            test_size: Proportion of data to use for testing
            random_state: Random state for reproducibility
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Training {model_type} model with {len(texts)} samples")
        
        # Preprocess texts
        processed_texts = self.preprocessor.preprocess_batch(texts)
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
        # Vectorize texts
        X = self.vectorizer.fit_transform(processed_texts)
        y = np.array(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Initialize model
        if model_type == 'naive_bayes':
            self.ml_model = MultinomialNB()
        elif model_type == 'logistic_regression':
            self.ml_model = LogisticRegression(random_state=random_state, max_iter=1000)
        elif model_type == 'random_forest':
            self.ml_model = RandomForestClassifier(n_estimators=100, random_state=random_state)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        self.ml_model.fit(X_train, y_train)
        
        # Evaluate model
        train_score = self.ml_model.score(X_train, y_train)
        test_score = self.ml_model.score(X_test, y_test)
        
        # Cross-validation
        cv_scores = cross_val_score(self.ml_model, X_train, y_train, cv=5)
        
        # Predictions for detailed metrics
        y_pred = self.ml_model.predict(X_test)
        
        logger.info(f"Training completed. Test accuracy: {test_score:.4f}")
        
        # Save model
        self._save_ml_model()
        
        return {
            'train_accuracy': train_score,
            'test_accuracy': test_score,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
    
    def analyze_dataframe(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """
        Analyze sentiment for texts in a pandas DataFrame
        
        Args:
            df: Input DataFrame
            text_column: Name of the column containing text data
            
        Returns:
            DataFrame with added sentiment analysis columns
        """
        logger.info(f"Analyzing sentiment for {len(df)} texts in DataFrame")
        
        # Analyze sentiments
        results = self.analyze_batch(df[text_column].tolist())
        
        # Add results to DataFrame
        df_result = df.copy()
        df_result['sentiment'] = [r['sentiment'] for r in results]
        df_result['confidence'] = [r['confidence'] for r in results]
        df_result['model_used'] = self.model_type
        
        return df_result
    
    def get_sentiment_distribution(self, results: List[Dict]) -> Dict[str, int]:
        """
        Get sentiment distribution from analysis results
        
        Args:
            results: List of sentiment analysis results
            
        Returns:
            Dictionary with sentiment counts
        """
        distribution = {'positive': 0, 'negative': 0, 'neutral': 0}
        
        for result in results:
            sentiment = result.get('sentiment', 'neutral')
            distribution[sentiment] += 1
        
        return distribution
    
    def compare_models(self, texts: List[str]) -> pd.DataFrame:
        """
        Compare results from different sentiment analysis models
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            DataFrame comparing results from different models
        """
        logger.info("Comparing sentiment analysis models")
        
        results_data = []
        
        for i, text in enumerate(tqdm(texts, desc="Comparing models")):
            row_data = {'text': text, 'text_id': i}
            
            # Analyze with VADER
            vader_result = self.analyze_with_vader(text)
            row_data['vader_sentiment'] = vader_result['sentiment']
            row_data['vader_confidence'] = vader_result['confidence']
            
            # Analyze with TextBlob
            textblob_result = self.analyze_with_textblob(text)
            row_data['textblob_sentiment'] = textblob_result['sentiment']
            row_data['textblob_confidence'] = textblob_result['confidence']
            
            # Analyze with ML model if available
            if self.ml_model is not None:
                try:
                    ml_result = self.analyze_with_ml(text)
                    row_data['ml_sentiment'] = ml_result['sentiment']
                    row_data['ml_confidence'] = ml_result['confidence']
                except Exception as e:
                    row_data['ml_sentiment'] = 'error'
                    row_data['ml_confidence'] = 0.0
            
            results_data.append(row_data)
        
        return pd.DataFrame(results_data)