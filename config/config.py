"""
Configuration file for sentiment analysis tool
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for sentiment analysis tool"""
    
    # Data paths
    DATA_DIR = "data"
    MODELS_DIR = os.path.join(DATA_DIR, "trained_models")
    SAMPLE_DATA_PATH = os.path.join(DATA_DIR, "sample_data.csv")
    
    # Model settings
    DEFAULT_MODEL = "vader"  # Options: "vader", "textblob", "ml"
    ML_MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_model.pkl")
    VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
    
    # Text preprocessing settings
    REMOVE_STOPWORDS = True
    PERFORM_LEMMATIZATION = True
    LOWERCASE = True
    REMOVE_PUNCTUATION = True
    REMOVE_NUMBERS = False
    MIN_WORD_LENGTH = 2
    
    # Sentiment thresholds (for VADER and custom models)
    POSITIVE_THRESHOLD = 0.05
    NEGATIVE_THRESHOLD = -0.05
    
    # Social media API keys (optional)
    TWITTER_API_KEY = os.getenv("TWITTER_API_KEY")
    TWITTER_API_SECRET = os.getenv("TWITTER_API_SECRET")
    TWITTER_ACCESS_TOKEN = os.getenv("TWITTER_ACCESS_TOKEN")
    TWITTER_ACCESS_TOKEN_SECRET = os.getenv("TWITTER_ACCESS_TOKEN_SECRET")
    
    # Visualization settings
    FIGURE_SIZE = (12, 8)
    COLOR_PALETTE = ["#FF6B6B", "#4ECDC4", "#45B7D1"]  # negative, neutral, positive
    
    # Logging
    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"