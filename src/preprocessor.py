"""
Text preprocessing module for sentiment analysis
"""
import re
import string
from typing import List, Union
import nltk
from nltk.tokenize import word_tokenize, TweetTokenizer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag
from config.config import Config

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')


class TextPreprocessor:
    """Text preprocessing class for sentiment analysis"""
    
    def __init__(self, config: Config = None):
        """
        Initialize the preprocessor
        
        Args:
            config: Configuration object with preprocessing settings
        """
        self.config = config or Config()
        self.lemmatizer = WordNetLemmatizer()
        self.tweet_tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True, strip_handles=True)
        
        # Load English stopwords
        self.stop_words = set(stopwords.words('english'))
        
        # Add custom social media stopwords
        social_media_stopwords = {
            'rt', 'via', 'amp', 'http', 'https', 'www', 'com', 'co', 
            'twitter', 'facebook', 'instagram', 'tiktok', 'snapchat'
        }
        self.stop_words.update(social_media_stopwords)
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        if self.config.LOWERCASE:
            text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www.\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove mentions and hashtags (keep the text after #)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove numbers if specified
        if self.config.REMOVE_NUMBERS:
            text = re.sub(r'\d+', '', text)
        
        # Remove punctuation if specified
        if self.config.REMOVE_PUNCTUATION:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        return text.strip()
    
    def tokenize(self, text: str, social_media: bool = True) -> List[str]:
        """
        Tokenize text into words
        
        Args:
            text: Input text string
            social_media: Whether to use social media-aware tokenizer
            
        Returns:
            List of tokens
        """
        if social_media:
            tokens = self.tweet_tokenizer.tokenize(text)
        else:
            tokens = word_tokenize(text)
        
        # Filter tokens by minimum length
        tokens = [token for token in tokens if len(token) >= self.config.MIN_WORD_LENGTH]
        
        return tokens
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered token list
        """
        if not self.config.REMOVE_STOPWORDS:
            return tokens
        
        return [token for token in tokens if token.lower() not in self.stop_words]
    
    def get_wordnet_pos(self, treebank_tag: str) -> str:
        """
        Map POS tag to first character lemmatize() accepts
        
        Args:
            treebank_tag: POS tag from nltk.pos_tag
            
        Returns:
            WordNet POS tag
        """
        if treebank_tag.startswith('J'):
            return 'a'  # adjective
        elif treebank_tag.startswith('V'):
            return 'v'  # verb
        elif treebank_tag.startswith('N'):
            return 'n'  # noun
        elif treebank_tag.startswith('R'):
            return 'r'  # adverb
        else:
            return 'n'  # default to noun
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens using WordNet lemmatizer
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of lemmatized tokens
        """
        if not self.config.PERFORM_LEMMATIZATION:
            return tokens
        
        # Get POS tags for better lemmatization
        pos_tags = pos_tag(tokens)
        
        lemmatized_tokens = []
        for token, pos in pos_tags:
            wordnet_pos = self.get_wordnet_pos(pos)
            lemmatized_token = self.lemmatizer.lemmatize(token, pos=wordnet_pos)
            lemmatized_tokens.append(lemmatized_token)
        
        return lemmatized_tokens
    
    def preprocess_text(self, text: str, social_media: bool = True) -> str:
        """
        Complete preprocessing pipeline for a single text
        
        Args:
            text: Input text string
            social_media: Whether to use social media-specific preprocessing
            
        Returns:
            Preprocessed text string
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(cleaned_text, social_media=social_media)
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        tokens = self.lemmatize_tokens(tokens)
        
        # Join tokens back into string
        return ' '.join(tokens)
    
    def preprocess_batch(self, texts: List[str], social_media: bool = True) -> List[str]:
        """
        Preprocess a batch of texts
        
        Args:
            texts: List of input text strings
            social_media: Whether to use social media-specific preprocessing
            
        Returns:
            List of preprocessed text strings
        """
        return [self.preprocess_text(text, social_media) for text in texts]
    
    def get_tokens_only(self, text: str, social_media: bool = True) -> List[str]:
        """
        Get only tokens without joining back to string
        
        Args:
            text: Input text string
            social_media: Whether to use social media-specific preprocessing
            
        Returns:
            List of preprocessed tokens
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(cleaned_text, social_media=social_media)
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        tokens = self.lemmatize_tokens(tokens)
        
        return tokens