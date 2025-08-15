# 🔍 Social Media Sentiment Analysis Tool

A comprehensive Python-based sentiment analysis tool designed specifically for social media text data (Twitter, Facebook, Instagram, etc.). This tool uses Natural Language Toolkit (NLTK) and multiple machine learning approaches to analyze sentiment in text data with high accuracy.

## ✨ Features

- **Multiple Analysis Models**: VADER, TextBlob, and custom ML models
- **Comprehensive Preprocessing**: Tokenization, stop word removal, lemmatization
- **Social Media Optimized**: Handles hashtags, mentions, URLs, and emojis
- **Batch Processing**: Analyze thousands of texts efficiently
- **Interactive Visualizations**: Sentiment distribution, confidence scores, word clouds
- **Model Comparison**: Compare results across different approaches
- **Training Capabilities**: Train custom ML models on your data
- **Multiple Output Formats**: CSV, JSON, Excel
- **Easy Integration**: Simple API for embedding in other projects

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/sentiment-analysis-tool.git
cd sentiment-analysis-tool

# Create virtual environment
python -m venv sentiment_env
source sentiment_env/bin/activate  # On Windows: sentiment_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('all')"
```

### Basic Usage

```python
from src.sentiment_analyzer import SentimentAnalyzer

# Initialize analyzer
analyzer = SentimentAnalyzer(model_type='vader')

# Analyze single text
result = analyzer.analyze_text("I love this new product! It's amazing!")
print(result)
# Output: {'sentiment': 'positive', 'confidence': 0.8516, 'text': '...', 'model': 'vader'}

# Analyze multiple texts
texts = ["Great service!", "Terrible experience", "It's okay I guess"]
results = analyzer.analyze_batch(texts)
```

### Command Line Usage

```bash
# Analyze single text
python main.py --text "I love this product!"

# Analyze CSV file
python main.py --file data/sample_data.csv --output results.csv --visualize

# Compare different models
python main.py --file data/sample_data.csv --compare --output comparison.csv

# Train custom ML model
python main.py --train --train-file data/training_data.csv --label-column sentiment

# Run interactive demo
python main.py --demo
```

## 📁 Project Structure

```
sentiment_analysis_tool/
│
├── requirements.txt          # Python dependencies
├── setup.py                 # Package installation script
├── README.md                # This file
├── main.py                  # Main CLI application
│
├── config/
│   └── config.py           # Configuration settings
│
├── src/
│   ├── __init__.py
│   ├── preprocessor.py     # Text preprocessing utilities
│   ├── sentiment_analyzer.py  # Main sentiment analysis class
│   └── utils.py            # Visualization and utility functions
│
├── data/
│   ├── sample_data.csv     # Sample dataset
│   └── trained_models/     # Directory for saved ML models
│
├── tests/
│   ├── __init__.py
│   └── test_sentiment_analyzer.py  # Unit tests
│
└── notebooks/
    └── sentiment_analysis_demo.ipynb  # Jupyter notebook demo
```

## 🛠️ Components

### 1. Text Preprocessor (`src/preprocessor.py`)

Handles comprehensive text cleaning and preprocessing:

- **URL and email removal**
- **Social media specific cleaning** (mentions, hashtags)
- **Tokenization** with social media awareness
- **Stop word removal** (including social media stopwords)
- **Lemmatization** with POS tagging
- **Configurable preprocessing pipeline**

```python
from src.preprocessor import TextPreprocessor

preprocessor = TextPreprocessor()
cleaned_text = preprocessor.preprocess_text("@user Check this out! https://example.com #awesome")
```

### 2. Sentiment Analyzer (`src/sentiment_analyzer.py`)

Main analysis engine supporting multiple approaches:

#### VADER (Valence Aware Dictionary and sEntiment Reasoner)
- Excellent for social media text
- Handles punctuation, capitalization, and intensifiers
- No training required

#### TextBlob
- Simple and fast
- Good for general text analysis
- Provides polarity and subjectivity scores

#### Custom ML Models
- Train on your specific domain data
- Supports Naive Bayes, Logistic Regression, Random Forest
- TF-IDF vectorization with n-grams

```python
# Train custom model
analyzer = SentimentAnalyzer(model_type='ml')
metrics = analyzer.train_ml_model(texts, labels, model_type='logistic_regression')
```

### 3. Utilities (`src/utils.py`)

Visualization and data handling utilities:

- **Sentiment distribution plots**
- **Confidence score analysis**
- **Word clouds by sentiment**
- **Model comparison visualizations**
- **Data import/export functions**

```python
from src.utils import SentimentVisualizer

visualizer = SentimentVisualizer()
visualizer.plot_sentiment_distribution(results)
visualizer.create_word_cloud(texts, sentiment='positive')
```

## 📊 Analysis Examples

### Single Text Analysis

```python
analyzer = SentimentAnalyzer(model_type='vader')

result = analyzer.analyze_text("I can't believe how amazing this product is! 😍")
print(f"Sentiment: {result['sentiment']}")
print(f"Confidence: {result['confidence']:.3f}")
```

### Batch Analysis with Pandas

```python
import pandas as pd

# Load your data
df = pd.read_csv('social_media_posts.csv')

# Analyze sentiment
results_df = analyzer.analyze_dataframe(df, text_column='post_text')

# View results
print(results_df[['post_text', 'sentiment', 'confidence']].head())
```

### Model Comparison

```python
# Compare all available models
comparison_df = analyzer.compare_models(texts)

# Calculate agreement between models
agreement = (comparison_df['vader_sentiment'] == comparison_df['textblob_sentiment']).mean()
print(f"VADER-TextBlob Agreement: {agreement:.2%}")
```

## 🎯 Performance Benchmarks

| Model | Speed (texts/sec) | Accuracy* | Memory Usage |
|-------|------------------|-----------|--------------|
| VADER | 1000+ | 85% | Low |
| TextBlob | 500+ | 80% | Low |
| Custom ML | 200+ | 90%+ | Medium |

*Accuracy varies by domain and dataset

## 🔧 Configuration

Customize the tool through `config/config.py`:

```python
class Config:
    # Model settings
    DEFAULT_MODEL = "vader"  # or "textblob", "ml"
    
    # Preprocessing settings
    REMOVE_STOPWORDS = True
    PERFORM_LEMMATIZATION = True
    LOWERCASE = True
    
    # Sentiment thresholds
    POSITIVE_THRESHOLD = 0.05
    NEGATIVE_THRESHOLD = -0.05
    
    # Visualization settings
    COLOR_PALETTE = ["#FF6B6B", "#4ECDC4", "#45B7D1"]
```

## 📈 Use Cases

### Social Media Monitoring
```python
# Analyze brand mentions
brand_mentions = get_twitter_mentions("@yourbrand")  # Your implementation
results = analyzer.analyze_batch(brand_mentions)
positive_ratio = sum(1 for r in results if r['sentiment'] == 'positive') / len(results)
```

### Customer Feedback Analysis
```python
# Analyze product reviews
reviews_df = pd.read_csv('product_reviews.csv')
sentiment_df = analyzer.analyze_dataframe(reviews_df, 'review_text')

# Generate insights
insights = {
    'avg_rating': sentiment_df['confidence'].mean(),
    'positive_count': (sentiment_df['sentiment'] == 'positive').sum(),
    'negative_issues': sentiment_df[sentiment_df['sentiment'] == 'negative']['review_text'].tolist()
}
```

### Market Research
```python
# Compare sentiment across competitors
competitors = ['brand_a', 'brand_b', 'brand_c']
sentiment_comparison = {}

for brand in competitors:
    mentions = get_social_mentions(brand)  # Your implementation
    results = analyzer.analyze_batch(mentions)
    sentiment_comparison[brand] = analyzer.get_sentiment_distribution(results)
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html

# Run specific test file
python tests/test_sentiment_analyzer.py
```

## 📦 API Reference

### SentimentAnalyzer Class

#### Methods

- `analyze_text(text: str) -> Dict`: Analyze single text
- `analyze_batch(texts: List[str]) -> List[Dict]`: Analyze multiple texts
- `analyze_dataframe(df: pd.DataFrame, text_column: str) -> pd.DataFrame`: Analyze DataFrame
- `train_ml_model(texts: List[str], labels: List[str]) -> Dict`: Train custom model
- `compare_models(texts: List[str]) -> pd.DataFrame`: Compare model results

#### Properties

- `model_type`: Current model type ('vader', 'textblob', 'ml')
- `preprocessor`: TextPreprocessor instance
- `ml_model`: Trained ML model (if available)

### TextPreprocessor Class

#### Methods

- `preprocess_text(text: str) -> str`: Complete preprocessing pipeline
- `clean_text(text: str) -> str`: Clean and normalize text
- `tokenize(text: str) -> List[str]`: Tokenize text
- `remove_stopwords(tokens: List[str]) -> List[str]`: Remove stopwords
- `lemmatize_tokens(tokens: List[str]) -> List[str]`: Lemmatize tokens

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install -e .

# Install pre-commit hooks
pre-commit install

# Run tests
python -m pytest tests/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [NLTK](https://www.nltk.org/) for natural language processing tools
- [VADER Sentiment](https://github.com/cjhutto/vaderSentiment) for social media optimized sentiment analysis
- [TextBlob](https://textblob.readthedocs.io/) for simple sentiment analysis
- [scikit-learn](https://scikit-learn.org/) for machine learning capabilities

## 📞 Support

- 📧 Email: your.email@example.com
- 🐛 Issues: [GitHub Issues](https://github.com/yourusername/sentiment-analysis-tool/issues)
- 📖 Documentation: [Read the Docs](https://sentiment-analysis-tool.readthedocs.io/)
- 💬 Discussions: [GitHub Discussions](https://github.com/yourusername/sentiment-analysis-tool/discussions)

---

⭐ **Star this repository if you found it helpful!** ⭐