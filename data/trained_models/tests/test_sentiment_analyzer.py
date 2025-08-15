"""
Unit tests for sentiment analysis tool
"""
import unittest
import sys
import os
import pandas as pd

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.sentiment_analyzer import SentimentAnalyzer
from src.preprocessor import TextPreprocessor
from src.utils import DataHandler, SentimentVisualizer
from config.config import Config


class TestTextPreprocessor(unittest.TestCase):
    """Test cases for TextPreprocessor class"""
    
    def setUp(self):
        """Set up test cases"""
        self.preprocessor = TextPreprocessor()
    
    def test_clean_text(self):
        """Test text cleaning functionality"""
        text = "Check out this link: https://example.com @user #hashtag!!!"
        cleaned = self.preprocessor.clean_text(text)
        
        # Should remove URL, mention, and clean hashtag
        self.assertNotIn("https://example.com", cleaned)
        self.assertNotIn("@user", cleaned)
        self.assertIn("hashtag", cleaned)  # hashtag text should remain
    
    def test_tokenize(self):
        """Test tokenization"""
        text = "This is a test sentence!"
        tokens = self.preprocessor.tokenize(text, social_media=False)
        
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        self.assertIn("test", tokens)
    
    def test_remove_stopwords(self):
        """Test stopword removal"""
        tokens = ["this", "is", "a", "great", "product"]
        filtered = self.preprocessor.remove_stopwords(tokens)
        
        # Common stopwords should be removed
        self.assertNotIn("this", filtered)
        self.assertNotIn("is", filtered)
        self.assertNotIn("a", filtered)
        # Content words should remain
        self.assertIn("great", filtered)
        self.assertIn("product", filtered)
    
    def test_lemmatize_tokens(self):
        """Test lemmatization"""
        tokens = ["running", "ran", "better", "cats"]
        lemmatized = self.preprocessor.lemmatize_tokens(tokens)
        
        self.assertIsInstance(lemmatized, list)
        self.assertEqual(len(lemmatized), len(tokens))
    
    def test_preprocess_text(self):
        """Test complete preprocessing pipeline"""
        text = "I'm LOVING this amazing product!!! 😊 https://example.com"
        processed = self.preprocessor.preprocess_text(text)
        
        self.assertIsInstance(processed, str)
        self.assertNotIn("https://example.com", processed)


class TestSentimentAnalyzer(unittest.TestCase):
    """Test cases for SentimentAnalyzer class"""
    
    def setUp(self):
        """Set up test cases"""
        self.analyzer = SentimentAnalyzer(model_type='vader')
    
    def test_analyze_with_vader(self):
        """Test VADER sentiment analysis"""
        positive_text = "I love this product! It's amazing!"
        negative_text = "I hate this product! It's terrible!"
        neutral_text = "This is a product."
        
        pos_result = self.analyzer.analyze_with_vader(positive_text)
        neg_result = self.analyzer.analyze_with_vader(negative_text)
        neu_result = self.analyzer.analyze_with_vader(neutral_text)
        
        self.assertEqual(pos_result['sentiment'], 'positive')
        self.assertEqual(neg_result['sentiment'], 'negative')
        self.assertIn(neu_result['sentiment'], ['neutral', 'positive'])  # neutral text might be slightly positive
        
        # Check that confidence scores are present
        self.assertIn('confidence', pos_result)
        self.assertIn('confidence', neg_result)
        self.assertIn('confidence', neu_result)
    
    def test_analyze_with_textblob(self):
        """Test TextBlob sentiment analysis"""
        positive_text = "I love this product! It's amazing!"
        negative_text = "I hate this product! It's terrible!"
        
        pos_result = self.analyzer.analyze_with_textblob(positive_text)
        neg_result = self.analyzer.analyze_with_textblob(negative_text)
        
        self.assertIn('sentiment', pos_result)
        self.assertIn('confidence', pos_result)
        self.assertIn('polarity', pos_result)
        self.assertIn('subjectivity', pos_result)
    
    def test_analyze_text(self):
        """Test main analyze_text method"""
        text = "This is a great product!"
        result = self.analyzer.analyze_text(text)
        
        self.assertIn('sentiment', result)
        self.assertIn('confidence', result)
        self.assertIn('text', result)
        self.assertIn('model', result)
        self.assertEqual(result['text'], text)
        self.assertEqual(result['model'], 'vader')
    
    def test_analyze_batch(self):
        """Test batch analysis"""
        texts = [
            "I love this!",
            "I hate this!",
            "This is okay."
        ]
        
        results = self.analyzer.analyze_batch(texts, show_progress=False)
        
        self.assertEqual(len(results), len(texts))
        for result in results:
            self.assertIn('sentiment', result)
            self.assertIn('confidence', result)
    
    def test_empty_text_handling(self):
        """Test handling of empty or invalid text"""
        empty_result = self.analyzer.analyze_text("")
        none_result = self.analyzer.analyze_text(None)
        
        self.assertEqual(empty_result['sentiment'], 'neutral')
        self.assertEqual(none_result['sentiment'], 'neutral')
    
    def test_get_sentiment_distribution(self):
        """Test sentiment distribution calculation"""
        results = [
            {'sentiment': 'positive', 'confidence': 0.8},
            {'sentiment': 'negative', 'confidence': 0.7},
            {'sentiment': 'positive', 'confidence': 0.9},
            {'sentiment': 'neutral', 'confidence': 0.3}
        ]
        
        distribution = self.analyzer.get_sentiment_distribution(results)
        
        self.assertEqual(distribution['positive'], 2)
        self.assertEqual(distribution['negative'], 1)
        self.assertEqual(distribution['neutral'], 1)


class TestDataHandler(unittest.TestCase):
    """Test cases for DataHandler class"""
    
    def setUp(self):
        """Set up test cases"""
        # Create a temporary CSV file for testing
        self.test_data = pd.DataFrame({
            'text': ['I love this!', 'I hate this!', 'This is okay.'],
            'label': ['positive', 'negative', 'neutral']
        })
        self.test_file = 'test_temp.csv'
        self.test_data.to_csv(self.test_file, index=False)
    
    def tearDown(self):
        """Clean up test files"""
        if os.path.exists(self.test_file):
            os.remove(self.test_file)
        
        # Clean up any output files created during testing
        for ext in ['.csv', '.json', '.xlsx']:
            if os.path.exists(f'test_output{ext}'):
                os.remove(f'test_output{ext}')
    
    def test_load_csv(self):
        """Test CSV loading"""
        df = DataHandler.load_csv(self.test_file, 'text')
        
        self.assertEqual(len(df), 3)
        self.assertIn('text', df.columns)
        self.assertIn('label', df.columns)
    
    def test_save_results_csv(self):
        """Test saving results to CSV"""
        results = [
            {'text': 'Test text', 'sentiment': 'positive', 'confidence': 0.8},
            {'text': 'Another test', 'sentiment': 'negative', 'confidence': 0.7}
        ]
        
        output_file = 'test_output.csv'
        DataHandler.save_results(results, output_file, 'csv')
        
        self.assertTrue(os.path.exists(output_file))
        
        # Verify content
        df = pd.read_csv(output_file)
        self.assertEqual(len(df), 2)
        self.assertIn('text', df.columns)
        self.assertIn('sentiment', df.columns)
    
    def test_save_results_json(self):
        """Test saving results to JSON"""
        results = [
            {'text': 'Test text', 'sentiment': 'positive', 'confidence': 0.8}
        ]
        
        output_file = 'test_output.json'
        DataHandler.save_results(results, output_file, 'json')
        
        self.assertTrue(os.path.exists(output_file))
    
    def test_create_sample_data(self):
        """Test sample data creation"""
        output_file = 'test_sample.csv'
        DataHandler.create_sample_data(output_file, 10)
        
        self.assertTrue(os.path.exists(output_file))
        
        # Verify content
        df = pd.read_csv(output_file)
        self.assertEqual(len(df), 10)
        self.assertIn('text', df.columns)
        self.assertIn('source', df.columns)
        
        # Clean up
        os.remove(output_file)


class TestConfig(unittest.TestCase):
    """Test cases for Config class"""
    
    def test_config_initialization(self):
        """Test config initialization"""
        config = Config()
        
        self.assertIsInstance(config.DATA_DIR, str)
        self.assertIsInstance(config.DEFAULT_MODEL, str)
        self.assertIn(config.DEFAULT_MODEL, ['vader', 'textblob', 'ml'])
        self.assertIsInstance(config.REMOVE_STOPWORDS, bool)
        self.assertIsInstance(config.PERFORM_LEMMATIZATION, bool)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete sentiment analysis pipeline"""
    
    def setUp(self):
        """Set up integration tests"""
        self.analyzer = SentimentAnalyzer(model_type='vader')
        self.visualizer = SentimentVisualizer()
    
    def test_complete_pipeline(self):
        """Test complete analysis pipeline"""
        texts = [
            "I absolutely love this amazing product! Best purchase ever!",
            "This is the worst thing I've ever bought. Terrible quality!",
            "The product is okay. Nothing special but does the job.",
            "Meh, it's average I suppose.",
            "Fantastic customer service! Highly recommend!"
        ]
        
        # Analyze texts
        results = self.analyzer.analyze_batch(texts, show_progress=False)
        
        # Verify results
        self.assertEqual(len(results), len(texts))
        
        for result in results:
            self.assertIn('sentiment', result)
            self.assertIn('confidence', result)
            self.assertIn('text', result)
            self.assertIn('model', result)
            self.assertIn(result['sentiment'], ['positive', 'negative', 'neutral'])
            self.assertGreaterEqual(result['confidence'], 0)
            self.assertLessEqual(result['confidence'], 1)
        
        # Test sentiment distribution
        distribution = self.analyzer.get_sentiment_distribution(results)
        self.assertIsInstance(distribution, dict)
        self.assertIn('positive', distribution)
        self.assertIn('negative', distribution)
        self.assertIn('neutral', distribution)
        
        # Verify total count
        total_count = sum(distribution.values())
        self.assertEqual(total_count, len(texts))
    
    def test_model_comparison(self):
        """Test model comparison functionality"""
        texts = [
            "I love this product!",
            "This is terrible!",
            "It's okay I guess."
        ]
        
        comparison_df = self.analyzer.compare_models(texts)
        
        self.assertIsInstance(comparison_df, pd.DataFrame)
        self.assertEqual(len(comparison_df), len(texts))
        self.assertIn('vader_sentiment', comparison_df.columns)
        self.assertIn('textblob_sentiment', comparison_df.columns)
        self.assertIn('vader_confidence', comparison_df.columns)
        self.assertIn('textblob_confidence', comparison_df.columns)
    
    def test_dataframe_analysis(self):
        """Test DataFrame analysis"""
        df = pd.DataFrame({
            'text': [
                "Great product!",
                "Poor quality.",
                "Average item."
            ],
            'id': [1, 2, 3]
        })
        
        result_df = self.analyzer.analyze_dataframe(df, 'text')
        
        self.assertEqual(len(result_df), len(df))
        self.assertIn('sentiment', result_df.columns)
        self.assertIn('confidence', result_df.columns)
        self.assertIn('model_used', result_df.columns)
        
        # Original columns should still exist
        self.assertIn('text', result_df.columns)
        self.assertIn('id', result_df.columns)


if __name__ == '__main__':
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_suite.addTest(unittest.makeSuite(TestTextPreprocessor))
    test_suite.addTest(unittest.makeSuite(TestSentimentAnalyzer))
    test_suite.addTest(unittest.makeSuite(TestDataHandler))
    test_suite.addTest(unittest.makeSuite(TestConfig))
    test_suite.addTest(unittest.makeSuite(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    if result.wasSuccessful():
        print(f"\n✅ All {result.testsRun} tests passed!")
    else:
        print(f"\n❌ {len(result.failures + result.errors)} test(s) failed out of {result.testsRun}")