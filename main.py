#!/usr/bin/env python3
"""
Main script for sentiment analysis tool
"""
import argparse
import sys
import os
import pandas as pd
from typing import List

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.sentiment_analyzer import SentimentAnalyzer
from src.utils import SentimentVisualizer, DataHandler
from config.config import Config


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Social Media Sentiment Analysis Tool')
    
    # Input options
    parser.add_argument('--text', type=str, help='Single text to analyze')
    parser.add_argument('--file', type=str, help='CSV file with texts to analyze')
    parser.add_argument('--text-column', type=str, default='text', 
                       help='Name of text column in CSV file')
    
    # Model options
    parser.add_argument('--model', type=str, choices=['vader', 'textblob', 'ml'], 
                       default='vader', help='Model to use for analysis')
    
    # Output options
    parser.add_argument('--output', type=str, help='Output file path')
    parser.add_argument('--format', type=str, choices=['csv', 'json', 'excel'], 
                       default='csv', help='Output format')
    
    # Visualization options
    parser.add_argument('--visualize', action='store_true', 
                       help='Create sentiment visualization')
    parser.add_argument('--wordcloud', action='store_true', 
                       help='Create word cloud')
    
    # Training options
    parser.add_argument('--train', action='store_true', 
                       help='Train ML model')
    parser.add_argument('--train-file', type=str, 
                       help='CSV file with training data')
    parser.add_argument('--label-column', type=str, default='label', 
                       help='Name of label column for training')
    
    # Comparison options
    parser.add_argument('--compare', action='store_true', 
                       help='Compare different models')
    
    # Demo options
    parser.add_argument('--demo', action='store_true', 
                       help='Run demo with sample data')
    
    args = parser.parse_args()
    
    # Initialize components
    config = Config()
    analyzer = SentimentAnalyzer(config, model_type=args.model)
    visualizer = SentimentVisualizer(config)
    
    # Handle demo mode
    if args.demo:
        run_demo(analyzer, visualizer, config)
        return
    
    # Handle training mode
    if args.train:
        if not args.train_file:
            print("Error: --train-file required for training mode")
            return
        
        train_model(analyzer, args.train_file, args.text_column, args.label_column)
        return
    
    # Handle single text analysis
    if args.text:
        result = analyze_single_text(analyzer, args.text)
        print_result(result)
        
        if args.output:
            DataHandler.save_results([result], args.output, args.format)
            print(f"Result saved to {args.output}")
    
    # Handle file analysis
    elif args.file:
        results = analyze_file(analyzer, args.file, args.text_column, args.compare)
        
        print(f"\nAnalyzed {len(results)} texts")
        print_summary(results)
        
        if args.output:
            if args.compare and isinstance(results, pd.DataFrame):
                if args.format == 'csv':
                    results.to_csv(args.output, index=False)
                elif args.format == 'excel':
                    results.to_excel(args.output, index=False)
                else:
                    results.to_json(args.output, orient='records', indent=2)
            else:
                DataHandler.save_results(results, args.output, args.format)
            print(f"Results saved to {args.output}")
        
        # Create visualizations
        if args.visualize:
            if isinstance(results, list):
                visualizer.plot_sentiment_distribution(results)
                visualizer.plot_confidence_distribution(results)
            
        if args.wordcloud and isinstance(results, list):
            texts = [r['text'] for r in results]
            visualizer.create_word_cloud(texts)
        
        if args.compare and isinstance(results, pd.DataFrame):
            visualizer.plot_model_comparison(results)
    
    else:
        # Interactive mode
        run_interactive_mode(analyzer)


def analyze_single_text(analyzer: SentimentAnalyzer, text: str) -> dict:
    """Analyze a single text"""
    return analyzer.analyze_text(text)


def analyze_file(analyzer: SentimentAnalyzer, file_path: str, 
                text_column: str, compare: bool = False):
    """Analyze texts from a file"""
    try:
        df = DataHandler.load_csv(file_path, text_column)
        
        if compare:
            return analyzer.compare_models(df[text_column].tolist())
        else:
            return analyzer.analyze_batch(df[text_column].tolist())
            
    except Exception as e:
        print(f"Error analyzing file: {e}")
        return []


def train_model(analyzer: SentimentAnalyzer, train_file: str, 
               text_column: str, label_column: str):
    """Train an ML model"""
    try:
        df = DataHandler.load_csv(train_file, text_column)
        
        if label_column not in df.columns:
            print(f"Error: Label column '{label_column}' not found")
            return
        
        texts = df[text_column].tolist()
        labels = df[label_column].tolist()
        
        print(f"Training model with {len(texts)} samples...")
        metrics = analyzer.train_ml_model(texts, labels)
        
        print("\nTraining Results:")
        print(f"Training Accuracy: {metrics['train_accuracy']:.4f}")
        print(f"Test Accuracy: {metrics['test_accuracy']:.4f}")
        print(f"Cross-validation: {metrics['cv_mean']:.4f} (+/- {metrics['cv_std']*2:.4f})")
        print("\nClassification Report:")
        print(metrics['classification_report'])
        
    except Exception as e:
        print(f"Error training model: {e}")


def print_result(result: dict):
    """Print a single analysis result"""
    print(f"\nText: {result['text']}")
    print(f"Sentiment: {result['sentiment']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Model: {result['model']}")


def print_summary(results):
    """Print summary of analysis results"""
    if isinstance(results, list):
        from collections import Counter
        sentiments = [r['sentiment'] for r in results]
        distribution = Counter(sentiments)
        
        print("\nSentiment Distribution:")
        for sentiment, count in distribution.items():
            percentage = (count / len(results)) * 100
            print(f"  {sentiment.capitalize()}: {count} ({percentage:.1f}%)")
        
        avg_confidence = sum(r['confidence'] for r in results) / len(results)
        print(f"\nAverage Confidence: {avg_confidence:.4f}")


def run_interactive_mode(analyzer: SentimentAnalyzer):
    """Run in interactive mode"""
    print("🔍 Sentiment Analysis Tool - Interactive Mode")
    print("Type 'quit' to exit, 'help' for commands")
    
    while True:
        try:
            user_input = input("\nEnter text to analyze: ").strip()
            
            if user_input.lower() == 'quit':
                print("Goodbye!")
                break
            elif user_input.lower() == 'help':
                print_help()
                continue
            elif not user_input:
                continue
            
            result = analyzer.analyze_text(user_input)
            print_result(result)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def run_demo(analyzer: SentimentAnalyzer, visualizer: SentimentVisualizer, 
            config: Config):
    """Run demonstration with sample data"""
    print("🚀 Running Sentiment Analysis Demo")
    
    # Create sample data if it doesn't exist
    if not os.path.exists(config.SAMPLE_DATA_PATH):
        print("Creating sample data...")
        DataHandler.create_sample_data(config.SAMPLE_DATA_PATH, 50)
    
    # Load and analyze sample data
    df = DataHandler.load_csv(config.SAMPLE_DATA_PATH)
    print(f"Loaded {len(df)} sample texts")
    
    # Analyze with current model
    print(f"Analyzing with {analyzer.model_type} model...")
    results = analyzer.analyze_batch(df['text'].tolist())
    
    print_summary(results)
    
    # Create visualizations
    print("\nCreating visualizations...")
    visualizer.plot_sentiment_distribution(results)
    visualizer.plot_confidence_distribution(results)
    
    # Create word cloud
    texts = [r['text'] for r in results]
    visualizer.create_word_cloud(texts)
    
    # Compare models if possible
    print("\nComparing models...")
    comparison_df = analyzer.compare_models(df['text'].tolist()[:10])  # Use subset for speed
    visualizer.plot_model_comparison(comparison_df)
    
    print("\nDemo completed! 🎉")


def print_help():
    """Print help information"""
    help_text = """
Available commands:
- Enter any text to analyze its sentiment
- 'quit' or Ctrl+C to exit
- 'help' to show this message

Examples:
- "I love this product!"
- "This is terrible service"
- "It's okay, nothing special"
    """
    print(help_text)


if __name__ == "__main__":
    main()