# Social Media Sentiment Analysis

A Python command-line tool that labels short social media posts as positive, negative or neutral. It can run two ready-made models (VADER and TextBlob), compare them side by side, or train a custom model on your own labelled data.

**Stack:** Python, NLTK, VADER, TextBlob, scikit-learn, pandas, Matplotlib, Seaborn, Plotly

## What it does

- Cleans social media text: URLs, mentions, hashtags, stop words and lemmatization
- Analyses a single sentence or a whole CSV file
- Compares VADER and TextBlob on the same texts
- Trains a custom classifier using TF-IDF features (Naive Bayes, Logistic Regression or Random Forest)
- Exports results as CSV, JSON or Excel, with optional charts and word clouds

## Setup

Use Python 3.9 to 3.11, which the pinned package versions support.

```bash
git clone https://github.com/mohitBugalia21/Sentiment_Analysis.git
cd Sentiment_Analysis
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# One sentence
python main.py --text "I love this product!"

# A CSV file with a "text" column
python main.py --file data/sample_data.csv --output results.csv

# Compare VADER and TextBlob
python main.py --file data/sample_data.csv --compare --output comparison.csv

# Train a custom model on labelled data
python main.py --train --train-file data/sample_data.csv --label-column label
```

Example output:

```text
Text: I love this product!
Sentiment: positive
Confidence: 0.6696
Model: vader
```

## Results on the sample data

| Model | Correct labels |
|---|---|
| VADER | 22 of 30 |
| TextBlob | 24 of 30 |

The bundled sample has only 30 short texts, so treat this as a quick check and not a benchmark.

## Project structure

| Path | Purpose |
|---|---|
| `main.py` | Command-line interface |
| `src/preprocessor.py` | Text cleaning and tokenization |
| `src/sentiment_analyzer.py` | VADER, TextBlob and custom models |
| `src/utils.py` | Charts, word clouds and file handling |
| `config/config.py` | Thresholds, paths and defaults |
| `data/sample_data.csv` | 30 labelled sample texts |
| `data/trained_models/tests/` | Unit tests |
| `data/trained_models/notebooks/` | Demo notebook |

## Tests

```bash
python -m unittest data/trained_models/tests/test_sentiment_analyzer.py
```

## Limitations

- VADER and TextBlob are built for English and often miss sarcasm.
- The sample data is too small to train a reliable custom model; use your own larger dataset.

## Author

Mohit Bugalia
