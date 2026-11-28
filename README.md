# Product Review Sentiment Analysis

A machine learning application that classifies product reviews as **Positive** or **Negative** using Python and Scikit-learn.

## Key Features
- **Text Preprocessing:** Lowercasing, punctuation removal, and whitespace cleaning.
- **Feature Extraction:** Converts cleaned review text into numerical features using TF-IDF (`TfidfVectorizer`).
- **Model Training:** Splits data into train/test sets and trains a Logistic Regression classifier.
- **Evaluation:** Evaluates model performance using Accuracy and F1-score.
- **Inference:** Predicts sentiment on new, unseen product reviews.

## Tech Stack
- Python
- VS Code
- Pandas & NumPy
- Scikit-learn

## How to Run
1. Clone this repository:
   ```bash
   git clone [https://github.com/zoya0312-bot/product-review-sentiment.git](https://github.com/zoya0312-bot/product-review-sentiment.git)
   cd product-review-sentiment
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the script:
   ```bash
   python "sentiment analysis.py"
   ```
