import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

# 1. Load dataset
data = {
    "review": [
        "Absolutely love this product! Works like a charm and arrived on time.",
        "Terrible quality. It broke within two days of using it.",
        "Great value for money. Highly recommend to everyone.",
        "Worst purchase ever. Completely useless and a waste of money.",
        "The build quality is solid and the battery lasts all day.",
        "Very disappointed. The item looks nothing like the pictures.",
        "Exceeded my expectations! Super easy to set up and use.",
        "Poor customer service and a defective product. Never buying again.",
        "Decent performance and sleek design. Happy with the purchase.",
        "Stopped working after a week. Do not buy this.",
        "Amazing sound quality and very comfortable to wear.",
        "Cheap plastic feel and the buttons are already stuck.",
        "Fast delivery and excellent packaging. Product works great.",
        "Not worth the price at all. Returning it immediately.",
        "Five stars! Does exactly what it promises.",
        "Total scam. The product doesn't even turn on.",
        "Really impressed with the durability and finish.",
        "Horrible experience. Missing parts right out of the box.",
        "Best budget option in the market right now.",
        "Overheats very quickly and feels unsafe to use."
    ],
    "sentiment": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    # 1 = Positive, 0 = Negative
}

df = pd.DataFrame(data)

# 2. Clean review text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)  # Remove punctuation and numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["cleaned_review"] = df["review"].apply(clean_text)

# 3. Split into train and test data
X_train, X_test, y_train, y_test = train_test_split(
    df["cleaned_review"],
    df["sentiment"],
    test_size=0.25,
    random_state=42,
    stratify=df["sentiment"]
)

# 4. Convert text to numerical features (TF-IDF)
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5. Train classification model
model = LogisticRegression(random_state=42)
model.fit(X_train_tfidf, y_train)

# 6. Evaluate with Accuracy and F1-score
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print(f"F1-Score: {f1:.2f}\n")
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

# 7. Predict sentiment on new reviews
def predict_sentiment(new_reviews):
    cleaned = [clean_text(r) for r in new_reviews]
    features = vectorizer.transform(cleaned)
    predictions = model.predict(features)
    for review, pred in zip(new_reviews, predictions):
        label = "Positive" if pred == 1 else "Negative"
        print(f"Review: \"{review}\" --> Sentiment: {label}")

sample_new_reviews = [
    "This headphone has great sound and solid battery life!",
    "Complete waste of money, it broke on the first day."
]

print("--- Predictions on New Reviews ---")
predict_sentiment(sample_new_reviews)