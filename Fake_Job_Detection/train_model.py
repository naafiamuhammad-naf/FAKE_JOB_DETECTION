import kagglehub
import pandas as pd
import os

# Download dataset
path = kagglehub.dataset_download("shivamb/real-or-fake-fake-jobposting-prediction")

print("Dataset downloaded at:", path)

# Find the CSV file
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]

# Read dataset
df = pd.read_csv(os.path.join(path, csv_file))

# Display first 5 rows
print(df.head())
print(df.tail())
print(df["fraudulent"].value_counts())
df.columns

import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Fill missing values
df = df.fillna("")


# Combine text columns
df["text"] = (
    df["title"] + " " +
    df["company_profile"] + " " +
    df["description"] + " " +
    df["requirements"] + " " +
    df["benefits"]
)


# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub("[^a-zA-Z]", " ", text)
    return text


df["text"] = df["text"].apply(clean_text)


# Input and target
X = df["text"]
y = df["fraudulent"]


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# TF-IDF conversion
vectorizer = TfidfVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)


# Logistic Regression model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)


# Train
model.fit(X_train, y_train)


# Prediction
y_pred = model.predict(X_test)


# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# Save files
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model saved successfully!")