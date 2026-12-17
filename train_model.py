import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

print("Loading dataset...")
# Load the dataset
df = pd.read_csv("data/sms_spam.csv", encoding="latin-1")

# Keep only the two columns we need and rename them
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Convert labels to numbers: ham = 0, spam = 1
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

print(f"Total messages: {len(df)}")
print(df['label'].value_counts())

# Split into training and testing sets
X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nConverting text to numbers using TF-IDF...")
# TF-IDF Vectorizer
vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training Multinomial Naive Bayes model...")
# Train the model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

print("\nEvaluating model on test data...")
# Make predictions
y_pred = model.predict(X_test_tfidf)

# Show results
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Spam', 'Spam']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the model and vectorizer together
print("\nSaving model...")
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Training complete! Model and vectorizer saved.")