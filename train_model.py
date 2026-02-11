import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = pd.read_csv("nigerian_sms.csv")

# 2. Separate text and labels
X = data["Message"]
y = data["Spam"]  # 1 for spam, 0 for legitimate

# 3. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Convert text into numerical features using TF-IDF
vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train the SVM model
model = LinearSVC(random_state=42, max_iter=2000)
model.fit(X_train_vec, y_train)

# 6. Evaluate the model
predictions = model.predict(X_test_vec)

print("Model Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=['Legitimate', 'Spam']))

# 7. Save the trained model and vectorizer
joblib.dump(model, "sms_phishing_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully.")