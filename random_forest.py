import pandas as pd
import joblib
import re
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("Random Forest SMS Phishing Model Training")
print("=" * 60)

#  PATH TO DATASET (CSV FILE)
data_path = r"C:\Users\HP\Desktop\.vscode\myproject\ml\nigerian_sms.csv"

if not os.path.exists(data_path):
    print(f"\nERROR: Dataset not found at '{data_path}'")
    exit(1)

# Load dataset
print("\n[1/5] Loading dataset...")
data = pd.read_csv(data_path)
print(f"✓ Loaded {len(data)} messages")
print(f"Columns: {list(data.columns)}")

#  Check required columns
required_columns = ['Message', 'Spam']
for col in required_columns:
    if col not in data.columns:
        print(f"ERROR: Missing column '{col}' in dataset")
        exit(1)

#  Preprocessing function
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\.\S+', ' URL ', text)
    text = re.sub(r'\b\d{10,11}\b', ' PHONE ', text)
    text = re.sub(r'\S+@\S+', ' EMAIL ', text)
    text = re.sub(r'\d+', ' NUMBER ', text)
    return text

print("\n[2/5] Preprocessing messages...")
data['Message_processed'] = data['Message'].apply(preprocess_text)

#  Split data
print("\n[3/5] Splitting data...")
X = data['Message_processed']
y = data['Spam']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

#  Vectorization (TF-IDF)
print("\n[4/5] Creating TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

#  Train Random Forest
print("\n[5/5] Training Random Forest model...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train_vec, y_train)

# Evaluation
print("\nMODEL PERFORMANCE")
print("=" * 60)

y_pred = rf_model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Legitimate", "Spam"]))

# Save model & vectorizer
output_dir = "backend/backend/ml_api/ml"
os.makedirs(output_dir, exist_ok=True) 

model_path = os.path.join(output_dir, "sms_phishing_model_rf.pkl")
vectorizer_path = os.path.join(output_dir, "tfidf_vectorizer_rf.pkl")

joblib.dump(rf_model, model_path)
joblib.dump(vectorizer, vectorizer_path)
print("\nModel saved at:", model_path)
print("Vectorizer saved at:", vectorizer_path)
print("\nTRAINING COMPLETE!")
