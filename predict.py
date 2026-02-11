import joblib

# Load the saved model
with open("sms_phishing_model.pkl", "rb") as model_file:
    model = joblib.load(model_file)

# Load the saved vectorizer
with open("tfidf_vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = joblib.load(vectorizer_file)

def predict_sms(message):
    # Convert text to numerical form
    message_vector = vectorizer.transform([message])

    # Predict
    prediction = model.predict(message_vector)[0]

    if prediction == 1:
        return " Phishing / Spam SMS"
    else:
        return " Legitimate SMS"

# Test with example SMS
if __name__ == "__main__":
    test_sms = input("Enter an SMS message: ")
    result = predict_sms(test_sms)
    print("Prediction:", result)
