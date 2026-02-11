import joblib
import re

# Load the saved model
model = joblib.load("sms_phishing_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def preprocess_text(text):
    """Clean and normalize text"""
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Replace URLs with special token
    text = re.sub(r'http\S+|www\.\S+', ' URL ', text)
    
    # Replace phone numbers
    text = re.sub(r'\b\d{10,11}\b', ' PHONE ', text)
    
    # Replace email addresses
    text = re.sub(r'\S+@\S+', ' EMAIL ', text)
    
    # Replace money mentions
    text = re.sub(r'[$₦£€]\d+|\d+\s*(naira|dollars|pounds)', ' MONEY ', text)
    
    return text

def predict_sms_enhanced(message):
    """Enhanced prediction with confidence score"""
    # Preprocess the message
    message_clean = preprocess_text(message)
    
    # Convert text to numerical form
    message_vector = vectorizer.transform([message_clean])
    
    # Predict
    prediction = model.predict(message_vector)[0]
    
    # Get confidence score
    if hasattr(model, 'decision_function'):
        decision_score = model.decision_function(message_vector)[0]
        confidence = min(99, abs(decision_score) * 10 + 60)
    else:
        confidence = 75  # Default confidence
    
    # Additional rule-based check for common phishing patterns
    phishing_keywords = ['pin', 'password', 'bvn', 'account number', 'atm', 
                        'verify', 'confirm', 'click here', 'winner', 'won',
                        'claim', 'urgent', 'expire', 'suspended']
    
    keyword_count = sum(1 for keyword in phishing_keywords if keyword in message.lower())
    
    # Adjust prediction based on keywords
    if keyword_count >= 3 and prediction == 0:
        print("⚠️  Warning: Multiple suspicious keywords detected!")
        prediction = 1  # Override to spam
    
    result = {
        'prediction': prediction,
        'label': "🚨 Phishing / Spam SMS" if prediction == 1 else "✅ Legitimate SMS",
        'confidence': f"{confidence:.1f}%",
        'keyword_count': keyword_count,
        'processed_message': message_clean
    }
    
    return result

# Test with example SMS
if __name__ == "__main__":
    print("=" * 60)
    print("ENHANCED SMS PHISHING DETECTOR")
    print("=" * 60)
    print("\nTest Cases:")
    print("-" * 60)
    
    # Predefined test cases
    test_messages = [
        "Hey! Are we still on for dinner tonight?",
        "URGENT: Your account will be suspended. Verify here: bit.ly/abc123",
        "Congratulations! You won N500,000. Send BVN to claim prize.",
        "Your delivery is scheduled for tomorrow 2PM",
        "Please confirm your ATM PIN by replying to this message",
        "Mom: Don't forget to buy milk on your way home"
    ]
    
    for msg in test_messages:
        print(f"\nMessage: {msg}")
        result = predict_sms_enhanced(msg)
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence']}")
        if result['keyword_count'] > 0:
            print(f"Suspicious keywords found: {result['keyword_count']}")
        print("-" * 60)
    
    # Interactive mode
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE (type 'quit' to exit)")
    print("=" * 60)
    
    while True:
        test_sms = input("\nEnter an SMS message: ").strip()
        
        if test_sms.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break
        
        if not test_sms:
            print("Please enter a message.")
            continue
        
        result = predict_sms_enhanced(test_sms)
        
        print("\n" + "=" * 60)
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence']}")
        
        if result['keyword_count'] > 0:
            print(f"⚠️  Suspicious keywords detected: {result['keyword_count']}")
        
        if result['keyword_count'] >= 2:
            print("\n🔍 Analysis: This message contains multiple phishing indicators:")
            print("   - Urgency language")
            print("   - Request for sensitive information")
            print("   - Suspicious links or promises")
        
        print("=" * 60)