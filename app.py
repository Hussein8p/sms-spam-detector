import streamlit as st
import joblib
import hashlib
import matplotlib.pyplot as plt
import seaborn as sns

# Load the trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def get_sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()

# Page setup
st.set_page_config(page_title="SMS Spam Detector", page_icon="📱", layout="wide")
st.title("📱 SMS Spam Detection System")
st.write("Enter a text message below to check if it is spam or not.")

# Text input
user_input = st.text_area("Type your message here:", height=150)

# Predict button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        # Cryptographic part: Generate SHA-256 hash
        message_hash = get_sha256(user_input)
        
        # Normal ML prediction
        message_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(message_tfidf)[0]
        probability = model.predict_proba(message_tfidf)[0]
        
        # Show results
        if prediction == 1:
            st.error("🚨 This message is **SPAM**")
            st.write(f"Confidence: {probability[1]*100:.2f}%")
        else:
            st.success("✅ This message is **Not Spam**")
            st.write(f"Confidence: {probability[0]*100:.2f}%")
        
        # Show the cryptographic hash
        st.info(f"**SHA-256 Hash (Integrity Check):** `{message_hash}`")

st.markdown("---")

# Evaluation section
st.header("Model Performance")
st.write("These results were calculated on messages the model had never seen during training.")

col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", "97%")
col2.metric("Spam Precision", "0.98")
col3.metric("Spam Recall", "0.81")

st.subheader("Classification Report")
st.text("""
              precision    recall  f1-score   support

    Not Spam       0.97      1.00      0.98       966
        Spam       0.98      0.81      0.89       149

    accuracy                           0.97      1115
   macro avg       0.98      0.91      0.94      1115
weighted avg       0.97      0.97      0.97      1115
""")

st.subheader("Confusion Matrix")
st.write("Rows = Actual, Columns = Predicted")
cm = [[964, 2], [28, 121]]
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=["Not Spam", "Spam"], 
            yticklabels=["Not Spam", "Spam"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

st.caption("Model: Multinomial Naive Bayes + TF-IDF | Cryptography: SHA-256 Integrity Check | Dataset: SMS Spam Collection")