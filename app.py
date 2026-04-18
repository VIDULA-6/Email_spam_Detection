import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("spam_classifier_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# App title
st.title("Email Spam Detection App")

st.write("Enter an email or SMS message to check if it is Spam or Ham.")

# Input text
message = st.text_area("Enter Message")

# Prediction button
if st.button("Predict"):

    if message.strip() != "":
        message_vector = vectorizer.transform([message])
        prediction = model.predict(message_vector)

        if prediction[0] == 1:
            st.error("🚨 Spam Message")
        else:
            st.success("✅ Ham Message (Not Spam)")
    else:
        st.warning("Please enter a message.")