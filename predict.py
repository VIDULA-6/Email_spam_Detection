import pickle

model = pickle.load(open("models/spam_model.pkl","rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl","rb"))

def predict_spam(message):

    message_vector = vectorizer.transform([message])
    prediction = model.predict(message_vector)

    if prediction == 1:
        return "Spam"
    else:
        return "Not Spam"