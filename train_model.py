import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

from data_preprocessing import load_data, clean_data

df = load_data("data/spam.csv")
df = clean_data(df)

X = df['message']
y = df['label']

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

pickle.dump(model, open("models/spam_model.pkl","wb"))
pickle.dump(vectorizer, open("models/vectorizer.pkl","wb"))