import joblib

model=joblib.load("model.pkl")
vectorizer=joblib.load("vectorizer.pkl")

text=input("Enter text to predict sentiment: ")
text_vector=vectorizer.transform([text])
prediction=model.predict(text_vector)
print(prediction[0])