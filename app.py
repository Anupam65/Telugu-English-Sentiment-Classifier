import joblib
import streamlit as st

model=joblib.load("model.pkl")
vectorizer=joblib.load("vectorizer.pkl")

st.title("Telugu English Sentiment Analysis")
st.write("Enter mixed text to predict its sentiment.")

text=st.text_area("Enter your text")

if st.button("predict sentiment"):
    if text.strip():
        vector=vectorizer.transform([text])
        prediction=model.predict(vector)[0]
        if prediction=="positive":
            st.success(f"prediction:{prediction.capitalize()}")
        elif prediction=="negitive":
            st.error(f"prediction:{prediction.capitalize()}")
        else:
            st.warning(f"prediction:{prediction.capitalize()}")
    else:
        st.warning("please enter some text")