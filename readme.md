# Telugu-English Code-Mixed Sentiment Analysis

## Overview

This project is a Machine Learning-based sentiment analysis application that classifies Telugu-English code-mixed text into three categories: Positive, Negative, and Neutral.

It focuses on analyzing text where Telugu and English words are mixed, including Telugu written using English characters (Romanized Telugu).

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NLP
- TF-IDF Vectorization
- Logistic Regression
- Joblib
- Streamlit

## Dataset Information

The model was trained using a dataset containing 19,868 text samples.

| Sentiment |    Samples |
| --------- | ---------: |
| Positive  |      7,929 |
| Negative  |      7,717 |
| Neutral   |      4,222 |
| Total     |     19,868 |


## Model Development

1. Prepared and cleaned the text data using Pandas.
2. Split the dataset into training and testing sets.
3. Converted text into numerical features using TF-IDF.
4. Trained a Logistic Regression classification model.
5. Evaluated the model using accuracy and a confusion matrix.
6. Saved the trained model and vectorizer using Joblib.
7. Developed an interactive Streamlit application for sentiment prediction.

## Model Performance

The baseline Logistic Regression model achieved **78.86% accuracy** on the test dataset.

## Project Structure

```text
telugu-english-code-mixed-sentiment-analysis/
│
├── app.py
├── train.py
├── predict.py
├── prepare.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd telugu-english-code-mixed-sentiment-analysis
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

## Future Enhancements

- Improve sentiment classification accuracy.
- Experiment with character-level TF-IDF features.
- Handle spelling variations in Romanized Telugu.
- Explore advanced NLP and deep learning models.
- Expand support for more code-mixed languages.


## Live Demo

Try the application here: [Telugu-English Sentiment Analysis](https://telugu-english-sentiment.streamlit.app/)