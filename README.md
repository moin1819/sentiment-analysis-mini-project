# Sentiment Analysis Mini Project

This is a beginner-friendly Machine Learning mini project for classifying text reviews as **Positive** or **Negative**.

## Project Overview

Sentiment analysis is used to understand whether a given sentence, review, or feedback expresses a positive or negative opinion. In this project, a machine learning model is trained on sample review data and then used to predict the sentiment of new text.

## Objective

To build a text classification model that can predict whether a review is positive or negative using Python and Machine Learning.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- TF-IDF Vectorization
- Logistic Regression

## Dataset

The dataset contains sample customer reviews with sentiment labels:

- `positive`
- `negative`

Dataset path:

```text
data/sentiment_dataset.csv
```

## Project Structure

```text
sentiment_analysis_mini_project/
│
├── data/
│   └── sentiment_dataset.csv
│
├── models/
│   └── sentiment_model.pkl
│
├── src/
│   ├── train_model.py
│   └── predict.py
│
├── Sentiment_Analysis_Mini_Project.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run the Project

### 1. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python src/train_model.py
```

### 3. Test Prediction

```bash
python src/predict.py
```

## Sample Output

```text
Review: The product quality is excellent and I loved it
Predicted Sentiment: positive
```

## Machine Learning Steps

1. Import required libraries
2. Load the dataset
3. Check dataset information
4. Split data into training and testing sets
5. Convert text into numerical features using TF-IDF
6. Train Logistic Regression model
7. Evaluate model accuracy
8. Save the trained model
9. Predict sentiment for new reviews

## Result

The model classifies text reviews into positive and negative sentiment categories. This project shows how Machine Learning can be used for Natural Language Processing tasks.

## Future Improvements

- Use a larger real-world dataset
- Add neutral sentiment class
- Improve preprocessing using stopword removal and stemming
- Build a web app using Streamlit or Flask

## Author

Your Name  
B.Tech 2nd Year  
Data Analytics Internship Mini Project
