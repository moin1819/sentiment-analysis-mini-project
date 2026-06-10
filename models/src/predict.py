import os
import joblib


def predict_sentiment(review):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "models", "sentiment_model.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError("Model file not found. Please run src/train_model.py first.")

    model = joblib.load(model_path)
    prediction = model.predict([review])[0]
    return prediction


if __name__ == "__main__":
    sample_reviews = [
        "The product quality is excellent and I loved it",
        "The app is very slow and not useful",
        "Customer support was quick and helpful",
        "The delivery was late and the package was damaged"
    ]

    for review in sample_reviews:
        sentiment = predict_sentiment(review)
        print("Review:", review)
        print("Predicted Sentiment:", sentiment)
        print("-" * 50)
