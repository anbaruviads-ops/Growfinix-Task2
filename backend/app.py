from flask import Flask, request, jsonify

from predict import predict_news

from database import (
    init_db,
    save_prediction,
    get_stats
)

app = Flask(__name__)

init_db()

@app.route("/")

def home():

    return jsonify({
        "message":"Fake News Detector API"
    })

@app.route("/predict", methods=["POST"])

def predict():

    data = request.json

    text = data["text"]

    prediction, confidence = predict_news(text)

    save_prediction(
        text,
        prediction,
        confidence
    )

    return jsonify({
        "prediction": prediction,
        "confidence": confidence
    })

@app.route("/stats")

def stats():

    return jsonify(get_stats())

if __name__ == "__main__":

    app.run(debug=True)