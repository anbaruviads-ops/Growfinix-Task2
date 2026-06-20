import torch
import torch.nn.functional as F

from transformers import (
    BertTokenizer,
    BertForSequenceClassification
)

from preprocess import clean_text

MODEL_PATH = "../model/fake_news_model"

print("Loading trained model...")

tokenizer = BertTokenizer.from_pretrained(
    MODEL_PATH
)

model = BertForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

print("Model loaded successfully!")

def predict_news(text):

    text = clean_text(text)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

    probabilities = F.softmax(
        outputs.logits,
        dim=1
    )

    fake_prob = probabilities[0][0].item()
    real_prob = probabilities[0][1].item()

    if real_prob > fake_prob:

        prediction = "REAL"
        confidence = round(real_prob * 100, 2)

    else:

        prediction = "FAKE"
        confidence = round(fake_prob * 100, 2)

    return prediction, confidence