# Fake News Detector

## Features

✔ Fake News Detection

✔ BERT Classification

✔ Tokenization

✔ Stopword Removal

✔ Lemmatization

✔ Confidence Score

✔ Historical Analytics Pie Chart

✔ Flask API

✔ Streamlit Dashboard

## Dataset

This project uses the Fake News Detection dataset from Kaggle:

**Dataset:** https://www.kaggle.com/datasets/bhavikjikadara/fake-news-detection

### Dataset Setup

1. Download the dataset from Kaggle.
2. Rename or place the files as:

```text
data/
├── Fake.csv
└── True.csv
```

3. Ensure the files are available before training the model.
## Install

```bash
pip install -r requirements.txt
```

## Train Model

```bash
cd backend

python train.py
```

## Run Flask

```bash
python app.py
```

## Run Streamlit

```bash
cd frontend

streamlit run app.py
```
