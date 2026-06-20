import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

st.title("📰 Fake News Detector")

text = st.text_area(
    "Paste News Headline or Article"
)

if st.button("Predict"):

    response = requests.post(
        "http://127.0.0.1:5000/predict",
        json={"text": text}
    )

    result = response.json()

    prediction = result["prediction"]
    confidence = result["confidence"]

    if prediction == "REAL":

        st.success(
            f"Prediction: {prediction}"
        )

    else:

        st.error(
            f"Prediction: {prediction}"
        )

    st.write(
        f"Confidence: {confidence}%"
    )

    st.progress(
        int(confidence)
    )

st.divider()

st.subheader(
    "Historical Scan Analytics"
)

stats = requests.get(
    "http://127.0.0.1:5000/stats"
).json()

if len(stats) > 0:

    df = pd.DataFrame(
        stats,
        columns=["Prediction","Count"]
    )

    fig, ax = plt.subplots()

    ax.pie(
        df["Count"],
        labels=df["Prediction"],
        autopct="%1.1f%%"
    )

    st.pyplot(fig)