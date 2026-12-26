# app.py - the web page.  Run it:  streamlit run app.py

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hotel Review Analyser", page_icon="🏨")

# Words that tell us what a review is about
TOPICS = {
    "Cleanliness": ["dirty", "clean", "smell", "stain", "mold", "dust"],
    "Staff": ["staff", "reception", "service", "rude", "friendly", "helpful"],
    "Noise": ["noise", "noisy", "loud", "quiet"],
    "Food": ["breakfast", "food", "restaurant", "coffee"],
    "Price": ["price", "expensive", "overpriced", "cheap", "value"],
    "Room": ["bed", "bathroom", "shower", "air conditioning", "tiny"],
    "Location": ["location", "metro", "station", "far from", "close to"],
}


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


def explain(text):
    """Return the words that influenced the model most."""
    vectorizer, classifier = model[0], model[1]
    row = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    scores = [(names[i], v * classifier.coef_[0][i]) for i, v in zip(row.indices, row.data)]
    return sorted(scores, key=lambda s: abs(s[1]), reverse=True)[:6]


def find_topics(text):
    text = text.lower()
    return [topic for topic, words in TOPICS.items() if any(w in text for w in words)]


model = load_model()

st.title("🏨 Hotel Review Analyser")
st.write("A machine learning model that reads hotel reviews in English.")

tab_one, tab_compare = st.tabs(["Check one review", "Compare hotels"])

with tab_one:
    review = st.text_area("Paste a review", "The staff were lovely, but the room was dirty and noisy.")
    if st.button("Analyse"):
        if len(review.split()) < 3:
            st.warning("Please write at least three words.")
        else:
            label = model.predict([review])[0]
            confidence = model.predict_proba([review]).max()
            if label == "positive":
                st.success(f"😊 Positive ({confidence:.0%} sure)")
            else:
                st.error(f"😞 Negative ({confidence:.0%} sure)")
            st.write("**Topics:**", ", ".join(find_topics(review)) or "none found")
            st.write("**Words that mattered most:**")
            for word, score in explain(review):
                st.write(("🟢" if score > 0 else "🔴"), word)

with tab_compare:
    st.write("Upload a CSV file with two columns: **hotel** and **review**. "
             "Without a file, you see made-up example reviews.")
    file = st.file_uploader("CSV file", type="csv")
    df = pd.read_csv(file if file else "sample_reviews.csv")

    if not {"hotel", "review"}.issubset(df.columns):
        st.error("The file needs a 'hotel' column and a 'review' column.")
    else:
        df = df.dropna(subset=["hotel", "review"])
        df["result"] = model.predict(df["review"].astype(str))

        st.subheader("Positive reviews (%)")
        st.bar_chart((df["result"] == "positive").groupby(df["hotel"]).mean() * 100)

        st.subheader("Topics in negative reviews")
        bad = df[df["result"] == "negative"].copy()
        bad["topic"] = bad["review"].astype(str).apply(find_topics)
        bad = bad.explode("topic", ignore_index=True).dropna(subset=["topic"])
        if bad.empty:
            st.write("No complaints found.")
        else:
            st.dataframe(pd.crosstab(bad["topic"], bad["hotel"]))

        st.subheader("All reviews")
        st.dataframe(df, hide_index=True)
