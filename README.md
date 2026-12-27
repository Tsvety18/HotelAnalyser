# 🏨 Hotel Review Analyser

A web app with a machine learning model that reads hotel reviews in English and says whether they are positive or negative. It also shows which words influenced the result and compares hotels by their most common complaints.

Live app: https://tsvety-hotel-reviews.streamlit.app/

## What it does
- Checks one review and shows how sure the model is
- Shows the words that influenced the decision
- Compares hotels from a CSV file and counts topics in negative reviews

## How it works
1. Reviews with 4-5 stars are labelled positive and 1-2 stars negative. 3-star reviews are left out.
2. TF-IDF turns the text into numbers.
3. Logistic Regression learns from 80% of the reviews and is tested on the other 20%.

## Results
On 3,662 test reviews the model was right 96% of the time. It found 93% of the negative reviews.

## Limits
- It works only in English.
- It can misread phrases like "not bad at all".
- Topics are found with a simple word list, not with machine learning.
- The example reviews in `sample_reviews.csv` are made up.

## Run it yourself
1. Download the Trip Advisor Hotel Reviews dataset from Kaggle and put `tripadvisor_hotel_reviews.csv` in this folder.
2. Run:

```
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Tools
Python, pandas, scikit-learn, Streamlit
