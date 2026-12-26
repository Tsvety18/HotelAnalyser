# train.py - teaches the model to tell positive reviews from negative ones.
# Run it once:  python train.py

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# 1. Load the reviews
data = pd.read_csv("tripadvisor_hotel_reviews.csv")
print("Reviews loaded:", len(data))

# 2. Turn stars into labels: 4-5 = positive, 1-2 = negative.
#    3 stars is mixed, so we leave those out.
data = data[data["Rating"] != 3]
data["label"] = data["Rating"].apply(lambda r: "positive" if r >= 4 else "negative")

# 3. Keep 20% of the reviews hidden, to test the model fairly later
X_train, X_test, y_train, y_test = train_test_split(
    data["Review"], data["label"],
    test_size=0.2, random_state=42, stratify=data["label"],
)

# 4. Build the model
#    TfidfVectorizer turns words into numbers. LogisticRegression learns
#    which words point to a positive or a negative review.
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)

# 5. Train it
model.fit(X_train, y_train)

# 6. Test it on the hidden reviews
print(classification_report(y_test, model.predict(X_test), digits=3))

# 7. Save it, so the app can use it
joblib.dump(model, "model.joblib")
print("Saved model.joblib")
