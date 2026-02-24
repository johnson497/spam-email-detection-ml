import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
data = {
    "email": [
        "Win money now",
        "Limited time offer",
        "Hello friend how are you",
        "Meeting tomorrow",
        "Congratulations you won prize",
        "Project discussion today"
    ],
    "label": [1, 1, 0, 0, 1, 0]
}
df = pd.DataFrame(data)
X = df["email"]
y = df["label"]
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)
test_email = ["You have won lottery"]
test_vector = vectorizer.transform(test_email)
prediction = model.predict(test_vector)
if prediction[0] == 1:
    print("Spam Email")
else:
    print("Not Spam Email")
