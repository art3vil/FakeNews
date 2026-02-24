import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('fake_news.csv')

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

tfidf = TfidfVectorizer(
    stop_words='english',
    max_df=0.7
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

pac = PassiveAggressiveClassifier(max_iter=50)

pac.fit(X_train_tfidf,y_train)

y_pred = pac.predict(X_test_tfidf)

score = accuracy_score(y_test,y_pred)
print("Accuracy:", round(score*100, 2), '%')

cm = confusion_matrix(y_test,y_pred, labels=["REAL", "FAKE"])
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"])
plt.xlabel('Predicted')
plt.ylabel("Actual")
plt.title("Confusion matrix")
plt.show()