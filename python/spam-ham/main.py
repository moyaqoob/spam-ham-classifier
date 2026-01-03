import matplotlib.pyplot as plt
import numpy as np
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import MultinomialNB

# Download latest version
path = kagglehub.dataset_download("venky73/spam-mails-dataset")

df = pd.read_csv("spam_ham_dataset.csv")


X_train,X_test,y_train,y_test = train_test_split(df.text,df.label,test_size=0.25)

texts = [
    "Win free money now",
    "Hey are we meeting today",
    "Free offer just for you",
    "Meeting at 7am"
]

vectorization = CountVectorizer()

X = vectorization.fit_transform(X_train)

clf = MultinomialNB()

clf.fit(X.toarray(),y_train)

print(clf.classes_)

X_test_count = vectorization.transform(X_test)


score  = clf.score(X_test_count.toarray(),y_test)
print("predictions of the model")
print(score) 

#0.9566898685228151 for the gaussian model
#0.9791183294663574 multinomial model



# clf.fit(X,y)

# print(clf.predict(texts))







# print("text",y)