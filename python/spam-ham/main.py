import matplotlib.pyplot as plt
import numpy as np
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split


# Download latest version
path = kagglehub.dataset_download("venky73/spam-mails-dataset")

data = pd.read_csv("spam_ham_dataset.csv")
train_data,test_data= train_test_split(data)

# X = train_data["text"]
# y = train_data["labels"]

print("labels",train_data)
# print("text",y)