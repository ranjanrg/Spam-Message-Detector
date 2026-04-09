import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import re

# load the dataset
df = pd.read_csv('spam.csv')

# cleaning the data
def clean_text(text):
  text = text.lower()
  text = re.sub(r'[^a-z\s]', '', text)
  return text

df['message'] = df['message'].apply(clean_text)

# CountVectorizer used to convert text into numbers
vectorizer = TfidfVectorizer()

# Spliting the data for train and test
x = vectorizer.fit_transform(df['message'])
y = df['label']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size= 0.2)

# creating the model
model = LogisticRegression()

# training the model
model.fit(x_train, y_train)

# predicting with the model
prediction = model.predict(x_test)
print("Prediction: ", prediction)
print("Actual value: ", y_test.values)

# finding the accuracy
accuracy = accuracy_score(y_test, prediction)
print("Accuracy:", accuracy)


# taking user input

user_input = input("Enter your message: ")

cleaned_message = clean_text(user_input)

vectorized = vectorizer.transform([cleaned_message])

result = model.predict(vectorized)

if result[0] == 1:
  print("Spam")
else:
  print("Not spam")



