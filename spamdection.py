import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

import streamlit as st


df =pd.read_csv("spam.csv")
data =df.drop_duplicates()
data['Category'] = data['Category'].replace(['ham','spam'],['Not spam','spam'])

mess =  data['Message']
cat = data['Category']

x_train,x_test,y_train,y_test = train_test_split(mess,cat,test_size=0.2,random_state=42)

cv = CountVectorizer()
features = cv.fit_transform(x_train)

# creating Model
model = MultinomialNB()
model.fit(features,y_train)

# Test Model

features_test = cv.transform(x_test)

# predict Data

def predict(message):
    input_message = cv.transform([message])
    result = model.predict(input_message)
    return result

st.header('Spam Detection')

input_mess = st.text_input('Enter message here!')

if st.button("Validate"):
    if input_mess.strip():
        output = predict(input_mess)

        if output[0] == "spam":
            st.error("🚨 This message is Spam")
        else:
            st.success("✅ This message is Not Spam")

    else:
        st.warning("Please enter a message.")