import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="centered"
)

# ---------------- CSS ----------------
st.markdown("""
<style>

.main{
    padding-top:20px;
}

h1{
    text-align:center;
}

.stButton>button{
    width:100%;
    height:55px;
    border-radius:12px;
    background-color:#0E76FD;
    color:white;
    font-size:18px;
    font-weight:bold;
}

.stTextArea textarea{
    font-size:17px;
    border-radius:10px;
}

.result{
    padding:20px;
    border-radius:10px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("📚 Project Information")

st.sidebar.markdown("""
### SMS Spam Detection System

This application detects whether an SMS or Email is **Spam** or **Not Spam** using Machine Learning.

### Technology

- Python
- Streamlit
- Scikit-learn
- TF-IDF
- Naive Bayes

### Internship Project

Developed by:

**Sahil Bhor**
""")

# ---------------- STEMMER ----------------

ps = PorterStemmer()

# ---------------- FUNCTION ----------------

def transform_text(text):

    text = text.lower()

    text = nltk.word_tokenize(text)

    y = []

    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# ---------------- LOAD MODEL ----------------

tfidf = pickle.load(open("vectorizer.pkl","rb"))
model = pickle.load(open("model.pkl","rb"))

# ---------------- HEADER ----------------

st.title("📩 SMS Spam Detection System")

st.markdown(
"""
Detect whether an **SMS or Email** is **Spam** or **Not Spam** using Machine Learning.
"""
)

st.info("✍ Enter your message below and click **Analyze Message**.")

# ---------------- INPUT ----------------

input_sms = st.text_area(
    "Message",
    height=180,
    placeholder="Type or paste your SMS here..."
)

# ---------------- BUTTON ----------------

if st.button("🔍 Analyze Message"):

    if input_sms.strip()=="":

        st.warning("Please enter a message.")

    else:

        transformed_sms = transform_text(input_sms)

        vector_input = tfidf.transform([transformed_sms])

        result = model.predict(vector_input)[0]

        try:
            probability = model.predict_proba(vector_input)

            confidence = round(max(probability[0])*100,2)

        except:
            confidence = None

        if result==1:

            st.error("🚨 SPAM MESSAGE DETECTED")

        else:

            st.success("✅ NOT A SPAM MESSAGE")

        if confidence:

            st.progress(int(confidence))

            st.write(f"**Confidence : {confidence}%**")

# ---------------- FOOTER ----------------

st.markdown("---")

st.caption("Developed using ❤️ Python | Streamlit | Scikit-learn")