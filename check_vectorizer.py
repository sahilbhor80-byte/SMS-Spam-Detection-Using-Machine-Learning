import pickle

with open("vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

print("Type:", type(tfidf))

try:
    print("Vocabulary size:", len(tfidf.vocabulary_))
    print("✅ Vectorizer is fitted.")
except Exception as e:
    print("❌ Vectorizer is NOT fitted.")
    print(e)