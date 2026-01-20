# Twitter Sentiment Analysis App

This project analyzes the sentiment of tweets using Machine Learning.

## Tech Stack
- Python
- NLTK
- TF-IDF
- Logistic Regression
- Streamlit

## Features
- Real-time tweet sentiment prediction
- Clean and interactive UI
- Deployed-ready Streamlit app

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py


## Key Learnings

While developing this project, I discovered that preprocessing decisions play a critical role in NLP models. Initially, negation words like "not" were removed as stopwords, causing incorrect sentiment predictions for phrases such as "not good". By retaining negation words and using bigram-based TF-IDF features, the model’s real-world performance improved significantly. This project strengthened my understanding of NLP preprocessing, error analysis, and model interpretability.
# stop_words = set(stopwords.words('english'))
# stop_words.discard('not')  # safe version

# def stemming(content):
#     content = re.sub('[^a-zA-Z]', ' ', content)
#     content = content.lower()
#     content = content.split()
#     content = [port_stem.stem(word) for word in content if word not in stop_words]
#     return ' '.join(content)


# vectorizer = TfidfVectorizer(
#     stop_words='english',
#     ngram_range=(1,2)   # BIG FIX
# )
