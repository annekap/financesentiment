"""
NLP for Finance: Milestones 3 & 4
----------------------------------
Standalone script version of the "NLP For Finance" Colab notebook, covering:
  - Setup (libraries, dataset download, helper functions)
  - Minimal Milestone 2 preprocessing needed to feed Milestone 3
  - Milestone 3: Build a baseline model (Bag-of-Words + Logistic Regression)
  - Milestone 4: Assess and visualize results with a confusion matrix

Run with:  python nlp_finance_milestone_3_4.py

Note: in the original notebook, several "YOUR CODE HERE" exercise cells were
left blank (this was a student exercise notebook), and the one exercise that
WAS filled in (remove_stopwords) had a bug that would crash at runtime. This
script fills in the missing pieces with the implementation the exercise asks
for, and fixes that bug, so the whole pipeline runs end-to-end.
"""

import os
import re
import urllib.request

import nltk
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import STOPWORDS  # overwritten below, same as original notebook

import warnings
warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# SETUP: download the dataset
# ---------------------------------------------------------------------------

DATA_BASE_URL = (
    "https://storage.googleapis.com/inspirit-ai-data-bucket-1/Data/"
    "AI%20Scholars/Sessions%206%20-%2010%20(Projects)/"
    "Project%20-%20NLP%2BFinance/"
)

for filename in ("finance_train.csv", "finance_test.csv"):
    if not os.path.exists(filename):
        urllib.request.urlretrieve(DATA_BASE_URL + filename, filename)


# ---------------------------------------------------------------------------
# SETUP: constants and helper functions (from the notebook's setup cell)
# ---------------------------------------------------------------------------

PUNCTUATION = "!#$%&()*,-./:;<=>?@^_`'{|}~"
PUNCTUATION_RE = re.compile(f"[{PUNCTUATION}]")

STOPWORDS = set(stopwords.words('english'))
if 'not' in STOPWORDS:
    STOPWORDS.remove('not')
if 'no' in STOPWORDS:
    STOPWORDS.remove('no')
STOPWORD_SET = STOPWORDS

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

plt.rcParams.update({'font.size': 22})


def get_finance_train():
    return pd.read_csv("finance_train.csv")


def get_finance_test():
    return pd.read_csv("finance_test.csv")


def remove_stopwords(full_sentence):
    """Strip punctuation, tokenize, and drop English stopwords from a sentence."""
    no_punctuation_sentence = PUNCTUATION_RE.sub("", full_sentence)
    words = word_tokenize(no_punctuation_sentence)
    filtered_sentence = []
    for w in words:
        if w.lower() not in STOPWORD_SET:
            filtered_sentence.append(w)
    return filtered_sentence


def preprocess_data(df):
    """Tokenize + remove stopwords from every sentence in a dataframe."""
    sentences = df.Sentence.values
    labels = df.Label.values
    tokenized_sentences = [word_tokenize(sentence) for sentence in sentences]
    filtered_sentences = [
        remove_stopwords(' '.join(tokenized_sentence))
        for tokenized_sentence in tokenized_sentences
    ]
    return filtered_sentences, labels


def plot_confusion_matrix(y_true, y_predicted):
    cm = metrics.confusion_matrix(y_true, y_predicted)
    print("Plotting the Confusion Matrix")
    labels = ["Negative", "Neutral", "Positive"]
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)
    plt.figure(figsize=(7, 6))
    sns.heatmap(df_cm, annot=True, cmap='Blues', fmt='g')
    plt.yticks([0.5, 1.5, 2.5], labels, va='center')
    plt.title('Confusion Matrix - TestData')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Minimal Milestone 2 preprocessing needed to feed Milestone 3
# ---------------------------------------------------------------------------

df_train = get_finance_train()
df_test = get_finance_test()

train_sentences, train_labels = preprocess_data(df_train)
test_sentences, test_labels = preprocess_data(df_test)


# ===========================================================================
# MILESTONE 3: Build a baseline model for financial news sentiment
# classification.
# ===========================================================================

# --- Engineering features: Bag-of-Words demo (CountVectorizer) ---

all_sentences = [
    "Google AI made remarkable achievements in 2019.",
    "Google Stock was at its all time high",
]

demo_vectorizer = CountVectorizer()
demo_vectorizer.fit(all_sentences)
print("Example vocabulary:", demo_vectorizer.vocabulary_)

bag_of_words_matrix = demo_vectorizer.transform(all_sentences).toarray()
print("Example Bag-of-Words matrix:\n", bag_of_words_matrix)
print("Example Bag-of-Words matrix shape:", bag_of_words_matrix.shape)


# --- Logistic Regression for Sentiment Classification ---

def train_model(train_sentences, train_labels):
    train_sentences = [" ".join(t) for t in train_sentences]
    train_labels = [l for l in train_labels]

    # Initialize CountVectorizer
    vectorizer = CountVectorizer()

    # Get the vector representation of train_sentences
    train_vect = vectorizer.fit_transform(train_sentences)

    # Initialize and train a Logistic Regression model
    model = LogisticRegression()
    model.fit(train_vect, train_labels)

    return model, vectorizer


model, vectorizer = train_model(train_sentences, train_labels)
print("Model trained.")


def predict(test_sentences, test_labels, vectorizer, model):
    test_sentences = [" ".join(t) for t in test_sentences]

    # Get the vector representation of test_sentences (no .fit(), just .transform())
    test_vect = vectorizer.transform(test_sentences)

    # Predict the labels of test_sentences
    preds = model.predict(test_vect)

    acc = metrics.accuracy_score(test_labels, preds)
    return preds, acc


y_predictions, accuracy = predict(test_sentences, test_labels, vectorizer, model)
print(f"Test accuracy: {accuracy:.4f}")


# ===========================================================================
# MILESTONE 4: Assess and visualize our results using a confusion matrix.
# ===========================================================================

plot_confusion_matrix(test_labels, y_predictions)
