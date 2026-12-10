# SMS Spam Detection using NLP and Machine Learning

A Python-based Natural Language Processing (NLP) project that analyzes SMS messages and classifies them as **ham** (legitimate) or **spam**. The project also explores a statistical Bigram Language Model and compares different text-representation techniques and machine-learning classifiers.

## Project Overview

The notebook `SMS_PROJECT(1).ipynb` implements an end-to-end SMS spam classification workflow:

1. Load and inspect the SMS dataset.
2. Clean and preprocess message text.
3. Build Unigram and Bigram frequency models.
4. Calculate conditional and sentence probabilities using a Bigram Language Model.
5. Split the data into training and testing sets.
6. Convert messages into numerical features using multiple text-representation methods.
7. Train and evaluate classification models.

## Dataset

The notebook expects a file named **`spam.csv`** in the same working directory as the notebook.

The CSV is read using the `latin-1` encoding. The notebook selects these two columns:

- `v1`: message label (`ham` or `spam`)
- `v2`: SMS message text

They are renamed to `label` and `message`.

Labels are encoded as:

| Original label | Encoded value | Meaning |
|---|---:|---|
| `ham` | 0 | Legitimate message |
| `spam` | 1 | Spam message |

> The dataset itself is not included in this repository/notebook description. Make sure you have the appropriate `spam.csv` file before running the notebook.

## Technologies and Libraries

- **Python**
- **Pandas** and **NumPy** — data handling and numerical operations
- **NLTK** — tokenization, stopword removal, POS tagging, and lemmatization
- **Gensim (Word2Vec)** — learning word embeddings
- **Scikit-learn** — feature extraction, data splitting, classification, and evaluation
- **Matplotlib** and **Seaborn** — visualizations

## Text Preprocessing

Each SMS message is processed using the following steps:

1. Convert text to lowercase.
2. Remove numbers, punctuation, and special characters, keeping alphabetic characters and spaces.
3. Normalize extra whitespace.
4. Tokenize the message with NLTK's `word_tokenize`.
5. Remove English stopwords, while retaining **`not`**, **`no`**, and **`nor`**.
6. Apply Part-of-Speech (POS)-aware lemmatization using `WordNetLemmatizer`.

The result is a list of normalized tokens for each message.

## Bigram Language Model

The notebook builds a simple statistical language model from the preprocessed messages.

### Unigram

A Unigram represents an individual word. The notebook counts token frequencies using `collections.Counter`.

### Bigram

A Bigram represents two consecutive words. Bigram frequencies are collected from each processed message.

### Conditional probability

The probability of a word appearing after the previous word is calculated as:

\[
P(w_2 \mid w_1) = \frac{Count(w_1,w_2)}{Count(w_1)}
\]

The notebook calculates context counts from all tokens except the last token of each message.

### Sentence probability

Using the Markov assumption, the probability of a processed sentence is calculated as:

\[
P(w_1,w_2,\ldots,w_n)
=
P(w_1)\prod_{i=2}^{n}P(w_i\mid w_{i-1})
\]

The notebook demonstrates the calculation on the first three messages that contain at least two processed tokens. If a required bigram has not appeared in the training corpus, its probability is zero in this implementation; no smoothing method is applied.

## Feature Extraction

The notebook compares four ways to represent SMS messages numerically:

| Method | Description |
|---|---|
| Binary Count Vectorizer | Represents whether each unigram or bigram occurs in a message (`binary=True`, `ngram_range=(1, 2)`). |
| Frequency Count Vectorizer | Represents unigram and bigram occurrence counts (`ngram_range=(1, 2)`). |
| TF-IDF | Weights terms according to their frequency in a message and their distribution across the corpus. |
| Word2Vec | Learns 100-dimensional word vectors using Skip-gram (`sg=1`), `window=2`, and `min_count=1`. |

For Word2Vec, each message is represented by averaging the embeddings of its tokens. If a message has no available token vectors, a zero vector is used.

## Classification Models

The notebook trains and evaluates the following models:

| Feature representation | Classifier |
|---|---|
| Binary Count Vectorizer | Multinomial Naive Bayes |
| Frequency Count Vectorizer | Multinomial Naive Bayes |
| TF-IDF | Multinomial Naive Bayes |
| Word2Vec averaged embeddings | Logistic Regression |
| Word2Vec averaged embeddings | Linear SVM |

The Logistic Regression and SVM models use `class_weight='balanced'`. Logistic Regression is configured with `max_iter=1000`; the SVM uses a linear kernel and `C=1.0`.

## Evaluation

The dataset is split into training and testing sets with:

- Test size: **20%**
- Random state: **42**
- Stratification: enabled, to preserve the class distribution

Each classifier is evaluated using:

- Confusion matrix
- Precision
- Recall
- F1-score
- Support

The notebook displays confusion-matrix heatmaps and Scikit-learn classification reports. No single best-performing model is claimed here; compare the reports generated by running the notebook on your dataset.

## Installation

It is recommended to use a virtual environment.

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn nltk gensim scikit-learn jupyter
```

## Run the Project

1. Place `spam.csv` in the project directory.
2. Make sure the notebook and dataset are in the expected working directory.
3. Install the dependencies listed above.
4. Launch Jupyter:

```bash
jupyter notebook
```

5. Open `SMS_PROJECT(1).ipynb`.
6. Run the cells from top to bottom.

The notebook downloads the following NLTK resources when its setup cell runs:

- `punkt`
- `punkt_tab`
- `stopwords`
- `averaged_perceptron_tagger_eng`
- `wordnet`
- `omw-1.4`

An internet connection may be required the first time these resources are downloaded.

## Project Structure

A minimal working directory should look like this:

```text
SMS-Spam-Detection/
├── SMS_PROJECT(1).ipynb
├── spam.csv
└── README.md
```

## Notes and Limitations

- The notebook expects the dataset columns `v1` and `v2`.
- The Bigram sentence-probability calculation does not use smoothing, so unseen bigrams produce a zero sentence probability.
- The Word2Vec message representation is a simple average of token embeddings.
- The notebook evaluates models but does not include a saved-model export or a separate prediction/API application.
- The notebook's feature matrices are converted to dense Pandas DataFrames; for a much larger dataset, sparse matrices may be more memory-efficient.

## Author

Add your name, course, institution, or project-team details here.
