<p align="center"><img src="assets/banner.png" width="100%"></p>

# Feature Engineering for Text

How raw text becomes numbers a model can learn from: one-hot encoding, bag of words, term frequency, TF-IDF, n-grams, character n-grams and feature hashing, shown on IMDB movie reviews.

---

## Overview

Every text model starts by turning words into vectors. The choice of representation decides what the model can see:

| Representation | A document becomes | Keeps word order? | Good for |
|----------------|--------------------|-------------------|----------|
| One-hot / binary | 1 if a word appears, else 0 | No | Short texts, keyword presence |
| Count | How many times each word appears | No | Naive Bayes, topic signals |
| Frequency | Count ÷ document length | No | Comparing documents of different lengths |
| TF-IDF | Frequency × how rare the word is across documents | No | Linear classifiers, search |
| TF-IDF + bigrams | Same, plus two-word phrases (`not good`) | Locally | Sentiment, where negation matters |
| Character n-grams | Weights of 2–4 character pieces | Locally | Typos, names, morphologically rich languages |
| Hashing | Words hashed into a fixed number of slots | No | Very large or streaming data, no vocabulary to store |

---

## Pipeline

```mermaid
flowchart TB
    T[raw text] --> W[word level]
    T --> C[character level]
    W --> B[binary · one-hot]
    W --> N[count]
    W --> F[frequency]
    W --> I[TF-IDF]
    W --> G[TF-IDF + bigrams]
    W --> H[hashing · no vocabulary]
    C --> CG[char 2–4 grams]
    style I fill:#6a3fb5,color:#fff
```

---

## Project Structure

```
FeaturesEngineering/
│
├── Features Engineering.ipynb
├── text_features.py
├── requirements.txt
├── README.md
│
└── data/
    └── IMDB Dataset.csv   (download, not stored in the repo)
```

| File | Content |
|------|---------|
| `Features Engineering.ipynb` | TF-IDF on 1,000 reviews; Keras `text_to_word_sequence`, `one_hot`, and `Tokenizer.texts_to_matrix` in binary, count, TF-IDF and frequency modes |
| `text_features.py` | The same representations side by side with scikit-learn: feature count, sparsity, top TF-IDF terms |

---

## Example

```bash
python text_features.py
```

```
representation  features  non_zero_%  learns_vocab
        binary        37       41.44          True
         count        37       41.44          True
     frequency        37       41.44          True
         tfidf        37       41.44          True
 tfidf_bigrams        80       37.08          True
   char_ngrams       438       45.51          True
       hashing      1024        1.50         False

Top TF-IDF terms per document:
  doc 1: smile, terrific, long, make, movie
  doc 2: staggering, better, fun, finished, feel
  doc 3: wonderful, watch, great, acting, moving
```

**Reading it:**
- Binary, count, frequency and TF-IDF share the same 37-word vocabulary; they differ only in the *value* stored for each word.
- Bigrams roughly double the features; character n-grams multiply them by more than ten.
- Hashing has a fixed size (1,024 slots here) and stores no vocabulary, at the cost of occasional collisions and no way to map a slot back to a word.
- TF-IDF picks out the words that make each review distinct (`staggering`, `wonderful`) rather than words common to all of them (`film`, `story`).

On the IMDB data:

```bash
python text_features.py --data "data/IMDB Dataset.csv" --n 1000
```

---

## Installation & Running

```bash
conda create -n text-features python=3.11 -y
conda activate text-features

pip install -r requirements.txt

python text_features.py
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Vectorizers | scikit-learn `CountVectorizer` · `TfidfVectorizer` · `HashingVectorizer` |
| Keras text utilities | `text_to_word_sequence` · `one_hot` · `Tokenizer` |
| Data | pandas · NumPy |
