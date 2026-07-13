"""
==============================================================
 SMART SENTIMENT CLASSIFIER
==============================================================
A beginner-friendly Natural Language Processing (NLP) project
that classifies English sentences as Positive, Negative, or
Neutral using Scikit-Learn.

This single file covers the full pipeline:
 1. Import libraries
 2. Load dataset
 3. Clean / preprocess text
 4. Convert text to numbers using TF-IDF
 5. Split into training and testing data
 6. Train a Naive Bayes classifier
 7. Make predictions
 8. Evaluate the model
 9. Let the user test their own sentences
==============================================================
"""

# ==============================================================
# STEP 1: IMPORT ALL REQUIRED LIBRARIES
# ==============================================================

import re                     # Used for removing punctuation and numbers with pattern matching
import string                 # Gives us a ready-made list of punctuation characters
import pandas as pd           # Used to load and handle our dataset (like an Excel sheet in Python)

import nltk                   # Natural Language Toolkit - helps with text preprocessing
from nltk.corpus import stopwords        # A list of common words like "the", "is", "and"
from nltk.stem import WordNetLemmatizer  # Reduces words to their base/dictionary form

from sklearn.feature_extraction.text import TfidfVectorizer  # Converts text into numbers
from sklearn.model_selection import train_test_split          # Splits data into train/test sets
from sklearn.naive_bayes import MultinomialNB                 # Our machine learning model
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------------------
# Download the small NLTK data packages we need.
# These lines only download files the first time you run the
# program. After that, they are already saved on your computer.
# --------------------------------------------------------------
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Create the lemmatizer object once, so we can reuse it everywhere
lemmatizer = WordNetLemmatizer()

# Load the English stop words into a Python set (a set makes checking faster)
stop_words = set(stopwords.words("english"))


# ==============================================================
# STEP 2: LOAD THE DATASET
# ==============================================================

def load_dataset(file_path="dataset.csv"):
    """
    Loads the CSV dataset into a Pandas DataFrame
    and prints some basic information about it.
    """
    data = pd.read_csv(file_path)

    print("=" * 60)
    print("STEP 2: DATASET LOADED")
    print("=" * 60)
    print("\nFirst five rows of the dataset:")
    print(data.head())

    print(f"\nTotal number of records in the dataset: {len(data)}")
    print()

    return data


# ==============================================================
# STEP 3: PREPROCESS THE TEXT
# ==============================================================

def preprocess_text(text):
    """
    Cleans a single piece of text so the machine learning model
    can understand it better. This function performs:

    1. Lowercasing        -> "I LOVE This" becomes "i love this"
    2. Removing punctuation -> "great!!" becomes "great"
    3. Removing numbers     -> "top 10 movie" becomes "top movie"
    4. Removing stop words  -> "this is the best" becomes "best"
    5. Lemmatization        -> "running", "runs" both become "run"
    """

    # 1. Convert all text to lowercase so "Good" and "good" are treated the same
    text = text.lower()

    # 2. Remove punctuation (commas, periods, exclamation marks, etc.)
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 3. Remove numbers using a regular expression (keeps only letters and spaces)
    text = re.sub(r"\d+", "", text)

    # Split the cleaned sentence into individual words (tokens)
    words = text.split()

    # 4. Remove stop words (common words that do not add much meaning)
    #    and 5. Apply lemmatization (reduce each word to its base form)
    cleaned_words = []
    for word in words:
        if word not in stop_words:                     # skip stop words
            base_word = lemmatizer.lemmatize(word)      # reduce to base form
            cleaned_words.append(base_word)

    # Join the cleaned words back into a single string
    cleaned_text = " ".join(cleaned_words)

    return cleaned_text


def preprocess_dataset(data):
    """
    Applies the preprocess_text() function to every row in the
    dataset and stores the result in a new column called
    'cleaned_text'.
    """
    print("=" * 60)
    print("STEP 3: TEXT PREPROCESSING")
    print("=" * 60)

    data["cleaned_text"] = data["text"].apply(preprocess_text)

    print("\nExample of text before and after cleaning:")
    print(data[["text", "cleaned_text"]].head())
    print()

    return data


# ==============================================================
# STEP 4: CONVERT TEXT TO NUMBERS USING TF-IDF
# ==============================================================
# TF-IDF stands for "Term Frequency - Inverse Document Frequency".
# Machine learning models cannot understand raw text, so we must
# turn sentences into numbers.
#
# - Term Frequency (TF): how often a word appears in a sentence.
# - Inverse Document Frequency (IDF): reduces the importance of
#   words that appear in almost every sentence (like "product"),
#   and increases the importance of rare, more meaningful words.
#
# TF-IDF gives every word a score. Words that are common across
# all sentences get a LOW score, and words that are rare but
# meaningful get a HIGH score.
# ==============================================================

def convert_text_to_features(cleaned_texts):
    """
    Converts a list/column of cleaned text into TF-IDF numerical
    features that the machine learning model can use.
    """
    print("=" * 60)
    print("STEP 4: TF-IDF FEATURE EXTRACTION")
    print("=" * 60)

    # max_features limits the vocabulary size to the most important words,
    # which keeps things simple and fast for a beginner project.
    vectorizer = TfidfVectorizer(max_features=1000)

    # fit_transform() learns the vocabulary AND converts the text to numbers
    features = vectorizer.fit_transform(cleaned_texts)

    print(f"\nNumber of unique words (features) used: {len(vectorizer.get_feature_names_out())}")
    print()

    return features, vectorizer


# ==============================================================
# STEP 5: SPLIT THE DATASET INTO TRAINING AND TESTING DATA
# ==============================================================

def split_data(features, labels):
    """
    Splits the features (X) and labels (y) into a training set
    and a testing set.

    - Training set: used to teach the model.
    - Testing set: used to check how well the model learned,
      using data it has never seen before.
    """
    print("=" * 60)
    print("STEP 5: SPLITTING DATA INTO TRAIN AND TEST SETS")
    print("=" * 60)

    # test_size=0.2 means 20% of the data is used for testing, 80% for training
    # random_state=42 makes sure we get the same split every time we run the code
    # stratify=labels keeps the same proportion of Positive/Negative/Neutral in both sets
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"\nTraining samples: {x_train.shape[0]}")
    print(f"Testing samples: {x_test.shape[0]}")
    print()

    return x_train, x_test, y_train, y_test


# ==============================================================
# STEP 6: TRAIN THE MACHINE LEARNING MODEL
# ==============================================================
# We use Multinomial Naive Bayes because:
# - It is simple, fast, and easy to understand.
# - It works very well for text classification problems.
# - It is a great starting point for beginners learning NLP,
#   since it does not require heavy tuning to get decent results.
# ==============================================================

def train_model(x_train, y_train):
    """
    Trains a Multinomial Naive Bayes classifier on the training data.
    """
    print("=" * 60)
    print("STEP 6: TRAINING THE MODEL (Multinomial Naive Bayes)")
    print("=" * 60)

    model = MultinomialNB()
    model.fit(x_train, y_train)

    print("\nModel training complete!")
    print()

    return model


# ==============================================================
# STEP 7 & 8: PREDICT AND EVALUATE THE MODEL
# ==============================================================

def evaluate_model(model, x_test, y_test):
    """
    Uses the trained model to predict sentiments for the test data,
    then prints several evaluation metrics to see how well the
    model performed.
    """
    print("=" * 60)
    print("STEP 7: MAKING PREDICTIONS ON TEST DATA")
    print("=" * 60)

    # Predict the sentiment labels for the unseen test data
    y_prediction = model.predict(x_test)
    print("\nPredictions generated for the test set.\n")

    print("=" * 60)
    print("STEP 8: MODEL EVALUATION")
    print("=" * 60)

    # Accuracy: the percentage of predictions that were correct overall
    accuracy = accuracy_score(y_test, y_prediction)

    # Precision: out of everything predicted as a certain class,
    # how many were actually correct (average across all 3 classes)
    precision = precision_score(y_test, y_prediction, average="weighted", zero_division=0)

    # Recall: out of everything that actually belongs to a certain class,
    # how many did the model correctly find
    recall = recall_score(y_test, y_prediction, average="weighted", zero_division=0)

    # F1-score: the balance (harmonic mean) between precision and recall.
    # This is especially useful when classes are imbalanced.
    f1 = f1_score(y_test, y_prediction, average="weighted", zero_division=0)

    print(f"\nAccuracy  : {accuracy:.2f}")
    print(f"Precision : {precision:.2f}")
    print(f"Recall    : {recall:.2f}")
    print(f"F1-Score  : {f1:.2f}")

    # Confusion Matrix: shows exactly how many predictions of each
    # class were correct vs. mistaken for another class
    print("\nConfusion Matrix:")
    print("(rows = actual sentiment, columns = predicted sentiment)")
    labels_order = sorted(y_test.unique())
    print(pd.DataFrame(
        confusion_matrix(y_test, y_prediction, labels=labels_order),
        index=labels_order,
        columns=labels_order,
    ))

    # Classification Report: gives precision, recall, and f1-score
    # broken down individually for each sentiment class
    print("\nClassification Report:")
    print(classification_report(y_test, y_prediction, zero_division=0))
    print()


# ==============================================================
# STEP 9 & 10: LET THE USER TEST THEIR OWN SENTENCES
# ==============================================================

def run_interactive_predictor(model, vectorizer):
    """
    Repeatedly asks the user to type a sentence and predicts its
    sentiment, until the user types 'exit'.
    """
    print("=" * 60)
    print("STEP 9: TRY YOUR OWN SENTENCES")
    print("=" * 60)
    print("\nType a sentence to see its predicted sentiment.")
    print("Type 'exit' at any time to quit.\n")

    while True:
        user_input = input("Enter a sentence: ")

        # Step 10: stop the loop when the user types 'exit'
        if user_input.strip().lower() == "exit":
            print("\nThank you for using Smart Sentiment Classifier.")
            break

        # Clean the user's sentence using the same preprocessing function
        cleaned_input = preprocess_text(user_input)

        # Convert the cleaned sentence into TF-IDF numbers using the
        # SAME vectorizer that was fitted on the training data
        input_features = vectorizer.transform([cleaned_input])

        # Predict the sentiment using the trained model
        predicted_sentiment = model.predict(input_features)[0]

        print(f"Predicted Sentiment: {predicted_sentiment}\n")


# ==============================================================
# MAIN PROGRAM: RUNS ALL THE STEPS IN ORDER
# ==============================================================

def main():
    # Step 2: Load the dataset
    data = load_dataset("dataset.csv")

    # Step 3: Clean/preprocess the text
    data = preprocess_dataset(data)

    # Step 4: Convert cleaned text into TF-IDF numerical features
    features, vectorizer = convert_text_to_features(data["cleaned_text"])
    labels = data["sentiment"]

    # Step 5: Split into training and testing sets
    x_train, x_test, y_train, y_test = split_data(features, labels)

    # Step 6: Train the Naive Bayes model
    model = train_model(x_train, y_train)

    # Step 7 & 8: Predict on test data and evaluate performance
    evaluate_model(model, x_test, y_test)

    # Step 9 & 10: Let the user test their own sentences
    run_interactive_predictor(model, vectorizer)


# This makes sure main() only runs when this file is executed directly
if __name__ == "__main__":
    main()
