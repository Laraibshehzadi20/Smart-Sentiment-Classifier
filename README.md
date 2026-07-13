# Smart Sentiment Classifier

## Objective

Smart Sentiment Classifier is a beginner-friendly Natural Language Processing (NLP) application that reads an English sentence and classifies it into one of three categories:

- **Positive**
- **Negative**
- **Neutral**

It was built to satisfy a typical internship requirement: an intelligent multi-class text sentiment classifier using Python and Scikit-Learn, with clean, well-commented, beginner-friendly code.

## Features

- Loads and displays a labeled text dataset using Pandas
- Cleans text by lowercasing, removing punctuation/numbers, removing stop words, and applying lemmatization
- Converts text into numerical features using TF-IDF (Term Frequency – Inverse Document Frequency)
- Splits data into training and testing sets
- Trains a Multinomial Naive Bayes classifier
- Evaluates the model with Accuracy, Precision, Recall, F1-score, a Confusion Matrix, and a full Classification Report
- Lets you type your own sentences and instantly see the predicted sentiment
- Keeps accepting new sentences until you type `exit`

## Technologies Used

- **Python 3**
- **pandas** – loading and handling the dataset
- **numpy** – numerical support
- **nltk** – stop word removal and lemmatization
- **scikit-learn** – TF-IDF vectorization, model training, and evaluation metrics

No deep learning, APIs, databases, or web frameworks are used — everything runs as a single, simple Python script.

## Project Structure

```
smart_sentiment_classifier/
│
├── sentiment_classifier.py   # Main program (run this file)
├── dataset.csv                # Labeled training data (text + sentiment)
├── requirements.txt           # Python libraries needed
└── README.md                  # Project documentation
```

## Installation Steps

1. Make sure Python 3.8+ is installed on your computer.
2. Open this project folder in VS Code (or any terminal).
3. (Optional but recommended) Create a virtual environment:
   ```
   python -m venv venv
   ```
   Activate it:
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`
4. Install the required libraries:
   ```
   pip install -r requirements.txt
   ```

The first time you run the program, it will automatically download a few small NLTK data files (stop words and the lemmatizer dictionary). This requires an internet connection just for that first run.

## How to Run

From inside the project folder, run:

```
python sentiment_classifier.py
```

The program will automatically:

1. Load `dataset.csv`
2. Clean and preprocess the text
3. Convert the text into TF-IDF features
4. Split the data into training and testing sets
5. Train the Naive Bayes model
6. Print Accuracy, Precision, Recall, F1-score, Confusion Matrix, and Classification Report
7. Ask you to type your own sentences to test the model live

## Example Output

```
Enter a sentence: I really enjoyed this internship.
Predicted Sentiment: Positive

Enter a sentence: The service was terrible.
Predicted Sentiment: Negative

Enter a sentence: exit

Thank you for using Smart Sentiment Classifier.
```

## Notes

- `dataset.csv` included in this project is a small sample dataset created for demonstration and learning purposes. For more accurate real-world results, you can replace it with a larger labeled dataset that has the same two columns: `text` and `sentiment`.
- Because the sample dataset is small, evaluation metrics (accuracy, F1-score, etc.) are meant to demonstrate how the evaluation process works rather than to represent production-level performance.
