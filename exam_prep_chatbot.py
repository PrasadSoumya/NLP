import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import nltk
BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".mplconfig"))

import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

INTENTS_PATH = BASE_DIR / "intents.json"
MODEL_PATH = BASE_DIR / "best_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.txt"
SAMPLE_CONVERSATIONS_PATH = BASE_DIR / "sample_conversations.txt"
CONFUSION_MATRIX_IMAGE = BASE_DIR / "confusion_matrix.png"
ACCURACY_COMPARISON_IMAGE = BASE_DIR / "accuracy_comparison.png"
NLTK_DATA_DIR = BASE_DIR / "nltk_data"


def ensure_nltk_resources():
    NLTK_DATA_DIR.mkdir(exist_ok=True)
    if str(NLTK_DATA_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DATA_DIR))

    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for resource_path, resource_name in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.data.find(f"{resource_path}.zip")
            except LookupError:
                nltk.download(resource_name, download_dir=str(NLTK_DATA_DIR), quiet=True)


ensure_nltk_resources()
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def preprocess_text(text):
    text = text.lower()
    tokens = wordpunct_tokenize(text)
    filtered_tokens = [
        LEMMATIZER.lemmatize(token)
        for token in tokens
        if token.isalpha() and token not in STOP_WORDS
    ]
    return " ".join(filtered_tokens)


def load_intents():
    with open(INTENTS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)["intents"]


def prepare_dataset(intents):
    texts = []
    labels = []
    response_map = {}

    for intent in intents:
        tag = intent["tag"]
        response_map[tag] = intent["responses"]
        for pattern in intent["patterns"]:
            texts.append(pattern)
            labels.append(tag)

    return texts, labels, response_map


def build_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=42),
    }


def evaluate_models(X_train, X_test, y_train, y_test):
    models = build_models()
    trained_models = {}
    metrics_summary = []

    for name, classifier in models.items():
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(preprocessor=preprocess_text, ngram_range=(1, 2))),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        metrics_summary.append(
            {
                "model": name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "confusion_matrix": confusion_matrix(y_test, predictions, labels=sorted(set(y_test))),
                "classification_report": classification_report(
                    y_test,
                    predictions,
                    zero_division=0,
                ),
                "predictions": predictions,
                "pipeline": pipeline,
            }
        )
        trained_models[name] = pipeline

    return metrics_summary, trained_models


def save_metrics(metrics_summary, labels):
    best_result = max(metrics_summary, key=lambda item: item["accuracy"])
    lines = []

    for result in metrics_summary:
        lines.append(f"Model: {result['model']}")
        lines.append(f"Accuracy:  {result['accuracy']:.4f}")
        lines.append(f"Precision: {result['precision']:.4f}")
        lines.append(f"Recall:    {result['recall']:.4f}")
        lines.append(f"F1-score:  {result['f1_score']:.4f}")
        lines.append("Classification Report:")
        lines.append(result["classification_report"].rstrip())
        lines.append("Confusion Matrix:")
        lines.append(np.array2string(result["confusion_matrix"]))
        lines.append("")

    lines.append(f"Best Model: {best_result['model']}")
    lines.append("Labels used for confusion matrices:")
    lines.append(", ".join(labels))

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    return best_result


def save_best_model(best_result, response_map):
    model_bundle = {
        "model_name": best_result["model"],
        "pipeline": best_result["pipeline"],
        "responses": response_map,
    }
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model_bundle, file)


def plot_confusion_matrix(best_result, labels):
    matrix = best_result["confusion_matrix"]
    plt.figure(figsize=(16, 12))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title(f"Confusion Matrix - {best_result['model']}")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=90)
    plt.yticks(tick_marks, labels)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_IMAGE, dpi=200, bbox_inches="tight")
    plt.close()


def plot_accuracy_comparison(metrics_summary):
    model_names = [item["model"] for item in metrics_summary]
    accuracies = [item["accuracy"] for item in metrics_summary]

    plt.figure(figsize=(9, 6))
    bars = plt.bar(model_names, accuracies, color=["#4e79a7", "#59a14f", "#e15759"])
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy")
    plt.title("Accuracy Comparison of Classifiers")

    for bar, accuracy in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            accuracy + 0.02,
            f"{accuracy:.2f}",
            ha="center",
        )

    plt.tight_layout()
    plt.savefig(ACCURACY_COMPARISON_IMAGE, dpi=200, bbox_inches="tight")
    plt.close()


def chatbot_response(user_input, model_bundle):
    predicted_intent = model_bundle["pipeline"].predict([user_input])[0]
    response = random.choice(model_bundle["responses"][predicted_intent])
    return predicted_intent, response


def save_sample_conversations(model_bundle):
    sample_conversations = [
        ("greeting", "Hello"),
        ("what_is_nlp", "What is NLP?"),
        ("nlp_preprocessing", "What is text preprocessing?"),
        ("tokenization", "What is tokenization?"),
        ("stemming_vs_lemmatization", "What is the difference between stemming and lemmatization?"),
        ("pos_tagging", "What is POS tagging?"),
        ("named_entity_recognition", "Explain NER"),
        ("sentiment_analysis", "What is sentiment analysis?"),
        ("text_classification", "What is text classification?"),
        ("bag_of_words_tfidf", "Explain TF IDF"),
        ("word_embeddings", "What are word embeddings?"),
        ("language_models", "What is a language model?"),
        ("chatbots_virtual_assistants", "How is AI used in chatbots?"),
        ("machine_translation", "What is machine translation?"),
        ("text_summarization", "What is text summarization?"),
        ("speech_recognition", "What is speech recognition?"),
        ("recommendation_systems", "What are recommendation systems?"),
        ("healthcare_ai", "How is AI used in healthcare?"),
        ("education_ai", "How is AI used in education?"),
        ("finance_ai", "How is AI used in finance?"),
        ("computer_vision_ai", "What is computer vision?"),
        ("acknowledgement", "Okay"),
        ("compliment", "Good job"),
        ("thanks", "Thank you"),
        ("farewell", "Goodbye"),
    ]

    lines = ["Sample Conversations", "=" * 20, ""]
    for index, (intent, query) in enumerate(sample_conversations, start=1):
        response = random.choice(model_bundle["responses"][intent])
        lines.append(f"Conversation {index}")
        lines.append(f"Student: {query}")
        lines.append(f"Bot ({intent}): {response}")
        lines.append("")

    with open(SAMPLE_CONVERSATIONS_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def train_and_save():
    intents = load_intents()
    texts, labels, response_map = prepare_dataset(intents)
    unique_labels = sorted(set(labels))

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.3,
        random_state=42,
        stratify=labels,
    )

    metrics_summary, _ = evaluate_models(X_train, X_test, y_train, y_test)
    best_result = save_metrics(metrics_summary, unique_labels)
    save_best_model(best_result, response_map)
    plot_confusion_matrix(best_result, unique_labels)
    plot_accuracy_comparison(metrics_summary)

    model_bundle = {
        "model_name": best_result["model"],
        "pipeline": best_result["pipeline"],
        "responses": response_map,
    }
    save_sample_conversations(model_bundle)

    return metrics_summary, model_bundle


def chat():
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as file:
            model_bundle = pickle.load(file)
    else:
        _, model_bundle = train_and_save()

    print("NLP and AI Chatbot is ready. Type 'quit' to exit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit", "bye"}:
            print("Bot:", random.choice(model_bundle["responses"]["farewell"]))
            break

        _, response = chatbot_response(user_input, model_bundle)
        print("Bot:", response)


if __name__ == "__main__":
    results, best_model_bundle = train_and_save()

    print("Model Evaluation Summary")
    print("-" * 30)
    for result in results:
        print(
            f"{result['model']}: "
            f"accuracy={result['accuracy']:.4f}, "
            f"precision={result['precision']:.4f}, "
            f"recall={result['recall']:.4f}, "
            f"f1={result['f1_score']:.4f}"
        )

    print(f"\nBest model saved to: {MODEL_PATH.name}")
    print(f"Metrics saved to: {METRICS_PATH.name}")
    print(f"Sample conversations saved to: {SAMPLE_CONVERSATIONS_PATH.name}")
    print(f"Confusion matrix saved to: {CONFUSION_MATRIX_IMAGE.name}")
    print(f"Accuracy comparison saved to: {ACCURACY_COMPARISON_IMAGE.name}")

    chat()
