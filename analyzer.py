import pdfplumber
import re
import spacy
from collections import Counter
from sklearn.linear_model import LinearRegression
import numpy as np

# -------------------------
# LOAD NLP MODEL
# -------------------------
nlp = spacy.load("en_core_web_sm")

# Stop / useless topic phrases
STOP_TOPICS = {
    "what", "which", "how", "the concept", "an example",
    "its types", "their applications", "a linked list",
    "a suitable example", "real world example"
}

# -------------------------
# PDF TEXT EXTRACTION
# -------------------------
def extract_text(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def extract_questions(text):
    raw_questions = re.split(r'\n\s*\d+\.\s*', text)

    questions = []
    for q in raw_questions:
        q = q.strip()

        # ❌ Skip headers like "Subject: Data Structures (2023)"
        if q.lower().startswith("subject"):
            continue

        # ❌ Skip empty or very short lines
        if len(q) < 25:
            continue

        questions.append(q)

    return questions

# -------------------------
# TOPIC EXTRACTION (NLP)
# -------------------------
def extract_topics(questions):
    topics = []

    for q in questions:
        doc = nlp(q)

        for chunk in doc.noun_chunks:
            topic = chunk.text.lower().strip()

            if len(topic) < 4:
                continue
            if topic in STOP_TOPICS:
                continue
            if topic.startswith(("what", "which", "how")):
                continue

            topics.append(topic)

    return topics


# -------------------------
# TOPIC FREQUENCY
# -------------------------
def get_top_topics(topics):
    return Counter(topics).most_common(10)


# -------------------------
# DIFFICULTY CLASSIFICATION
# -------------------------
def classify_difficulty(question):
    q = question.lower()

    if any(word in q for word in ["explain", "describe", "elaborate"]):
        return "Hard"
    elif any(word in q for word in ["compare", "differentiate", "why"]):
        return "Medium"
    else:
        return "Easy"


# -------------------------
# DIFFICULTY STATISTICS
# -------------------------
def get_difficulty_stats(questions):
    stats = {"Easy": 0, "Medium": 0, "Hard": 0}
    detailed = []

    for q in questions:
        level = classify_difficulty(q)
        stats[level] += 1
        detailed.append((q, level))

    return stats, detailed


# ======================================================
# 🔥 ADVANCED FEATURE: TREND PREDICTION
# ======================================================

# -------------------------
# EXTRACT YEAR FROM FILENAME
# Example: DS_2021.pdf
# -------------------------
def extract_year_from_filename(filename):
    match = re.search(r"(20\d{2})", filename)
    return int(match.group()) if match else None


# -------------------------
# BUILD YEAR-WISE TOPIC DATA
# -------------------------
def build_topic_year_data(topics, year, topic_year_data):
    for topic in topics:
        if topic not in topic_year_data:
            topic_year_data[topic] = {}

        topic_year_data[topic][year] = topic_year_data[topic].get(year, 0) + 1

    return topic_year_data


# -------------------------
# LINEAR REGRESSION PREDICTION
# -------------------------
def predict_future_topics(topic_year_data):
    predictions = {}

    all_years = set()
    for years in topic_year_data.values():
        all_years.update(years.keys())

    if len(all_years) < 2:
        return []

    future_year = max(all_years) + 1

    for topic, year_counts in topic_year_data.items():
        if len(year_counts) < 2:
            continue

        years = np.array(list(year_counts.keys())).reshape(-1, 1)
        counts = np.array(list(year_counts.values()))

        model = LinearRegression()
        model.fit(years, counts)

        predicted = model.predict([[future_year]])[0]
        predictions[topic] = round(max(predicted, 0), 2)

    return sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:5]
