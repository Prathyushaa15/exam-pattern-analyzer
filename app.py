from flask import Flask, render_template, request
import os
from analyzer import (
    extract_text,
    extract_questions,
    extract_topics,
    get_top_topics,
    get_difficulty_stats,
    extract_year_from_filename,
    build_topic_year_data,
    predict_future_topics
)

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


@app.route("/", methods=["GET", "POST"])
def index():
    all_questions = []
    topics = []
    difficulty_stats = {}
    question_levels = []
    predicted_topics = []

    # For trend prediction
    topic_year_data = {}

    if request.method == "POST":
        files = request.files.getlist("pdfs")

        for pdf in files:
            if not pdf.filename.endswith(".pdf"):
                continue

            # 🔥 Extract year from filename
            year = extract_year_from_filename(pdf.filename)
            if year is None:
                continue  # skip files without year

            file_path = os.path.join(app.config["UPLOAD_FOLDER"], pdf.filename)
            pdf.save(file_path)

            text = extract_text(file_path)
            questions = extract_questions(text)
            all_questions.extend(questions)

            # Topic extraction
            extracted_topics = extract_topics(questions)

            # Build year-wise topic data
            topic_year_data = build_topic_year_data(
                extracted_topics, year, topic_year_data
            )

        # ---------------- ANALYSIS ----------------
        topics = get_top_topics(extract_topics(all_questions))
        difficulty_stats, question_levels = get_difficulty_stats(all_questions)

        # ---------------- TREND PREDICTION ----------------
        predicted_topics = predict_future_topics(topic_year_data)

    return render_template(
        "index.html",
        questions=all_questions,
        topics=topics,
        difficulty_stats=difficulty_stats,
        question_levels=question_levels,
        predicted_topics=predicted_topics
    )


if __name__ == "__main__":
    app.run(debug=True)
