"""Web demo phát hiện SPAM bằng Logistic Regression và Naive Bayes."""

from pathlib import Path

from flask import Flask, request, jsonify, render_template

from src.inference import LegacySpamPredictor
app = Flask(__name__)

MAX_EMAIL_CHARS = 100_000
# A character limit protects model work; this earlier byte limit also prevents
# an oversized request body from being parsed into memory first.
app.config["MAX_CONTENT_LENGTH"] = 400_000

# ---------------------------------------------------------------------------
# 1. Load model (phai giong het luc train)
# ---------------------------------------------------------------------------
MODEL_DIR = Path(__file__).resolve().parent

TFIDF_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
LR_PATH = MODEL_DIR / "logistic_spam_model.pkl"
NB_PATH = MODEL_DIR / "naive_bayes_spam_model.pkl"
predictor = None
tfidf = None
logistic_model = None
nb_model = None
LOAD_ERROR = None
ACTIVE_MODEL = None
MODEL_INFO = None

try:
    predictor = LegacySpamPredictor.load(MODEL_DIR)
    ACTIVE_MODEL = "TF-IDF + Logistic Regression (chính) + Naive Bayes (đối chứng)"
    tfidf = predictor.vectorizer
    logistic_model = predictor.logistic_model
    nb_model = predictor.naive_bayes_model
    MODEL_INFO = {
        "feature_count": len(tfidf.vocabulary_),
        "ngram_range": list(tfidf.ngram_range),
        "logistic_c": float(logistic_model.C),
        "logistic_class_weight": logistic_model.class_weight,
        "naive_bayes_alpha": float(nb_model.alpha),
    }
except Exception as e:
    LOAD_ERROR = str(e)
    print("!!! LOI KHI LOAD MODEL:", LOAD_ERROR)
    print("Khong the tai bo TF-IDF, Logistic Regression va Naive Bayes.")


# ---------------------------------------------------------------------------
# 2. Ham du doan
# ---------------------------------------------------------------------------
def predict_email(raw_text):
    if predictor is None:
        raise RuntimeError(LOAD_ERROR or "Model chua duoc load")
    return predictor.predict(raw_text)


# ---------------------------------------------------------------------------
# 3. Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template(
        "index.html",
        load_error=LOAD_ERROR,
        active_model=ACTIVE_MODEL,
        model_info=MODEL_INFO,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if LOAD_ERROR:
        return jsonify({"error": "Model hiện chưa sẵn sàng. Vui lòng thử lại sau."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Dữ liệu gửi lên phải là một đối tượng JSON."}), 400

    raw_text = data.get("text", "")
    if not isinstance(raw_text, str):
        return jsonify({"error": "Nội dung email phải là văn bản."}), 400

    text = raw_text.strip()

    if not text:
        return jsonify({"error": "Vui lòng nhập nội dung email."}), 400
    if len(text) > MAX_EMAIL_CHARS:
        return jsonify({"error": "Nội dung email vượt quá 100.000 ký tự."}), 413

    try:
        result = predict_email(text)
        return jsonify(result)
    except Exception:
        app.logger.exception("Email prediction failed")
        return jsonify({"error": "Không thể phân tích email vào lúc này."}), 500


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
