import os
import re
import io
import base64
import numpy as np
import pandas as pd

from flask import Flask, render_template, request

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wordcloud import WordCloud
import joblib


# =========================================================
# KONFIGURASI PATH
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Komentar_Netizen.csv")   # <- pastikan sama persis
MODEL_PATH = os.path.join(BASE_DIR, "model_sentiment.joblib")

RANDOM_STATE = 42


# =========================================================
# STOPWORDS
# =========================================================
def get_stopwords_id():
    try:
        import nltk
        from nltk.corpus import stopwords
        try:
            _ = stopwords.words("indonesian")
        except:
            nltk.download("stopwords")
        return set(stopwords.words("indonesian"))
    except Exception:
        return set("""
        yang dan di ke dari untuk pada dengan sebagai karena agar atau tapi namun juga itu ini
        saya kamu dia mereka kita kalian kami anda aku gua lu
        dalam atas bawah luar sangat banget lebih kurang lah sih tuh nih
        ada adalah tidak nggak gak bukan belum sudah sedang akan telah
        jadi pun per para nya
        """.split())

STOPWORDS_ID = get_stopwords_id()

# Negasi jangan dihapus
NEGATIONS = {"tidak", "gak", "ga", "nggak", "bukan", "belum", "jangan"}
STOPWORDS_ID = STOPWORDS_ID - NEGATIONS


# =========================================================
# PREPROCESSING
# =========================================================
def normalize_slang(text: str) -> str:
    """
    Biar negasi gaul kebaca oleh weak labeling & model:
    tdk -> tidak, gk -> gak, dll.
    """
    text = re.sub(r"\btdk\b", "tidak", text)
    text = re.sub(r"\bgk\b", "gak", text)
    text = re.sub(r"\bga\b", "gak", text)
    text = re.sub(r"\bngga\b", "nggak", text)
    text = re.sub(r"\bnggak\b", "nggak", text)
    return text

def basic_clean(text: str) -> str:
    text = str(text).lower()
    text = normalize_slang(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str):
    return text.split()

def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS_ID and len(t) > 1]

def preprocess(text: str) -> str:
    cleaned = basic_clean(text)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    return " ".join(tokens)


# =========================================================
# WEAK LABELING (LABEL DIBUAT DARI DATASET)
# =========================================================
POS_WORDS = set("""
adil keadilan benar bagus mantap keren setuju dukung sepakat terima kasih makasih
hebat salut kasihan simpati semoga kuat semangat tolong bantu bela
""".split())

NEG_WORDS = set("""
jahat zalim curang busuk parah buruk kacau goblok tolol bodoh muak jijik
gaadil gakadil fitnah rusak korup bobrok
""".split())

def weak_label_sentiment(text: str) -> str:
    toks = str(text).split()
    score = 0
    i = 0

    while i < len(toks):
        w = toks[i]

        # aturan negasi + kata berikutnya
        if w in NEGATIONS and i + 1 < len(toks):
            nxt = toks[i + 1]
            if nxt in POS_WORDS:
                score -= 1
                i += 2
                continue
            if nxt in NEG_WORDS:
                score += 1
                i += 2
                continue

        if w in POS_WORDS:
            score += 1
        elif w in NEG_WORDS:
            score -= 1

        i += 1

    if score > 0:
        return "Positif"
    elif score < 0:
        return "Negatif"
    else:
        return "Netral"


# =========================================================
# HELPER: FIGURE -> BASE64 (TIDAK SIMPAN FILE)
# =========================================================
def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


# =========================================================
# VISUALISASI (RETURN BASE64)
# =========================================================
def plot_bar_sentiment_b64(pos_count, neg_count):
    labels = ["Positif", "Negatif"]
    values = [pos_count, neg_count]
    total = max(pos_count + neg_count, 1)
    pcts = [pos_count / total * 100, neg_count / total * 100]

    fig = plt.figure(figsize=(7, 4.5))
    bars = plt.bar(
        labels, values,
        color=["#2196F3", "#F44336"],
        edgecolor="white", linewidth=1
    )
    plt.title("Jumlah Analisis Sentimen")
    plt.xlabel("Class Sentiment")
    plt.ylabel("Jumlah Review")
    plt.grid(axis="y", linestyle="-", alpha=0.3)
    plt.gca().set_axisbelow(True)

    ymax = max(values) if values else 0
    offset = ymax * 0.03 if ymax > 0 else 1
    for b, pct in zip(bars, pcts):
        h = b.get_height()
        plt.text(b.get_x() + b.get_width()/2, h + offset,
                 f"{int(h)}\n({pct:.2f}%)",
                 ha="center", va="bottom", fontsize=10)

    plt.ylim(0, (ymax * 1.15) if ymax > 0 else 1)
    plt.tight_layout()
    return fig_to_base64(fig)

def plot_split_bar_b64(n_train, n_test):
    total = max(n_train + n_test, 1)
    train_pct = n_train / total * 100
    test_pct = n_test / total * 100

    fig = plt.figure(figsize=(7, 4))
    bars = plt.bar(
        ["Data Latih", "Data Uji"], [n_train, n_test],
        color=["#4CAF50", "#FF9800"],
        edgecolor="white", linewidth=1
    )
    plt.title("Jumlah Data Latih dan Data Uji (Split 80/20)")
    plt.xlabel("Jenis Data")
    plt.ylabel("Jumlah Data")

    mx = max(n_train, n_test, 1)
    for i, b in enumerate(bars):
        h = b.get_height()
        pct = train_pct if i == 0 else test_pct
        plt.text(b.get_x() + b.get_width()/2, h + mx * 0.02,
                 f"{int(h)}\n({pct:.2f}%)",
                 ha="center", va="bottom")

    plt.ylim(0, mx * 1.2)
    plt.tight_layout()
    return fig_to_base64(fig)

def plot_confusion_matrix_b64(cm):
    labels = ["Negatif(0)", "Positif(1)"]
    fig = plt.figure(figsize=(5.2, 4.6))
    plt.imshow(cm)
    plt.title("Confusion Matrix — Linear SVM")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
    plt.yticks(range(len(labels)), labels)

    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")

    plt.tight_layout()
    return fig_to_base64(fig)

def make_wordcloud_b64(texts, title):
    combined = " ".join([t for t in texts if isinstance(t, str) and t.strip()])
    if not combined.strip():
        fig = plt.figure(figsize=(8, 4))
        plt.axis("off")
        plt.title(title)
        plt.text(0.5, 0.5, "Tidak ada teks", ha="center", va="center")
        return fig_to_base64(fig)

    wc = WordCloud(width=1000, height=500, background_color="white").generate(combined)
    img_arr = np.array(wc.to_image())

    fig = plt.figure(figsize=(12, 5))
    plt.imshow(img_arr)
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()
    return fig_to_base64(fig)


# =========================================================
# BALANCING: HANYA TRAIN (OVERSAMPLING)
# =========================================================
def balance_train_oversample(X_train, y_train, random_state=42):
    train_df = pd.DataFrame({"text": X_train, "label": y_train})
    df_pos = train_df[train_df["label"] == 1]
    df_neg = train_df[train_df["label"] == 0]

    if len(df_pos) == 0 or len(df_neg) == 0:
        raise ValueError("Salah satu kelas TRAIN kosong. Tidak bisa balancing.")

    if len(df_pos) < len(df_neg):
        df_pos_bal = df_pos.sample(n=len(df_neg), replace=True, random_state=random_state)
        df_neg_bal = df_neg
    else:
        df_neg_bal = df_neg.sample(n=len(df_pos), replace=True, random_state=random_state)
        df_pos_bal = df_pos

    train_bal = (
        pd.concat([df_pos_bal, df_neg_bal], ignore_index=True)
          .sample(frac=1, random_state=random_state)
          .reset_index(drop=True)
    )

    return train_bal["text"].values, train_bal["label"].values


# =========================================================
# TRAIN / LOAD MODEL + BUAT ASSETS BASE64
# =========================================================
def train_or_load():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan:\n{DATA_PATH}\n\n"
            "Pastikan file CSV ada di folder yang sama dengan app.py "
            "dan namanya: Komentar_Netizen.csv"
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    if "text" not in df.columns:
        raise ValueError(f"Kolom 'text' tidak ditemukan. Kolom tersedia: {df.columns.tolist()}")

    df = df.dropna(subset=["text"]).copy()
    df["text_prep"] = df["text"].astype(str).apply(preprocess)

    # Label dibuat dari dataset (weak labeling)
    df["Sentiment"] = df["text_prep"].apply(weak_label_sentiment)
    df_bin = df[df["Sentiment"].isin(["Positif", "Negatif"])].copy()

    if df_bin.empty:
        raise ValueError("df_bin kosong. Perlu perluas POS_WORDS/NEG_WORDS atau cek preprocessing.")

    df_bin["label"] = df_bin["Sentiment"].map({"Negatif": 0, "Positif": 1}).astype(int)

    X = df_bin["text_prep"].values
    y = df_bin["label"].values

    if len(np.unique(y)) < 2:
        raise ValueError("Hanya 1 kelas terdeteksi. Tidak bisa training model klasifikasi.")

    # Split (asli)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Balancing hanya TRAIN
    X_train_bal, y_train_bal = balance_train_oversample(X_train, y_train, random_state=RANDOM_STATE)

    # Load / Train model
    if os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)
        model = bundle["model"]
        print("[INFO] Model diload dari:", MODEL_PATH)
    else:
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)),
            ("svm", LinearSVC(dual="auto"))
        ])

        cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        param_grid = {"svm__C": [0.1, 0.5, 1, 2, 5]}

        grid = GridSearchCV(pipe, param_grid, scoring="f1_macro", cv=cv_strategy, n_jobs=-1)
        grid.fit(X_train_bal, y_train_bal)

        model = grid.best_estimator_
        joblib.dump({"model": model}, MODEL_PATH)
        print("[INFO] Model ditraining & disimpan ke:", MODEL_PATH)

    # Evaluate pakai TEST asli
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_text = classification_report(y_test, y_pred, target_names=["Negatif(0)", "Positif(1)"])

    pos_count = int((df_bin["label"] == 1).sum())
    neg_count = int((df_bin["label"] == 0).sum())

    assets = {
        "sentiment_bar": plot_bar_sentiment_b64(pos_count, neg_count),
        "split_bar": plot_split_bar_b64(len(X_train), len(X_test)),
        "confusion_matrix": plot_confusion_matrix_b64(cm),
        "wc_pos": make_wordcloud_b64(df_bin[df_bin["label"] == 1]["text_prep"].tolist(), "WordCloud — Positive"),
        "wc_neg": make_wordcloud_b64(df_bin[df_bin["label"] == 0]["text_prep"].tolist(), "WordCloud — Negative"),
    }

    metrics = {
        "acc": acc,
        "pos_count": pos_count,
        "neg_count": neg_count,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "report_text": report_text,
    }

    return model, metrics, assets


# =========================================================
# FLASK APP
# =========================================================
app = Flask(__name__)

MODEL = None
METRICS = None
ASSETS = None

def ensure_loaded():
    global MODEL, METRICS, ASSETS
    if MODEL is None or METRICS is None or ASSETS is None:
        MODEL, METRICS, ASSETS = train_or_load()

def predict_sentiment(comment: str) -> str:
    comment_prep = preprocess(comment)
    pred = MODEL.predict([comment_prep])[0]
    return "Positif" if int(pred) == 1 else "Negatif"

@app.route("/", methods=["GET", "POST"])
def index():
    ensure_loaded()

    result = None
    user_text = ""
    if request.method == "POST":
        user_text = request.form.get("comment", "").strip()
        if user_text:
            result = predict_sentiment(user_text)

    return render_template(
        "index.html",
        result=result,
        user_text=user_text,
        metrics=METRICS,
        assets=ASSETS,
    )

if __name__ == "__main__":
    ensure_loaded()
    app.run(debug=True)