import os
import re
import joblib
import streamlit as st
import pandas as pd
from collections import defaultdict, Counter
from deep_translator import GoogleTranslator


# ============================================================
# 1) PAGE SETTINGS
# ============================================================
st.set_page_config(page_title="NLP All-in-One", page_icon="🧠", layout="wide")


# ============================================================
# 2) PATHS (IMPORTANT FOR DEPLOYMENT)
# ============================================================
APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(APP_DIR, "sentiment_logreg_model.pkl")
VECT_PATH = os.path.join(APP_DIR, "tfidf_vectorizer.pkl")

TRAIN_CSV = os.path.join(APP_DIR, "twitter_training.csv")  # optional


# ============================================================
# 3) TEXT CLEANING + TOKENIZER
# ============================================================
def clean_text(text):
    if pd.isna(text):
        return None

    text = str(text)

    # Remove URLs
    text = re.sub(r"https?:\/\/\S+|www\.\S+", "", text)

    # Normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text if len(text) > 0 else None


def tokenize(text):
    if text is None:
        return []
    text = str(text).lower()
    return re.findall(r"[a-zA-Z']+", text)


# ============================================================
# 4) LOAD SENTIMENT MODEL + VECTORIZER
# ============================================================
@st.cache_resource
def load_sentiment_objects():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not os.path.exists(VECT_PATH):
        raise FileNotFoundError(f"Vectorizer not found: {VECT_PATH}")

    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(VECT_PATH)
    return model, tfidf


def predict_sentiment(text, model, tfidf):
    text_clean = clean_text(text)

    if text_clean is None:
        return {
            "clean_text": None,
            "sentiment": None,
            "confidence": None,
            "prob_good": None,
            "prob_bad": None,
            "prob_neutral": None,
        }

    X = tfidf.transform([text_clean])
    pred = model.predict(X)[0]
    probs = model.predict_proba(X)[0]

    prob_map = dict(zip(model.classes_, probs))

    return {
        "clean_text": text_clean,
        "sentiment": pred,
        "confidence": round(float(max(probs)), 4),
        "prob_good": round(float(prob_map.get("good", 0.0)), 4),
        "prob_bad": round(float(prob_map.get("bad", 0.0)), 4),
        "prob_neutral": round(float(prob_map.get("neutral", 0.0)), 4),
    }


# ============================================================
# 5) N-GRAM NEXT WORD MODEL
# ============================================================
def build_ngram_models(text_series):
    uni = Counter()
    bi = defaultdict(Counter)
    tri = defaultdict(Counter)

    for text in text_series.dropna():
        tokens = tokenize(text)
        if len(tokens) == 0:
            continue

        # Unigram counts
        uni.update(tokens)

        # Bigram counts: (w1,) -> w2
        for i in range(len(tokens) - 1):
            w1 = tokens[i]
            w2 = tokens[i + 1]
            bi[(w1,)][w2] += 1

        # Trigram counts: (w1, w2) -> w3
        for i in range(len(tokens) - 2):
            w1 = tokens[i]
            w2 = tokens[i + 1]
            w3 = tokens[i + 2]
            tri[(w1, w2)][w3] += 1

    return uni, bi, tri


def counter_to_topk(counter, top_k=5):
    if counter is None or len(counter) == 0:
        return pd.DataFrame(columns=["next_word", "count", "probability"])

    total = sum(counter.values())
    rows = []
    for word, count in counter.most_common(top_k):
        rows.append({
            "next_word": word,
            "count": int(count),
            "probability": round(float(count / total), 4)
        })
    return pd.DataFrame(rows)


def predict_next_word(text, uni, bi, tri, top_k=5):
    tokens = tokenize(text)

    # 1) Trigram
    if len(tokens) >= 2:
        ctx2 = (tokens[-2], tokens[-1])
        if ctx2 in tri and len(tri[ctx2]) > 0:
            df = counter_to_topk(tri[ctx2], top_k=top_k)
            df.insert(0, "method_used", "trigram")
            df.insert(1, "context", " ".join(ctx2))
            return df

    # 2) Bigram
    if len(tokens) >= 1:
        ctx1 = (tokens[-1],)
        if ctx1 in bi and len(bi[ctx1]) > 0:
            df = counter_to_topk(bi[ctx1], top_k=top_k)
            df.insert(0, "method_used", "bigram")
            df.insert(1, "context", tokens[-1])
            return df

    # 3) Unigram fallback
    df = counter_to_topk(uni, top_k=top_k)
    df.insert(0, "method_used", "unigram_fallback")
    df.insert(1, "context", "")
    return df


@st.cache_resource
def load_or_build_ngrams():
    if os.path.exists(TRAIN_CSV):
        df = pd.read_csv(TRAIN_CSV, header=None)
        df.columns = ["tweet_id", "entity", "sentiment", "text"]

        df["clean_text"] = df["text"].apply(clean_text)
        df = df.dropna(subset=["clean_text"]).reset_index(drop=True)

        # remove Irrelevant
        df = df[df["sentiment"] != "Irrelevant"].reset_index(drop=True)

        uni, bi, tri = build_ngram_models(df["clean_text"])
        return uni, bi, tri, True
    else:
        return Counter(), defaultdict(Counter), defaultdict(Counter), False


# ============================================================
# 6) TRANSLATION
# ============================================================
def translate_text(text, target_code):
    return GoogleTranslator(source="auto", target=target_code).translate(text)


def translate_multi(text):
    if text is None or len(str(text).strip()) == 0:
        return {"Tamil": None, "Hindi": None, "French": None, "Spanish": None}

    langs = {
        "Tamil": "ta",
        "Hindi": "hi",
        "French": "fr",
        "Spanish": "es"
    }

    out = {}
    for name, code in langs.items():
        try:
            out[name] = translate_text(text, code)
        except Exception:
            out[name] = "Translation error"
    return out


# ============================================================
# 7) STREAMLIT UI
# ============================================================
st.title("🧠 NLP All-in-One: Sentiment + Next Word + Translation")

st.write("✅ Sentiment: TF-IDF + Logistic Regression")
st.write("✅ Next Word: N-gram (Trigram → Bigram → Unigram backoff)")
st.write("✅ Translation: GoogleTranslator")

with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Top-K Next Word Suggestions", min_value=1, max_value=10, value=5, step=1)
    show_probs = st.checkbox("Show sentiment class probabilities", value=True)
    do_translation = st.checkbox("Enable translation", value=True)

st.divider()

text_input = st.text_area(
    "Enter your text:",
    height=120,
    placeholder="Example: This is the worst experience ever"
)

run_btn = st.button("Run NLP")

if run_btn:
    if text_input is None or len(text_input.strip()) == 0:
        st.error("Please enter some text.")
        st.stop()

    # Load sentiment model
    try:
        model, tfidf = load_sentiment_objects()
    except Exception as e:
        st.error(f"Error loading model/vectorizer: {e}")
        st.stop()

    # Load/build ngram models
    uni, bi, tri, ngram_ready = load_or_build_ngrams()

    # Sentiment prediction
    sent = predict_sentiment(text_input, model, tfidf)

    # Next word prediction
    if ngram_ready and len(uni) > 0:
        next_df = predict_next_word(text_input, uni, bi, tri, top_k=top_k)
        best_next_word = next_df["next_word"].iloc[0] if len(next_df) > 0 else None
        best_next_prob = next_df["probability"].iloc[0] if len(next_df) > 0 else None
    else:
        next_df = pd.DataFrame([{
            "method_used": "not_available",
            "context": "",
            "next_word": None,
            "count": None,
            "probability": None
        }])
        best_next_word = None
        best_next_prob = None

    # Translation
    if do_translation:
        trans = translate_multi(text_input)
    else:
        trans = {"Tamil": None, "Hindi": None, "French": None, "Spanish": None}

    # Final combined row
    final_df = pd.DataFrame([{
        "input_text": text_input,
        "clean_text": sent["clean_text"],
        "sentiment": sent["sentiment"],
        "sentiment_confidence": sent["confidence"],
        "next_word": best_next_word,
        "next_word_probability": best_next_prob,
        "translation_tamil": trans["Tamil"],
        "translation_hindi": trans["Hindi"],
        "translation_french": trans["French"],
        "translation_spanish": trans["Spanish"],
    }])

    st.subheader("✅ Final Output Table")
    st.dataframe(final_df, use_container_width=True)

    if show_probs:
        st.subheader("📌 Sentiment Probabilities")
        prob_df = pd.DataFrame([{
            "prob_good": sent["prob_good"],
            "prob_bad": sent["prob_bad"],
            "prob_neutral": sent["prob_neutral"]
        }])
        st.dataframe(prob_df, use_container_width=True)

    st.subheader("🔮 Next Word Suggestions")
    st.dataframe(next_df, use_container_width=True)

    st.success("Done ✅")

st.divider()
st.caption("Tip: Put twitter_training.csv in the same folder if you want next-word model to learn from it.")
