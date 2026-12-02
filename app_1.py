"""
Movie Review Sentiment – Streamlit app
--------------------------------------
Loads `sentiment_analysis_ro.pkl` (a joblib dict with 3 parts):

    "Model" -> RandomForestClassifier (100 trees, 5000 input features)
    "BOW"   -> CountVectorizer (bag of words, 5000 most frequent words)
    "LE"    -> LabelEncoder (negative / positive)

The pickle does NOT store the text-cleaning step, so it is re-created here:
    1. keep letters only, lowercase
    2. remove NLTK English stop words
    3. lemmatize every word (WordNetLemmatizer)
    4. BOW.transform -> Model.predict_proba

Run with:  streamlit run app.py
"""

import html
import io
import re
from functools import lru_cache
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.sparse import csr_matrix

# Accepts either file name (both are the same model)
MODEL_CANDIDATES = ["sentiment_analysis_ro.pkl", "sentiment_analysis_ro_1.pkl"]
MODEL_FILE = next(
    (Path(__file__).parent / n for n in MODEL_CANDIDATES if (Path(__file__).parent / n).exists()),
    Path(__file__).parent / MODEL_CANDIDATES[0],
)
TRAINED_WITH_SKLEARN = "1.2.2"

POSITIVE_EXAMPLE = (
    "This film was a wonderful surprise. The acting is excellent, the story is "
    "moving, and I loved every minute of it. Highly recommend."
)
NEGATIVE_EXAMPLE = (
    "A complete waste of time. The plot is boring, the acting is terrible and "
    "the ending is stupid. I regret watching this awful movie."
)

st.set_page_config(page_title="Review Sentiment", page_icon="🎟️", layout="centered")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --bg: #EEF1F6;
  --ink: #14213D;
  --muted: #5B6783;
  --line: #D5DBE6;
  --card: #FFFFFF;
  --pos: #1B8F7E;
  --pos-soft: #DDF3EE;
  --neg: #C8334B;
  --neg-soft: #FADDE2;
}

/* Force one readable palette, even when the browser is in dark mode */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: var(--bg) !important; }
[data-testid="stSidebar"] { background: #E3E8F1 !important; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div { font-family: 'IBM Plex Sans', sans-serif; }
.stApp p, .stApp li, .stApp label, .stApp .stMarkdown, [data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"], [data-testid="stSidebar"] * { color: var(--ink); }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
.block-container { padding-top: 2.2rem; max-width: 820px; }

.app-title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
  font-size: 2.6rem; line-height: 1.1; color: var(--ink); margin: 0 0 .4rem 0; letter-spacing: -0.02em; }
.app-sub { color: var(--muted); font-size: 1.05rem; margin-bottom: 1.4rem; max-width: 56ch; }

/* Tabs */
button[data-baseweb="tab"] p { font-weight: 500; font-size: 1rem; color: var(--muted); }
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--ink); font-weight: 600; }
div[data-baseweb="tab-highlight"] { background-color: var(--ink) !important; }

/* Inputs */
textarea, input { background: var(--card) !important; color: var(--ink) !important; border-radius: 10px !important; }
div[data-baseweb="textarea"], div[data-baseweb="base-input"] { background: var(--card) !important; border-radius: 10px !important; }
[data-testid="stFileUploader"] section { background: var(--card); border: 1px dashed #AEB8CC; border-radius: 12px; }
[data-testid="stFileUploader"] section * { color: var(--ink) !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
  border-radius: 10px; font-weight: 600; border: 1px solid var(--ink);
  background: var(--card); color: var(--ink); padding: .5rem 1.1rem; transition: background .15s, color .15s; }
.stButton > button:hover, .stDownloadButton > button:hover { background: #E3E8F1; color: var(--ink); border-color: var(--ink); }
.stButton > button[kind="primary"] { background: var(--ink); color: #fff; }
.stButton > button[kind="primary"] p { color: #fff !important; }
.stButton > button[kind="primary"]:hover { background: #22345F; color: #fff; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline: 3px solid #7C9CF0; outline-offset: 2px; }

/* The result: a ticket stub */
.ticket { display: flex; background: var(--card); border: 1px solid var(--line);
  border-radius: 16px; margin: 1.2rem 0 1rem 0; position: relative; }
.ticket .main { flex: 1; padding: 1.5rem 1.7rem; min-width: 0; }
.ticket .verdict { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
  font-size: 2rem; line-height: 1.1; margin: 0 0 1rem 0; }
.ticket .stub { width: 190px; padding: 1.5rem 1rem; border-left: 2px dashed #B9C2D6;
  display: flex; flex-direction: column; justify-content: center; align-items: center; position: relative; }
.ticket .stub::before, .ticket .stub::after { content: ""; position: absolute; left: -12px; width: 22px; height: 22px;
  border-radius: 50%; background: var(--bg); border: 1px solid var(--line); }
.ticket .stub::before { top: -12px; }
.ticket .stub::after { bottom: -12px; }
.ticket .big { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 2.8rem; line-height: 1; }
.ticket .small { color: var(--muted); font-size: .9rem; margin-top: .35rem; }
.ticket.pos .verdict, .ticket.pos .big { color: var(--pos); }
.ticket.pos .stub { background: var(--pos-soft); border-radius: 0 16px 16px 0; }
.ticket.neg .verdict, .ticket.neg .big { color: var(--neg); }
.ticket.neg .stub { background: var(--neg-soft); border-radius: 0 16px 16px 0; }

.bar-row { display: flex; align-items: center; gap: .8rem; margin: .45rem 0; font-size: .95rem; }
.bar-row .name { width: 4.8rem; color: var(--ink); }
.bar-row .track { flex: 1; height: 10px; background: #E6EAF2; border-radius: 99px; overflow: hidden; }
.bar-row .fill { height: 100%; border-radius: 99px; }
.bar-row .pct { width: 3.4rem; text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.fill.pos { background: var(--pos); } .fill.neg { background: var(--neg); }

/* Word chips */
.chips { display: flex; flex-wrap: wrap; gap: .5rem; margin: .4rem 0 .2rem 0; }
.chip { padding: .3rem .8rem; border-radius: 99px; font-size: .92rem; font-weight: 500; }
.chip.pos { background: var(--pos-soft); color: #0F6B5D; }
.chip.neg { background: var(--neg-soft); color: #8E1F33; }
.chip.neu { background: #E6EAF2; color: var(--muted); }
.chip small { opacity: .75; margin-left: .35rem; font-weight: 400; }

.flow { display: grid; gap: .6rem; margin-top: .6rem; }
.flow .step { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: .8rem 1rem; }
.flow .step b { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.05rem; }
.flow code { background: #E9EDF5; color: var(--ink); padding: .1rem .4rem; border-radius: 6px; }
.mono-box { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: .7rem .9rem;
  font-size: .92rem; color: var(--ink); word-wrap: break-word; }

[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: .7rem 1rem; }
[data-testid="stMetricValue"] { color: var(--ink); }
[data-testid="stExpander"] { background: var(--card); border: 1px solid var(--line); border-radius: 12px; }

@media (max-width: 640px) {
  .app-title { font-size: 2rem; }
  .ticket { flex-direction: column; }
  .ticket .stub { width: auto; border-left: none; border-top: 2px dashed #B9C2D6; border-radius: 0 0 16px 16px !important; }
  .ticket .stub::before, .ticket .stub::after { display: none; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Loading: NLTK data and the pickle
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Preparing language tools…")
def load_text_tools():
    """Download NLTK data once (stop words + WordNet) and return the helpers."""
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)
    lemmatizer = WordNetLemmatizer()
    return frozenset(stopwords.words("english")), lru_cache(maxsize=None)(lemmatizer.lemmatize)


def _unpack(artifacts):
    return artifacts["Model"], artifacts["BOW"], artifacts["LE"]


@st.cache_resource(show_spinner="Loading model (about 100 MB)…")
def load_from_path(path: str):
    return _unpack(joblib.load(path))


@st.cache_resource(show_spinner="Loading model…")
def load_from_bytes(raw: bytes):
    return _unpack(joblib.load(io.BytesIO(raw)))


def get_artifacts():
    """Use the .pkl next to app.py, or let the user upload it in the sidebar."""
    try:
        if MODEL_FILE.exists():
            return load_from_path(str(MODEL_FILE))
        uploaded = st.sidebar.file_uploader("Upload sentiment_analysis_ro.pkl", type=["pkl", "joblib"])
        if uploaded is None:
            st.info("Put `sentiment_analysis_ro.pkl` (or `sentiment_analysis_ro_1.pkl`) in the same folder as `app.py`, or upload it in the sidebar.")
            st.stop()
        return load_from_bytes(uploaded.getvalue())
    except Exception as exc:  # version mismatch is the usual cause
        st.error(
            f"The model could not be loaded: {exc}\n\n"
            f"It was saved with scikit-learn {TRAINED_WITH_SKLEARN} but this environment has {sklearn.__version__}. "
            f"Install the same version (needs Python 3.8–3.11):\n\n"
            f"`pip install scikit-learn=={TRAINED_WITH_SKLEARN} \"numpy<2\"`"
        )
        st.stop()


STOP_WORDS, lemmatize = load_text_tools()
model, bow, label_encoder = get_artifacts()

# Class names in the same order as model.predict_proba columns
_classes = model.classes_
if np.issubdtype(_classes.dtype, np.number):
    CLASS_NAMES = [str(c) for c in label_encoder.inverse_transform(_classes.astype(int))]
else:
    CLASS_NAMES = [str(c) for c in _classes]
POS_IDX = CLASS_NAMES.index("positive")
NEG_IDX = CLASS_NAMES.index("negative")
VOCAB = bow.vocabulary_
IMPORTANCE = model.feature_importances_


# --------------------------------------------------------------------------- #
# Feature engineering + prediction
# --------------------------------------------------------------------------- #
def preprocess(text: str) -> str:
    """Letters only -> lowercase -> drop stop words -> lemmatize."""
    words = re.sub(r"[^a-zA-Z]", " ", str(text)).lower().split()
    return " ".join(lemmatize(w) for w in words if w not in STOP_WORDS)


def predict_proba(texts):
    cleaned = [preprocess(t) for t in texts]
    X = bow.transform(cleaned)
    return model.predict_proba(X), cleaned, X


def explain_words(cleaned: str, top_n: int = 8):
    """For the most influential known words, ask the model how each one leans on its own."""
    hits = [(w, VOCAB[w]) for w in set(cleaned.split()) if w in VOCAB]
    hits.sort(key=lambda t: IMPORTANCE[t[1]], reverse=True)
    hits = hits[:top_n]
    if not hits:
        return []
    single = csr_matrix(
        (np.ones(len(hits)), ([i for i in range(len(hits))], [col for _, col in hits])),
        shape=(len(hits), len(VOCAB)),
    )
    p_pos = model.predict_proba(single)[:, POS_IDX]
    return [(word, float(p)) for (word, _), p in zip(hits, p_pos)]


def bar(name: str, value: float, tone: str) -> str:
    return (
        f'<div class="bar-row"><span class="name">{name}</span>'
        f'<span class="track"><span class="fill {tone}" style="display:block;width:{value * 100:.1f}%"></span></span>'
        f'<span class="pct">{value * 100:.1f}%</span></div>'
    )


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### Model details")
    st.write(f"**Classifier:** Random Forest, {model.n_estimators} trees")
    st.write(f"**Features:** {model.n_features_in_:,} word counts")
    st.write(f"**Classes:** {', '.join(CLASS_NAMES)}")
    st.caption(f"Trained with scikit-learn {TRAINED_WITH_SKLEARN}; running {sklearn.__version__}.")

# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.markdown('<h1 class="app-title">Is this review positive or negative?</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-sub">Paste a movie review and the model will tell you how it reads, '
    "or score a whole CSV of reviews at once.</div>",
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_how = st.tabs(["Single review", "Score a CSV", "How it works"])

# ----------------------------- Single review ------------------------------- #
with tab_single:
    if "review_text" not in st.session_state:
        st.session_state.review_text = ""

    def _set_text(value: str):
        st.session_state.review_text = value

    c1, c2, _ = st.columns([1.3, 1.3, 2])
    c1.button("Use a positive example", on_click=_set_text, args=(POSITIVE_EXAMPLE,))
    c2.button("Use a negative example", on_click=_set_text, args=(NEGATIVE_EXAMPLE,))

    review = st.text_area(
        "Your review",
        key="review_text",
        height=170,
        placeholder="Type or paste a movie review here…",
    )
    analyze = st.button("Analyze review", type="primary")

    if analyze:
        if not review.strip():
            st.warning("Write or paste a review first.")
        else:
            proba, cleaned_list, X = predict_proba([review])
            p, cleaned = proba[0], cleaned_list[0]
            winner = int(p.argmax())
            tone = "pos" if winner == POS_IDX else "neg"
            verdict = "Positive review" if tone == "pos" else "Negative review"

            st.markdown(
                f"""
                <div class="ticket {tone}">
                  <div class="main">
                    <div class="verdict">{verdict}</div>
                    {bar("Positive", p[POS_IDX], "pos")}
                    {bar("Negative", p[NEG_IDX], "neg")}
                  </div>
                  <div class="stub">
                    <div class="big">{p[winner] * 100:.0f}%</div>
                    <div class="small">confidence</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            known = int(X.nnz)
            if known == 0:
                st.warning(
                    "None of the words in this text are in the model's vocabulary, "
                    "so this result is a guess. Try a longer English review."
                )

            words = explain_words(cleaned)
            if words:
                st.markdown("**Words the model reacts to most**")
                chips = ""
                for w, p_word in words:
                    if abs(p_word - 0.5) < 0.05:
                        tone_w, lean = "neu", "neutral"
                    elif p_word > 0.5:
                        tone_w, lean = "pos", f"{p_word * 100:.0f}% positive"
                    else:
                        tone_w, lean = "neg", f"{(1 - p_word) * 100:.0f}% negative"
                    chips += f'<span class="chip {tone_w}">{html.escape(w)}<small>{lean}</small></span>'
                st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
                st.caption(
                    "Each word is ranked by how much the forest relies on it. The label shows which way "
                    "the model leans when it sees that word alone."
                )

            with st.expander("See what the model received"):
                st.markdown("**Cleaned text** (letters only, no stop words, lemmatized)")
                st.markdown(f'<div class="mono-box">{html.escape(cleaned) or "—"}</div>', unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Words typed", len(re.findall(r"[A-Za-z]+", review)))
                m2.metric("Words after cleaning", len(cleaned.split()))
                m3.metric("Words the model knows", known)

# ------------------------------ Batch scoring ------------------------------ #
with tab_batch:
    st.markdown("Upload a CSV that has a column of review text.")
    file = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")

    df = None
    if file is not None:
        try:
            df = pd.read_csv(file)
        except Exception as exc:
            st.error(f"That file could not be read as a CSV: {exc}")
        else:
            if df.empty:
                st.warning("The file has no rows.")
                df = None

    if df is not None:
        default_col = next((i for i, c in enumerate(df.columns) if str(c).lower() == "review"), 0)
        col_a, col_b = st.columns(2)
        text_col = col_a.selectbox("Column with the review text", df.columns, index=default_col)
        n_rows = col_b.number_input("Rows to score", 1, len(df), min(len(df), 1000), step=100)
        st.caption(f"{len(df):,} rows in the file. Scoring many rows takes a little while.")

        if st.button("Score reviews", type="primary"):
            subset = df.head(int(n_rows)).copy()
            texts = subset[text_col].fillna("").astype(str).tolist()
            probs, progress = [], st.progress(0.0, text="Scoring…")
            for start in range(0, len(texts), 500):
                chunk_probs, _, _ = predict_proba(texts[start:start + 500])
                probs.append(chunk_probs)
                progress.progress(min((start + 500) / len(texts), 1.0), text="Scoring…")
            progress.empty()
            P = np.vstack(probs)

            out = subset.copy()
            out["predicted_sentiment"] = [CLASS_NAMES[i] for i in P.argmax(axis=1)]
            out["confidence"] = P.max(axis=1).round(4)
            out["positive_probability"] = P[:, POS_IDX].round(4)
            st.session_state.batch_result = out

    if "batch_result" in st.session_state:
        out = st.session_state.batch_result
        counts = out["predicted_sentiment"].value_counts()
        m1, m2, m3 = st.columns(3)
        m1.metric("Reviews scored", f"{len(out):,}")
        m2.metric("Positive", f"{int(counts.get('positive', 0)):,}")
        m3.metric("Negative", f"{int(counts.get('negative', 0)):,}")

        if "sentiment" in out.columns:
            match = (out["sentiment"].astype(str).str.lower() == out["predicted_sentiment"]).mean()
            st.caption(f"This file also has a `sentiment` column: the model matches it on {match * 100:.1f}% of rows.")

        st.dataframe(out.head(200))
        st.download_button(
            "Download results as CSV",
            out.to_csv(index=False).encode("utf-8"),
            file_name="sentiment_results.csv",
            mime="text/csv",
        )

# ------------------------------- Explanation ------------------------------- #
with tab_how:
    st.markdown("Every review goes through the same steps the model was trained with.")
    st.markdown(
        """
        <div class="flow">
          <div class="step"><b>1. Clean the text</b><br>Keep letters only and lowercase everything, so
            <code>"Great!!"</code> becomes <code>great</code>.</div>
          <div class="step"><b>2. Remove stop words</b><br>Common words like <code>the</code>, <code>and</code>
            and <code>not</code> are dropped (NLTK's English list).</div>
          <div class="step"><b>3. Lemmatize</b><br>Plurals are reduced to a base form, so
            <code>movies</code> becomes <code>movie</code>.</div>
          <div class="step"><b>4. Count words (bag of words)</b><br>A <code>CountVectorizer</code> turns the text into
            counts for the 5,000 most common words in the training reviews.</div>
          <div class="step"><b>5. Predict</b><br>A Random Forest of 100 decision trees votes. The share of votes
            for each class is the probability you see.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "This model only counts words, so it can misread sarcasm and negation "
        "(\"not good\" loses its \"not\" at step 2). It is a learning project, not a production classifier."
    )
