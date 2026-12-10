import html
import json
import re
from pathlib import Path
from string import Template

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.feature import hog, local_binary_pattern

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
IMG_SIZE = 128   # must match the flowers notebook (part_b_images_v2)

st.set_page_config(page_title="ML Model", page_icon="📈", layout="wide")

# ------------------------------------------------------------------ styling
CSS = Template("""
<style>
.stApp { background: $beige; color: $ink; }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 1180px; }
[data-testid="stSidebar"] { background: $beige_dark; }
[data-testid="stSidebar"] * { color: $ink; }

.hero { background: linear-gradient(135deg, $burgundy_dark 0%, $burgundy 100%);
        color: $beige; padding: 30px 36px; border-radius: 14px; margin-bottom: 22px;
        box-shadow: 0 8px 22px rgba(90, 18, 40, 0.28); }
.hero-title { font-family: Georgia, 'Times New Roman', serif; font-size: 2.1rem;
              font-weight: 700; letter-spacing: 0.01em; color: $beige; }
.hero-sub { margin-top: 6px; color: #E8D9C4; font-size: 1.02rem; }

.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 2px solid $tan; }
.stTabs [data-baseweb="tab"] { height: 46px; padding: 0 20px; background: transparent;
        border-radius: 10px 10px 0 0; }
.stTabs [data-baseweb="tab"] p { color: $burgundy_dark; font-weight: 600; margin: 0; }
.stTabs [aria-selected="true"] { background: $burgundy; }
.stTabs [aria-selected="true"] p { color: $beige !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { background: transparent; }

.section-title { font-family: Georgia, 'Times New Roman', serif; color: $burgundy;
                 font-size: 1.55rem; font-weight: 700; margin: 14px 0 2px 0; }
.section-sub { color: #6B5A5F; margin-bottom: 16px; }

[data-testid="stWidgetLabel"] p { color: $burgundy_dark; font-weight: 600; }
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div, .stTextArea textarea {
        background: #FFFBF5; border: 1px solid $tan; border-radius: 8px; color: $ink; }
.stTextArea textarea { unicode-bidi: plaintext; text-align: start; font-size: 1rem; }
[data-testid="stFileUploader"] section { background: #FFFBF5; border: 1.5px dashed $tan;
        border-radius: 10px; }

.stButton > button { width: 100%; background: $burgundy; color: $beige; border: none;
        border-radius: 8px; padding: 0.6rem 1.2rem; font-weight: 600; letter-spacing: 0.02em; }
.stButton > button:hover { background: $burgundy_dark; color: #FFFFFF; }
.stButton > button:disabled { background: #CDBFAE; color: #FFFFFF; }
.st-key-ex_spam button, .st-key-ex_ham button, .st-key-ex_pos button, .st-key-ex_neg button {
        background: transparent; color: $burgundy; border: 1.5px solid $burgundy; }
.st-key-ex_spam button:hover, .st-key-ex_ham button:hover,
.st-key-ex_pos button:hover, .st-key-ex_neg button:hover { background: $burgundy; color: $beige; }

.result { background: #FFFBF5; border-left: 6px solid $burgundy; border-radius: 10px;
          padding: 20px 24px; box-shadow: 0 3px 12px rgba(46, 35, 38, 0.08); margin-bottom: 14px; }
.result-label { text-transform: uppercase; letter-spacing: 0.1em; font-size: 0.74rem; color: #8A7A6A; }
.result-value { font-family: Georgia, 'Times New Roman', serif; font-size: 2.2rem;
                font-weight: 700; color: $burgundy; margin: 2px 0 4px 0; }
.result-note { color: #5C4B50; font-size: 0.93rem; }
.result-empty { background: transparent; border: 1.5px dashed $tan; border-radius: 10px;
                padding: 28px 24px; color: #8A7A6A; text-align: center; }

.badge { display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: 0.78rem;
         font-weight: 700; letter-spacing: 0.05em; vertical-align: middle; margin-left: 8px; }
.badge-bad { background: $burgundy; color: $beige; }
.badge-good { background: #5B6B3A; color: $beige; }

.card { background: #FFFBF5; border: 1px solid #E2D3BA; border-radius: 12px; padding: 14px 20px; }
.bar-row { display: flex; align-items: center; gap: 12px; margin: 8px 0; }
.bar-label { width: 100px; font-size: 0.92rem; }
.bar-track { flex: 1; background: $beige_dark; border-radius: 999px; height: 12px; overflow: hidden; }
.bar-fill { height: 100%; background: $tan; border-radius: 999px; }
.bar-fill.top { background: $burgundy; }
.bar-val { width: 58px; text-align: right; font-size: 0.86rem; color: #5C4B50; }

.chip { display: inline-block; background: $beige_dark; color: $burgundy_dark; border-radius: 999px;
        padding: 3px 12px; font-size: 0.8rem; margin: 2px 6px 2px 0; }
.metrics { width: 100%; border-collapse: collapse; font-size: 0.93rem; }
.metrics th { background: $burgundy; color: $beige; text-align: left; padding: 8px 12px; }
.metrics td { padding: 8px 12px; border-bottom: 1px solid #E2D3BA; background: #FFFBF5; }
.footer { text-align: center; color: #8A7A6A; font-size: 0.85rem; margin-top: 34px; padding-top: 14px;
          border-top: 1px solid #E2D3BA; }
</style>
""").substitute(
    burgundy="#7B1E3A", burgundy_dark="#5A1228", beige="#F5EFE6",
    beige_dark="#E9DDC9", tan="#B08D57", ink="#2E2326",
)
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------- UI helpers
def esc(value):
    return html.escape(str(value))


def section(title, subtitle):
    st.markdown(f'<div class="section-title">{esc(title)}</div>'
                f'<div class="section-sub">{esc(subtitle)}</div>', unsafe_allow_html=True)


def result_card(label, value, note="", badge=None):
    badge_html = f'<span class="badge badge-{badge[1]}">{esc(badge[0])}</span>' if badge else ""
    note_html = f'<div class="result-note">{note}</div>' if note else ""
    st.markdown(f'<div class="result"><div class="result-label">{esc(label)}</div>'
                f'<div class="result-value">{esc(value)}{badge_html}</div>{note_html}</div>',
                unsafe_allow_html=True)


def empty_card(text):
    st.markdown(f'<div class="result-empty">{esc(text)}</div>', unsafe_allow_html=True)


def chips(items):
    st.markdown("".join(f'<span class="chip">{esc(i)}</span>' for i in items), unsafe_allow_html=True)


def prob_bars(labels, probs):
    top = int(np.argmax(probs))
    rows = ""
    for i, (lab, p) in enumerate(zip(labels, probs)):
        cls = "bar-fill top" if i == top else "bar-fill"
        rows += (f'<div class="bar-row"><div class="bar-label">{esc(str(lab).title())}</div>'
                 f'<div class="bar-track"><div class="{cls}" style="width:{p * 100:.1f}%"></div></div>'
                 f'<div class="bar-val">{p * 100:.1f}%</div></div>')
    st.markdown(f'<div class="card">{rows}</div>', unsafe_allow_html=True)


def metrics_table(headers, rows):
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    st.markdown(f'<table class="metrics"><tr>{head}</tr>{body}</table>', unsafe_allow_html=True)


# ------------------------------------------------------------------ loading
class SoftmaxRegressionScratch:
    """Empty stand-in so that an older sms_softmax_scratch.pkl (a pickled notebook
    object) can still be loaded. Only its W and b are used."""


# Models the dashboard cannot work without
REQUIRED_FILES = {
    "ins_gb": "insurance_gb.pkl",
    "ins_knn": "insurance_knn.pkl",
    "ins_linreg": "insurance_linreg.pkl",
    "ins_imputer": "insurance_imputer.pkl",
    "ins_scaler": "insurance_scaler.pkl",
    "ins_columns": "insurance_columns.pkl",
    "fl_logreg": "flowers_logreg.pkl",
    "fl_knn": "flowers_knn.pkl",
    "fl_voting": "flowers_voting.pkl",
    "fl_kmeans": "flowers_kmeans.pkl",
    "fl_mapping": "flowers_kmeans_mapping.pkl",
    "fl_scaler": "flowers_scaler.pkl",
    "fl_pca": "flowers_pca.pkl",
    "fl_classes": "flowers_classes.pkl",
    "sms_logreg": "sms_logreg.pkl",
    "sms_svm": "sms_svm.pkl",
    "sms_tfidf": "sms_tfidf.pkl",
    "sms_stop": "sms_stopwords.pkl",
    "ar_logreg": "arabic_tweets_logreg.pkl",
    "ar_svm": "arabic_tweets_svm.pkl",
    "ar_tfidf": "arabic_tweets_tfidf.pkl",
    "ar_stop": "arabic_tweets_stopwords.pkl",
}

# Bonus models: if a file is missing, that model is simply not offered in the menu
OPTIONAL_FILES = {
    "ins_voting": "insurance_voting.pkl",
    "ins_scratch": "insurance_linreg_scratch.pkl",
    "fl_rf": "flowers_rf.pkl",
    "fl_scratch": "flowers_softmax_scratch.pkl",
    "sms_nb": "sms_nb.pkl",
    "sms_voting": "sms_voting.pkl",
    "sms_rf": "sms_rf.pkl",
    "sms_scratch": "sms_softmax_scratch.pkl",
    "ar_nb": "arabic_nb.pkl",
    "ar_voting": "arabic_voting.pkl",
    "ar_rf": "arabic_random_forest.pkl",
}


@st.cache_resource
def load_models():
    models = {key: joblib.load(MODELS_DIR / name) for key, name in REQUIRED_FILES.items()}
    models["sms_stop"] = set(models["sms_stop"])
    models["ar_stop"] = set(models["ar_stop"])

    skipped = []
    for key, name in OPTIONAL_FILES.items():
        try:
            models[key] = joblib.load(MODELS_DIR / name)
        except Exception:
            skipped.append(name)

    # An old SMS scratch file may be a pickled object: keep only its weights
    if "sms_scratch" in models and not isinstance(models["sms_scratch"], dict):
        obj = models["sms_scratch"]
        models["sms_scratch"] = {"W": obj.W, "b": obj.b}

    models["_skipped"] = skipped
    metrics_file = MODELS_DIR / "metrics.json"
    models["_metrics"] = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    return models


try:
    M = load_models()
except FileNotFoundError as e:
    st.error(f"Missing model file: {e.filename}. Run the notebooks first so that the models/ folder is filled.")
    st.stop()


# Menu name -> key in M. A model shows up only if its file was loaded.
INS_MODELS = {
    "Gradient Boosting": "ins_gb",
    "KNN Regressor": "ins_knn",
    "Linear Regression": "ins_linreg",
    "Voting (Linear + KNN)": "ins_voting",
    "Linear Regression (from scratch)": "ins_scratch",
}
FLOWER_MODELS = {
    "Voting": "fl_voting",
    "Logistic Regression": "fl_logreg",
    "KNN": "fl_knn",
    "Random Forest": "fl_rf",
    "Softmax Regression (from scratch)": "fl_scratch",
    "K-Means": "fl_kmeans",
}
SMS_MODELS = {
    "Linear SVM": "sms_svm",
    "Logistic Regression": "sms_logreg",
    "Naive Bayes": "sms_nb",
    "Voting": "sms_voting",
    "Random Forest": "sms_rf",
    "Softmax Regression (from scratch)": "sms_scratch",
}
ARABIC_MODELS = {
    "Linear SVM": "ar_svm",
    "Logistic Regression": "ar_logreg",
    "Naive Bayes": "ar_nb",
    "Voting": "ar_voting",
    "Random Forest": "ar_rf",
}


def available(menu):
    """Return {name: key} for the models whose files were loaded."""
    return {name: key for name, key in menu.items() if key in M}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def metric_rows(section_name, headers, rows):
    """Use the table saved by the notebooks (models/metrics.json) when it exists."""
    saved = M["_metrics"].get(section_name)
    if saved:
        return saved["headers"], saved["rows"]
    return headers, rows


# ------------------------------------------------------- Part A: insurance
def predict_insurance(age, bmi, children, sex, smoker, region, key):
    columns = M["ins_columns"]
    row = {col: 0 for col in columns}
    row["age"] = age
    row["bmi"] = bmi
    row["children"] = children
    if sex == "male":
        row["sex_male"] = 1
    if smoker == "yes":
        row["smoker_yes"] = 1
    if region != "northeast":
        row["region_" + region] = 1
    new_df = pd.DataFrame([row], columns=columns)
    x = M["ins_scaler"].transform(M["ins_imputer"].transform(new_df))
    if key == "ins_scratch":
        p = M["ins_scratch"]
        return float(x[0] @ np.asarray(p["w"]) + float(p["b"]))
    return float(M[key].predict(x)[0])


# --------------------------------------------------------- Part B: flowers
# This feature code must stay identical to extract_features in part_b_images_v2.ipynb
def hist_norm(h):
    return h / (h.sum() + 1e-8)


def hsv_hist(hsv):
    out = []
    for c, (bins, rng) in enumerate([(32, [0, 180]), (16, [0, 256]), (16, [0, 256])]):
        out.append(hist_norm(cv2.calcHist([hsv], [c], None, [bins], rng).flatten()))
    return np.concatenate(out)


def masked_hsv_hist(hsv, mask):
    out = []
    for c, (bins, rng) in enumerate([(32, [0, 180]), (16, [0, 256]), (16, [0, 256])]):
        out.append(hist_norm(cv2.calcHist([hsv], [c], mask, [bins], rng).flatten()))
    return np.concatenate(out)


def shape_centre_features(gray, hsv, keep):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (min(h, w) / 2)   # 0 at centre, 1 at edge
    # 8 rings: average brightness from the centre outwards
    ring = [gray[(r >= a) & (r < a + 0.125)].mean() / 255 for a in np.arange(0, 1.0, 0.125)]
    # centre stats: a sunflower has a big dark brown disc
    centre = r < 0.3
    v = hsv[..., 2]
    cstats = [v[centre].mean() / 255, v[centre].std() / 255,
              (v[centre] < 80).mean(), hsv[..., 1][centre].mean() / 255]
    # shape of the biggest flower-coloured blob
    m = cv2.morphologyEx(keep.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        per = cv2.arcLength(c, True) + 1e-8
        hull = cv2.contourArea(cv2.convexHull(c)) + 1e-8
        shape = [area / (h * w), 4 * np.pi * area / per ** 2, area / hull]
    else:
        shape = [0.0, 0.0, 0.0]
    return np.array(ring + cstats + shape, dtype=np.float64)


def extra_features(img, gray, hsv):
    hch, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (hch >= 35) & (hch <= 85) & (s > 40)    # leaves and grass
    keep = (~green) & (v > 40)                       # flower-like pixels
    if keep.mean() < 0.02:                           # nothing left: use all pixels
        keep = np.ones_like(keep)
    mask = keep.astype(np.uint8) * 255
    feats = [masked_hsv_hist(hsv, mask),             # 64: colours without leaves
             [green.mean(), keep.mean()]]            # 2: how much green and flower
    lbp2 = local_binary_pattern(gray, P=16, R=2, method="uniform")
    feats.append(hist_norm(np.bincount(lbp2.astype(int).ravel(), minlength=18).astype(float)))  # 18: bigger texture
    feats.append(shape_centre_features(gray, hsv, keep))   # 15: centre brightness and outline
    return np.concatenate([np.ravel(f) for f in feats])


def extract_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, w = gray.shape
    feats = []

    # HOG: edges and shape
    feats.append(hog(gray, orientations=9, pixels_per_cell=(16, 16),
                     cells_per_block=(2, 2), block_norm="L2-Hys"))

    # RGB colour histogram
    for c in range(3):
        feats.append(hist_norm(cv2.calcHist([img], [c], None, [16], [0, 256]).flatten()))

    # HSV histogram: whole image, then centre only
    feats.append(hsv_hist(hsv))
    feats.append(hsv_hist(hsv[h // 4:3 * h // 4, w // 4:3 * w // 4]))

    # Colour moments in HSV
    pix = hsv.reshape(-1, 3).astype(np.float32)
    mean, std = pix.mean(axis=0), pix.std(axis=0)
    skew = ((pix - mean) ** 3).mean(axis=0) / (std ** 3 + 1e-8)
    feats += [mean / 255, std / 255, skew]

    # LBP texture histogram
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    feats.append(hist_norm(np.bincount(lbp.astype(int).ravel(), minlength=10).astype(float)))

    # Spatial colour layout: mean HSV on a 4x4 grid
    grid = cv2.resize(hsv, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255
    feats.append(grid)

    # h) Flower-only colours (green leaves removed) and larger-scale texture
    feats.append(extra_features(img, gray, hsv))

    return np.concatenate(feats)


def predict_flower(pil_image, key):
    """Return (flower name, class probabilities or None, k-means cluster or None)."""
    img = np.array(pil_image.convert("RGB"), dtype=np.uint8)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    feat = extract_features(img).reshape(1, -1)
    z = M["fl_pca"].transform(M["fl_scaler"].transform(feat))
    classes = M["fl_classes"]

    if key == "fl_kmeans":
        cluster = int(M["fl_kmeans"].predict(z)[0])
        return classes[int(M["fl_mapping"][cluster])], None, cluster

    if key == "fl_scratch":
        p = M["fl_scratch"]    # the scratch model was trained on standardized PCA features
        z_std = (z - np.asarray(p["mu"])) / np.asarray(p["sd"])
        probs = softmax(z_std @ np.asarray(p["W"]) + np.asarray(p["b"]))[0]
        return classes[int(np.argmax(probs))], probs, None

    model = M[key]
    pred = int(model.predict(z)[0])
    probs = model.predict_proba(z)[0] if hasattr(model, "predict_proba") else None   # hard voting has none
    return classes[pred], probs, None


# ------------------------------------- shared by the two text models (Part C)
def predict_text(vec, key):
    """Return (class 0/1, confidence or None). Class 1 is spam / positive."""
    if key.endswith("_scratch"):
        probs = softmax(vec.toarray() @ np.asarray(M[key]["W"]) + np.asarray(M[key]["b"]))[0]
        return int(np.argmax(probs)), float(probs.max())
    model = M[key]
    label = int(model.predict(vec)[0])
    confidence = float(model.predict_proba(vec)[0].max()) if hasattr(model, "predict_proba") else None
    return label, confidence


# ------------------------------------------------------ Part C: SMS (English)
def clean_sms(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(w for w in text.split() if w not in M["sms_stop"])


def predict_sms(text, key):
    cleaned = clean_sms(text)
    if not cleaned:
        return None, cleaned, None
    label, confidence = predict_text(M["sms_tfidf"].transform([cleaned]), key)
    return ("Spam" if label == 1 else "Ham"), cleaned, confidence


# ------------------------------------------------ Part C bonus: Arabic tweets
LOOKALIKES = str.maketrans({
    "\u06cc": "\u064a",  # Farsi yeh -> Arabic yeh
    "\u06a9": "\u0643",  # Farsi kaf -> Arabic kaf
    "\u0678": "\u0626",  # high hamza yeh -> yeh with hamza
    "\u06c1": "\u0647",  # heh goal -> heh
    "\u06be": "\u0647",  # heh doachashmee -> heh
    "\u06c0": "\u0647",  # heh with yeh above -> heh
})


def normalize_arabic(text):
    text = str(text).lower()
    text = text.translate(LOOKALIKES)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)               # diacritics
    text = text.replace("\u0640", "")                                # tatweel
    text = re.sub(r"[\u0623\u0625\u0622\u0671]", "\u0627", text)     # alef forms
    text = text.replace("\u0649", "\u064a")                          # alef maksura
    return text


def clean_arabic(text):
    text = normalize_arabic(text)
    text = re.sub(r"[^\u0621-\u064A\s]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return " ".join(w for w in text.split() if w not in M["ar_stop"])


def predict_arabic(text, key):
    cleaned = clean_arabic(text)
    if not cleaned:
        return None, cleaned, None
    label, confidence = predict_text(M["ar_tfidf"].transform([cleaned]), key)
    return ("Positive" if label == 1 else "Negative"), cleaned, confidence


# ------------------------------------------------------------ example texts
SPAM_EXAMPLE = "WINNER!! You have won a prize. Call 09061701461 now to claim!"
HAM_EXAMPLE = "Hey, are we still meeting for lunch tomorrow?"
POS_EXAMPLE = "\u062e\u062f\u0645\u0629 \u0645\u0645\u062a\u0627\u0632\u0629 \u0631\u0628\u0646\u0627 \u064a\u0639\u0637\u064a\u0643\u0645 \u0627\u0644\u0639\u0627\u0641\u064a\u0629"
NEG_EXAMPLE = "\u0647\u0630\u0627 \u0633\u064a\u0621 \u062c\u062f\u0627 \u0648\u0644\u0627 \u064a\u0639\u062c\u0628\u0646\u064a"


def set_text(key, value):
    st.session_state[key] = value


# --------------------------------------------------------------------- page
st.markdown(
    '<div class="hero"><div class="hero-title">Machine Learning Models</div>'
    '<div class="hero-sub">Insurance cost estimation &nbsp;·&nbsp; Flower recognition '
    '&nbsp;·&nbsp; SMS spam filtering &nbsp;·&nbsp; Arabic sentiment analysis</div></div>',
    unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### About")
    st.write("Four tasks, every model we trained. All models are loaded from the `models/` "
             "folder, and nothing is retrained here.")
    st.markdown("**Datasets**")
    st.write("Medical Insurance Cost (Kaggle)  \nFlowers Recognition (Kaggle)  \n"
             "SMS Spam Collection (UCI)  \nAJGT Arabic tweets")
    st.markdown("**Pipeline**")
    st.write("Each input goes through the same preprocessing as in training: "
             "imputer and scaler, HOG, colour and texture features with PCA, TF-IDF.")
    if M["_skipped"]:
        st.markdown("**Not found in models/**")
        st.caption(", ".join(M["_skipped"]) + ". Save them from the notebooks to add these models.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Insurance Cost", "Flower Recognition", "SMS Spam Filter", "Arabic Sentiment"])

# ------------------------------------------------------------- tab 1: numbers
with tab1:
    section("Insurance cost estimator", "Enter a person's details to estimate the yearly medical insurance charges.")
    ins_menu = available(INS_MODELS)
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", min_value=18, max_value=100, value=30, key="age")
        bmi = c2.number_input("BMI", min_value=10.0, max_value=60.0, value=27.5, step=0.1, key="bmi")
        children = c1.number_input("Children", min_value=0, max_value=10, value=1, key="children")
        sex = c2.selectbox("Sex", ["male", "female"], key="sex")
        smoker = c1.selectbox("Smoker", ["no", "yes"], key="smoker")
        region = c2.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"], key="region")
        model_a = st.selectbox("Model", list(ins_menu), key="model_a")
        go_ins = st.button("Estimate charges", key="btn_ins")
    with right:
        if go_ins:
            value = predict_insurance(age, bmi, children, sex, smoker, region, ins_menu[model_a])
            result_card("Estimated yearly charges", f"${value:,.2f}", note=f"Model: {esc(model_a)}")
            chips([f"Age {age}", f"BMI {bmi}", f"{children} children", sex.title(),
                   "Smoker" if smoker == "yes" else "Non-smoker", region.title()])
        else:
            empty_card("Your estimate will appear here.")
    with st.expander("Model performance on the test set"):
        headers, rows = metric_rows(
            "insurance", ["Model", "MAE", "RMSE", "R²"],
            [["Gradient Boosting", "2,506.16", "4,623.07", "0.875"],
             ["KNN Regressor (k=3)", "3,270.54", "5,451.26", "0.826"],
             ["Linear Regression", "4,041.91", "6,162.78", "0.777"]])
        metrics_table(headers, rows)

# -------------------------------------------------------------- tab 2: image
with tab2:
    section("Flower recognition", "Upload a photo of a daisy, dandelion, rose, sunflower or tulip.")
    flower_menu = available(FLOWER_MODELS)
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        model_b = st.selectbox("Model", list(flower_menu), key="model_b")
        upload = st.file_uploader("Upload a flower photo (JPG or PNG)", type=["jpg", "jpeg", "png"], key="upload")
        image = None
        if upload is not None:
            try:
                image = Image.open(upload)
                image.load()
                st.image(image, width=280)
            except Exception:
                image = None
                st.error("This file could not be read as an image.")
        go_flower = st.button("Identify flower", key="btn_flower", disabled=image is None)
    with right:
        if go_flower and image is not None:
            label, probs, cluster = predict_flower(image, flower_menu[model_b])
            if cluster is not None:
                result_card("Predicted flower", label.title(),
                            note=f"Model: K-Means. The image fell in cluster {cluster}, "
                                 f"which is named after its most common flower.")
            else:
                result_card("Predicted flower", label.title(), note=f"Model: {esc(model_b)}")
                if probs is not None:
                    prob_bars(M["fl_classes"], probs)
        else:
            empty_card("Upload an image and press the button to see the prediction.")
    with st.expander("Model performance on the test set"):
        headers, rows = metric_rows(
            "flowers", ["Model", "Accuracy", "Macro F1"],
            [["Voting (soft)", "0.691", "0.684"],
             ["Logistic Regression", "0.657", "0.652"],
             ["KNN (k=10)", "0.594", "0.578"],
             ["K-Means (30 clusters)", "0.443", "0.420"]])
        metrics_table(headers, rows)
        st.caption("These models use hand-made features (HOG, colour and texture), so "
                   "treat the predictions as a demonstration.")

# --------------------------------------------------------------- tab 3: text
with tab3:
    section("SMS spam filter", "Type or paste an English text message and check whether it looks like spam.")
    sms_menu = available(SMS_MODELS)
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        model_c = st.selectbox("Model", list(sms_menu), key="model_c")
        e1, e2 = st.columns(2)
        e1.button("Load a spam example", key="ex_spam", on_click=set_text, args=("sms_text", SPAM_EXAMPLE))
        e2.button("Load a normal message", key="ex_ham", on_click=set_text, args=("sms_text", HAM_EXAMPLE))
        sms = st.text_area("Message", height=140, key="sms_text", placeholder="Type or paste an English SMS message")
        go_sms = st.button("Check message", key="btn_sms")
    with right:
        if go_sms:
            label, cleaned, confidence = predict_sms(sms, sms_menu[model_c])
            if label is None:
                st.warning("Please type a message that contains English words.")
            else:
                note = f"Model: {esc(model_c)}"
                if confidence is not None:
                    note += f" &nbsp;·&nbsp; Confidence: {confidence * 100:.1f}%"
                if label == "Spam":
                    result_card("Prediction", "Spam", note=note, badge=("LIKELY SPAM", "bad"))
                else:
                    result_card("Prediction", "Ham", note=note, badge=("LOOKS NORMAL", "good"))
                st.caption("Text seen by the model after cleaning:")
                st.markdown(f'<div class="card">{esc(cleaned)}</div>', unsafe_allow_html=True)
        else:
            empty_card("The prediction will appear here.")
    with st.expander("Model performance on the test set"):
        headers, rows = metric_rows(
            "sms", ["Model", "Accuracy", "Spam precision", "Spam recall", "Spam F1"],
            [["Logistic Regression", "0.9858", "0.989", "0.898", "0.941"],
             ["Linear SVM", "0.9871", "0.989", "0.908", "0.947"]])
        metrics_table(headers, rows)

# ------------------------------------------------------------- tab 4: Arabic
with tab4:
    section("Arabic tweet sentiment", "Type an Arabic tweet and check whether its sentiment is positive or negative.")
    arabic_menu = available(ARABIC_MODELS)
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        model_d = st.selectbox("Model", list(arabic_menu), key="model_d")
        a1, a2 = st.columns(2)
        a1.button("Load a positive example", key="ex_pos", on_click=set_text, args=("tweet_text", POS_EXAMPLE))
        a2.button("Load a negative example", key="ex_neg", on_click=set_text, args=("tweet_text", NEG_EXAMPLE))
        tweet = st.text_area("Tweet", height=140, key="tweet_text", placeholder="اكتب تغريدة بالعربية هنا")
        go_ar = st.button("Predict sentiment", key="btn_ar")
    with right:
        if go_ar:
            label, cleaned, confidence = predict_arabic(tweet, arabic_menu[model_d])
            if label is None:
                st.warning("Please type a tweet that contains Arabic words.")
            else:
                note = f"Model: {esc(model_d)}"
                if confidence is not None:
                    note += f" &nbsp;·&nbsp; Confidence: {confidence * 100:.1f}%"
                if label == "Positive":
                    result_card("Sentiment", "Positive", note=note, badge=("POSITIVE", "good"))
                else:
                    result_card("Sentiment", "Negative", note=note, badge=("NEGATIVE", "bad"))
                st.caption("Text seen by the model after cleaning:")
                st.markdown(f'<div class="card" dir="rtl">{esc(cleaned)}</div>', unsafe_allow_html=True)
        else:
            empty_card("The prediction will appear here.")
    with st.expander("Model performance on the test set"):
        headers, rows = metric_rows(
            "arabic", ["Model", "Accuracy", "Macro F1"],
            [["Logistic Regression", "0.8185", "0.817"],
             ["Linear SVM", "0.8185", "0.817"],
             ["Naive Bayes (ensemble study)", "0.8370", "0.837"]])
        metrics_table(headers, rows)
        st.caption("Trained on AJGT, 1,800 short Jordanian tweets, so short informal tweets work best.")

st.markdown('<div class="footer">Machine Learning Project &nbsp;·&nbsp; '
            'Models are loaded from the models/ folder and are never retrained</div>', unsafe_allow_html=True)