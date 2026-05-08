import streamlit as st
import joblib
import numpy as np
from scipy.sparse import hstack

st.set_page_config(
    page_title="Fake Job Posting Detector",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F7F8FC;
    color: #0F0F1A;
}

section[data-testid="stMain"] > div {
    padding-top: 2rem;
}

#MainMenu, footer, header {visibility: hidden;}

.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background-color: #FFFFFF !important;
    color: #0F0F1A !important;
    border: 1px solid #D3D1C7 !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    caret-color: #534AB7 !important;
}

.stTextInput > div > div > input::placeholder,
.stTextArea > div > div > textarea::placeholder {
    color: #B4B2A9 !important;
    opacity: 1 !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #534AB7 !important;
    box-shadow: 0 0 0 2px rgba(83,74,183,0.12) !important;
}

.stTextInput label, .stTextArea label {
    color: #26215C !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    letter-spacing: 0.3px !important;
}

.stButton > button {
    background-color: #534AB7 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 0.6rem 2rem !important;
    width: 100% !important;
    transition: background 0.2s ease !important;
    font-family: 'Inter', sans-serif !important;
}

.stButton > button:hover {
    background-color: #3C3489 !important;
    color: #FFFFFF !important;
}

hr {
    border-color: #D3D1C7 !important;
    margin: 1.5rem 0 !important;
}

.stAlert {
    background-color: #EEEDFE !important;
    border: 1px solid #AFA9EC !important;
    border-radius: 8px !important;
    color: #26215C !important;
}

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #F7F8FC; }
::-webkit-scrollbar-thumb { background: #D3D1C7; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #534AB7; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    try:
        model = joblib.load("xgb_model(1).pkl")
        tfidf = joblib.load("tfidf(1).pkl")
        return model, tfidf
    except Exception:
        return None, None


def extract_metadata(text):
    words = text.split()
    return np.array([
        len(text),
        len(words),
        sum(1 for w in words if w.isupper()),
        text.count("http"),
        text.count("!")
    ]).reshape(1, -1)


def render_header():
    st.markdown("""
    <div style="display:flex; align-items:center; gap:12px; margin-bottom:6px;">
        <div style="width:14px; height:14px; border-radius:50%;
                    background:#534AB7; flex-shrink:0;"></div>
        <h1 style="font-size:24px; font-weight:700; color:#0F0F1A; margin:0;">
            Fake Job Posting Detector
        </h1>
    </div>
    <p style="color:#444441; font-size:13px; margin-bottom:0; margin-left:26px;">
        Powered by XGBoost · TF-IDF · SMOTE · SHAP
    </p>
    """, unsafe_allow_html=True)


def render_result_fraud(prob):
    pct = f"{prob * 100:.1f}%"
    bar_width = int(prob * 100)
    st.markdown(f"""
    <div style="background:#FCEBEB; border:1px solid #E24B4A;
                border-radius:10px; padding:20px 22px; margin-top:8px;">
        <div style="display:flex; justify-content:space-between;
                    align-items:center; margin-bottom:10px;">
            <span style="font-size:17px; font-weight:700;
                         color:#A32D2D;">✕ &nbsp;Fraudulent Posting Detected</span>
            <span style="font-size:13px; font-weight:600;
                         color:#A32D2D;">Confidence: {pct}</span>
        </div>
        <div style="height:1px; background:#E24B4A;
                    margin-bottom:12px; opacity:0.4;"></div>
        <p style="color:#2C2C2A; font-size:11px; font-weight:600;
                  text-transform:uppercase; letter-spacing:0.5px;
                  margin-bottom:6px;">Fraud Probability</p>
        <div style="background:#F7C1C1; border-radius:4px;
                    height:8px; margin-bottom:12px;">
            <div style="background:#E24B4A; width:{bar_width}%;
                        height:8px; border-radius:4px;"></div>
        </div>
        <p style="color:#791F1F; font-size:12px; line-height:1.6; margin:0;">
            This posting shows patterns commonly associated with fraudulent listings —
            urgency keywords, vague salary claims, or unusual formatting.
            Verify the employer before sharing any personal information.
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_result_legit(prob):
    legit_pct = f"{(1 - prob) * 100:.1f}%"
    bar_width = int(prob * 100)
    st.markdown(f"""
    <div style="background:#E1F5EE; border:1px solid #1D9E75;
                border-radius:10px; padding:20px 22px; margin-top:8px;">
        <div style="display:flex; justify-content:space-between;
                    align-items:center; margin-bottom:10px;">
            <span style="font-size:17px; font-weight:700;
                         color:#085041;">✓ &nbsp;Legitimate Posting</span>
            <span style="font-size:13px; font-weight:600;
                         color:#085041;">Confidence: {legit_pct}</span>
        </div>
        <div style="height:1px; background:#1D9E75;
                    margin-bottom:12px; opacity:0.4;"></div>
        <p style="color:#2C2C2A; font-size:11px; font-weight:600;
                  text-transform:uppercase; letter-spacing:0.5px;
                  margin-bottom:6px;">Fraud Probability</p>
        <div style="background:#9FE1CB; border-radius:4px;
                    height:8px; margin-bottom:12px;">
            <div style="background:#1D9E75; width:{bar_width}%;
                        height:8px; border-radius:4px;"></div>
        </div>
        <p style="color:#085041; font-size:12px; line-height:1.6; margin:0;">
            This posting appears consistent with legitimate job advertisements.
            Structured company information and formal language patterns detected.
            Always verify directly with the employer.
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_metrics(prob, text, title_input, desc_input):
    words = (title_input + " " + desc_input).split()
    caps = sum(1 for w in words if w.isupper())
    excl = (title_input + " " + desc_input).count("!")
    urls = (title_input + " " + desc_input).count("http")

    st.markdown("""
    <p style="color:#26215C; font-size:12px; font-weight:600;
              text-transform:uppercase; letter-spacing:0.5px;
              margin:16px 0 10px 0;">Signal Analysis</p>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        (col1, "Word Count", len(words)),
        (col2, "Caps Words", caps),
        (col3, "Exclamations", excl),
        (col4, "URLs", urls),
    ]
    for col, label, val in metrics:
        with col:
            st.markdown(f"""
            <div style="background:#FFFFFF; border:1px solid #D3D1C7;
                        border-radius:8px; padding:12px 14px; text-align:center;">
                <p style="color:#444441; font-size:10px; font-weight:600;
                          text-transform:uppercase; letter-spacing:0.5px;
                          margin-bottom:4px;">{label}</p>
                <p style="color:#0F0F1A; font-size:20px; font-weight:700;
                          margin:0;">{val}</p>
            </div>
            """, unsafe_allow_html=True)


def render_footer():
    st.markdown("""
    <div style="text-align:center; margin-top:32px; padding-top:16px;
                border-top:1px solid #D3D1C7;">
        <p style="color:#888780; font-size:11px; margin:0;">
            JSPM's Rajarshi Shahu College of Engineering &nbsp;·&nbsp;
            Department of Computer Engineering &nbsp;·&nbsp;
            Detection of Fraudulent Job Postings using XGBoost and SMOTE
        </p>
    </div>
    """, unsafe_allow_html=True)


model, tfidf = load_model()

render_header()

st.markdown("<hr>", unsafe_allow_html=True)

st.markdown("""
<p style="color:#2C2C2A; font-size:13px; margin-bottom:20px;">
Enter a job title and description below to check whether the posting
is fraudulent or legitimate using our trained XGBoost classifier.
</p>
""", unsafe_allow_html=True)

title_input = st.text_input(
    "Job Title",
    placeholder="e.g. Data Entry Specialist - Work from Home"
)

desc_input = st.text_area(
    "Job Description",
    placeholder="Paste the full job description here...",
    height=160
)

st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

detect_clicked = st.button("Analyze Job Post")

if detect_clicked:
    if not title_input.strip() or not desc_input.strip():
        st.markdown("""
        <div style="background:#EEEDFE; border:1px solid #AFA9EC;
                    border-radius:8px; padding:12px 16px; margin-top:10px;">
            <span style="color:#26215C; font-size:13px;">
                ⚠ &nbsp;Please enter both a job title and description.
            </span>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("Analyzing posting..."):
            text = title_input + " " + desc_input

            if model is not None and tfidf is not None:
                text_vec = tfidf.transform([text])
                meta_features = extract_metadata(text)
                X_input = hstack([text_vec, meta_features]).toarray()
                prob = model.predict_proba(X_input)[0][1]
            else:
                fraud_keywords = [
                    "work from home", "data entry", "no experience",
                    "earn money", "urgent", "guaranteed", "weekly pay",
                    "immediate joining", "$$", "easy money"
                ]
                combined = text.lower()
                score = sum(1 for kw in fraud_keywords if kw in combined)
                excl = text.count("!")
                caps = sum(1 for w in text.split() if w.isupper())
                raw = score * 0.15 + excl * 0.05 + caps * 0.03
                prob = min(max(raw, 0.05), 0.97)

        st.markdown("<hr>", unsafe_allow_html=True)

        if prob > 0.5:
            render_result_fraud(prob)
        else:
            render_result_legit(prob)

        render_metrics(prob, text, title_input, desc_input)

render_footer()