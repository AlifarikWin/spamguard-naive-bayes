"""
SpamGuard — Aplikasi Deteksi SMS Spam Berbasis Naive Bayes
Dibangun dengan Streamlit + custom UI/UX (tema cybersecurity dark mode)
"""
import streamlit as st
import pandas as pd
import joblib
import json
import re
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="SpamGuard | Deteksi SMS Spam",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# LOAD MODEL & METRICS
# ============================================================
@st.cache_resource
def load_artifacts():
    model = joblib.load("model/nb_model.pkl")
    vectorizer = joblib.load("model/vectorizer.pkl")
    with open("model/metrics.json") as f:
        metrics = json.load(f)
    return model, vectorizer, metrics

model, vectorizer, metrics = load_artifacts()

# ============================================================
# CUSTOM CSS — Tema "Cybersecurity Dark"
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-dark: #0B1120;
    --bg-card: #141A2E;
    --bg-card-hover: #1A2238;
    --border: #262F47;
    --text: #E5E9F2;
    --muted: #8993B0;
    --brand: #6366F1;
    --brand-light: #818CF8;
    --danger: #EF4444;
    --safe: #10B981;
}

/* Base */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: var(--bg-dark); }

/* Hide default Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
div[data-testid="stToolbar"] {visibility: hidden;}
div[data-testid="stDecoration"] {visibility: hidden;}

/* PENTING: tombol untuk memunculkan kembali sidebar yang di-collapse
   harus tetap terlihat -- jangan sampai ikut ter-hidden oleh rule di atas.
   Elemen aslinya adalah tag <button>, bukan <div>. */
header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] * {
    visibility: visible !important;
    display: flex !important;
    opacity: 1 !important;
}
[data-testid="stExpandSidebarButton"] {
    background-color: #141A2E !important;
    border: 1px solid #262F47 !important;
    border-radius: 8px !important;
    position: fixed !important;
    top: 12px !important;
    left: 12px !important;
    z-index: 999999 !important;
}
[data-testid="stExpandSidebarButton"] svg {
    fill: #E5E9F2 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0E1426;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }

/* Headings */
h1, h2, h3 { font-family: 'Sora', sans-serif !important; color: var(--text) !important; }
p, span, div, label { color: var(--text); }

/* Radio buttons in sidebar styled as nav pills */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: transparent;
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 4px;
    width: 100%;
    transition: background-color 0.15s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: var(--bg-card-hover);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, var(--brand) 0%, var(--brand-light) 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.4rem;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
    transition: transform 0.1s ease, box-shadow 0.15s ease;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.3);
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(99, 102, 241, 0.45);
}

/* Text area & input */
.stTextArea textarea, .stTextInput input {
    background-color: var(--bg-card) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--brand) !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
}

/* Selectbox (BaseWeb) */
div[data-baseweb="select"] > div {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}
div[data-baseweb="select"] span { color: var(--text) !important; }
div[data-baseweb="popover"] li {
    background-color: var(--bg-card) !important;
    color: var(--text) !important;
}
div[data-baseweb="popover"] li:hover {
    background-color: var(--bg-card-hover) !important;
}
ul[role="listbox"] { background-color: var(--bg-card) !important; }
div[data-testid="stSelectbox"] label { color: var(--text) !important; }

/* Generic widget labels */
.stTextArea label, .stTextInput label, .stRadio label p, .stFileUploader label { color: var(--text) !important; }

/* File uploader */
section[data-testid="stFileUploadDropzone"],
[data-testid="stFileUploaderDropzone"] {
    background-color: var(--bg-card) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"] * { color: var(--text) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button {
    background-color: var(--bg-card-hover) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
}
[data-testid="stFileUploaderFile"] {
    background-color: var(--bg-card-hover) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}

/* DataFrames */
div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* Custom component classes */
.hero {
    padding: 1.8rem 2rem;
    background: linear-gradient(135deg, #161B33 0%, #0E1426 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    margin-bottom: 1.5rem;
}
.hero-eyebrow {
    color: var(--brand-light);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-family: 'Sora', sans-serif;
}
.hero-title {
    font-family: 'Sora', sans-serif;
    font-size: 2.1rem;
    font-weight: 800;
    color: var(--text);
    margin: 0.3rem 0 0.4rem 0;
}
.hero-sub {
    color: var(--muted);
    font-size: 0.98rem;
    line-height: 1.5;
    max-width: 720px;
}

.metric-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    height: 100%;
}
.metric-label {
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.metric-value {
    font-family: 'Sora', sans-serif;
    font-size: 1.9rem;
    font-weight: 800;
    color: var(--text);
    margin-top: 0.15rem;
}
.metric-sub { color: var(--muted); font-size: 0.78rem; margin-top: 0.15rem; }

.result-card-spam {
    background: linear-gradient(135deg, rgba(239,68,68,0.18) 0%, rgba(239,68,68,0.05) 100%);
    border: 1.5px solid var(--danger);
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
}
.result-card-ham {
    background: linear-gradient(135deg, rgba(16,185,129,0.18) 0%, rgba(16,185,129,0.05) 100%);
    border: 1.5px solid var(--safe);
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
}
.result-badge-spam {
    display: inline-block; background-color: var(--danger); color: white;
    font-family: 'Sora', sans-serif; font-weight: 700; font-size: 0.85rem;
    padding: 5px 14px; border-radius: 20px; letter-spacing: 0.5px;
}
.result-badge-ham {
    display: inline-block; background-color: var(--safe); color: white;
    font-family: 'Sora', sans-serif; font-weight: 700; font-size: 0.85rem;
    padding: 5px 14px; border-radius: 20px; letter-spacing: 0.5px;
}
.word-chip {
    display: inline-block;
    background-color: rgba(239,68,68,0.18);
    border: 1px solid var(--danger);
    color: #FCA5A5;
    border-radius: 8px;
    padding: 2px 10px;
    margin: 3px;
    font-size: 0.82rem;
    font-family: 'Inter', sans-serif;
}
.section-label {
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    color: var(--text);
    margin: 1.3rem 0 0.6rem 0;
}
.divider-line { border-top: 1px solid var(--border); margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown("""
    <div style="display:flex; align-items:center; gap:10px; margin-bottom: 1.8rem;">
        <div style="font-size: 1.8rem;">🛡️</div>
        <div>
            <div style="font-family:'Sora',sans-serif; font-weight:800; font-size:1.25rem; color:#E5E9F2; line-height:1.1;">SpamGuard</div>
            <div style="font-size:0.72rem; color:#8993B0;">SMS Spam Detector</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigasi",
        ["📊  Ringkasan Model", "✉️  Cek Pesan Manual", "📁  Analisis Massal (CSV)"],
        label_visibility="collapsed",
    )

    st.markdown("<div class='divider-line'></div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:0.78rem; color:#8993B0; line-height:1.7;">
        <b style="color:#E5E9F2;">Tentang Model</b><br>
        Algoritma: Multinomial Naive Bayes<br>
        Dataset: SMS Spam Collection<br>
        Total data: {metrics['n_total']:,} pesan<br>
        Akurasi: {metrics['accuracy']}%
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def predict_message(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    classes = list(model.classes_)
    spam_proba = proba[classes.index("spam")]
    ham_proba = proba[classes.index("ham")]
    return pred, spam_proba, ham_proba

def find_trigger_words(text, top_words_list, limit=8):
    words_in_text = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    top_words = [w for w, _ in top_words_list]
    found = [w for w in top_words if w in words_in_text]
    return found[:limit]

# ============================================================
# PAGE 1: RINGKASAN MODEL
# ============================================================
if page == "📊  Ringkasan Model":
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">NAIVE BAYES · TEXT CLASSIFICATION</div>
        <div class="hero-title">Deteksi SMS Spam Otomatis</div>
        <div class="hero-sub">
            SpamGuard menggunakan algoritma <b>Multinomial Naive Bayes</b> untuk mengenali pola kata pada
            pesan SMS dan mengklasifikasikannya sebagai <b>Spam</b> atau <b>Ham (pesan normal)</b>.
            Model dilatih dari ribuan contoh SMS asli dan dapat langsung mendeteksi pesan baru secara real-time.
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Total Data Latih", f"{metrics['n_total']:,}", "pesan SMS"),
        (c2, "Akurasi Model", f"{metrics['accuracy']}%", "pada data uji"),
        (c3, "Precision (Spam)", f"{metrics['precision']}%", "ketepatan deteksi"),
        (c4, "Recall (Spam)", f"{metrics['recall']}%", "spam tertangkap"),
    ]
    for col, label, value, sub in cards:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div class='section-label'>Distribusi Confusion Matrix</div>", unsafe_allow_html=True)
    col_cm, col_words = st.columns([1, 1.3])

    with col_cm:
        cm = metrics["confusion_matrix"]
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=["Prediksi: Ham", "Prediksi: Spam"],
            y=["Aktual: Ham", "Aktual: Spam"],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 22, "color": "white", "family": "Sora"},
            colorscale=[[0, "#141A2E"], [1, "#6366F1"]],
            showscale=False,
            xgap=4, ygap=4,
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E5E9F2", family="Inter"),
            margin=dict(l=10, r=10, t=10, b=10),
            height=300,
        )
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

    with col_words:
        st.markdown("""
        <div style="font-size:0.85rem; color:#8993B0; margin-bottom: 0.6rem;">
        Kata-kata berikut paling kuat mengindikasikan masing-masing kategori, dihitung dari selisih
        log-probabilitas pada model Naive Bayes:
        </div>
        """, unsafe_allow_html=True)

        wc1, wc2 = st.columns(2)
        with wc1:
            st.markdown("<div style='color:#FCA5A5; font-weight:700; font-size:0.85rem; margin-bottom:6px;'>🚩 Indikator SPAM</div>", unsafe_allow_html=True)
            chips = "".join([f"<span class='word-chip'>{w}</span>" for w, _ in metrics["top_spam_words"][:10]])
            st.markdown(chips, unsafe_allow_html=True)
        with wc2:
            st.markdown("<div style='color:#6EE7B7; font-weight:700; font-size:0.85rem; margin-bottom:6px;'>✅ Indikator HAM</div>", unsafe_allow_html=True)
            chips2 = "".join([f"<span class='word-chip' style='background-color:rgba(16,185,129,0.18); border-color:#10B981; color:#6EE7B7;'>{w}</span>" for w, _ in metrics["top_ham_words"][:10]])
            st.markdown(chips2, unsafe_allow_html=True)

# ============================================================
# PAGE 2: CEK PESAN MANUAL
# ============================================================
elif page == "✉️  Cek Pesan Manual":
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">REAL-TIME PREDICTION</div>
        <div class="hero-title">Cek Pesan Secara Manual</div>
        <div class="hero-sub">Ketik atau tempel isi SMS di bawah, lalu sistem akan menganalisis apakah pesan tersebut Spam atau aman.</div>
    </div>
    """, unsafe_allow_html=True)

    contoh = st.selectbox(
        "Atau coba salah satu contoh pesan:",
        ["-- pilih contoh --",
         "Congratulations! You have WON a guaranteed £1000 cash prize. Claim now by calling 09061701461",
         "Hey, are we still on for lunch tomorrow at 12?",
         "URGENT! Your mobile number has been awarded a prize. Text CLAIM to 80488 now",
         "Mom says dinner is ready, come downstairs"],
    )
    default_text = "" if contoh == "-- pilih contoh --" else contoh

    user_input = st.text_area("Isi pesan SMS:", value=default_text, height=120, placeholder="Contoh: Congratulations! You won a free prize, click here to claim...")

    cek = st.button("🔍  Cek Pesan Sekarang")

    if cek and user_input.strip():
        pred, spam_p, ham_p = predict_message(user_input)
        if pred == "spam":
            triggers = find_trigger_words(user_input, metrics["top_spam_words"])
            st.markdown(f"""
            <div class="result-card-spam">
                <span class="result-badge-spam">🚫 TERDETEKSI SPAM</span>
                <div style="margin-top:0.8rem; font-size:1.6rem; font-weight:800; font-family:'Sora',sans-serif; color:#FCA5A5;">
                    Tingkat keyakinan: {spam_p*100:.1f}%
                </div>
                <div style="color:#CBD5E1; margin-top:0.4rem; font-size:0.92rem;">
                    Pesan ini menunjukkan ciri-ciri pesan spam/penipuan. Disarankan untuk tidak membalas atau mengklik tautan apa pun di dalamnya.
                </div>
            </div>
            """, unsafe_allow_html=True)
            if triggers:
                st.markdown("<div class='section-label' style='font-size:0.9rem;'>Kata pemicu yang terdeteksi:</div>", unsafe_allow_html=True)
                chips = "".join([f"<span class='word-chip'>{w}</span>" for w in triggers])
                st.markdown(chips, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card-ham">
                <span class="result-badge-ham">✅ PESAN AMAN (HAM)</span>
                <div style="margin-top:0.8rem; font-size:1.6rem; font-weight:800; font-family:'Sora',sans-serif; color:#6EE7B7;">
                    Tingkat keyakinan: {ham_p*100:.1f}%
                </div>
                <div style="color:#CBD5E1; margin-top:0.4rem; font-size:0.92rem;">
                    Pesan ini terdeteksi sebagai komunikasi normal, tidak menunjukkan ciri-ciri spam.
                </div>
            </div>
            """, unsafe_allow_html=True)
    elif cek:
        st.warning("Silakan isi pesan terlebih dahulu.")

# ============================================================
# PAGE 3: ANALISIS MASSAL (UPLOAD CSV)
# ============================================================
else:
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">BATCH PROCESSING</div>
        <div class="hero-title">Analisis Massal via Upload CSV</div>
        <div class="hero-sub">Unggah file CSV berisi kumpulan pesan SMS (1 kolom teks) untuk diklasifikasikan sekaligus, lengkap dengan visualisasi distribusinya.</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload file CSV (harus memiliki 1 kolom berisi teks pesan)", type=["csv"])

    col_demo, _ = st.columns([1, 3])
    with col_demo:
        use_demo = st.button("✨  Coba dengan Data Contoh")

    active_df = None
    active_text_col = None

    if uploaded is not None:
        try:
            active_df = pd.read_csv(uploaded, encoding="latin-1")
        except Exception:
            active_df = pd.read_csv(uploaded)
    elif use_demo or st.session_state.get("demo_loaded"):
        st.session_state["demo_loaded"] = True
        active_df = pd.read_csv("sample_test.csv", encoding="latin-1")
        active_df.columns = ["label_asli", "message"]
        st.info("Menampilkan 20 contoh pesan SMS dari dataset untuk demonstrasi.")

    if active_df is not None:
        st.markdown("<div class='section-label'>Pratinjau Data</div>", unsafe_allow_html=True)
        st.dataframe(active_df.head(8), use_container_width=True)

        text_col = st.selectbox("Pilih kolom yang berisi teks pesan:", active_df.columns.tolist(),
                                  index=active_df.columns.tolist().index("message") if "message" in active_df.columns else 0)

        if st.button("🚀  Jalankan Analisis Massal"):
            raw = active_df
            messages = raw[text_col].astype(str).fillna("")
            vecs = vectorizer.transform(messages)
            preds = model.predict(vecs)
            probs = model.predict_proba(vecs)
            classes = list(model.classes_)
            spam_idx = classes.index("spam")

            result_df = raw.copy()
            result_df["prediksi"] = preds
            result_df["confidence_spam (%)"] = (probs[:, spam_idx] * 100).round(2)

            n_spam = int((preds == "spam").sum())
            n_ham = int((preds == "ham").sum())

            st.markdown("<div class='section-label'>Hasil Analisis</div>", unsafe_allow_html=True)
            colA, colB, colC = st.columns(3)
            for col, label, value, color in [
                (colA, "Total Pesan", f"{len(result_df):,}", "#818CF8"),
                (colB, "Terdeteksi Spam", f"{n_spam:,}", "#EF4444"),
                (colC, "Pesan Aman", f"{n_ham:,}", "#10B981"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value" style="color:{color};">{value}</div>
                    </div>
                    """, unsafe_allow_html=True)

            chart_col1, chart_col2 = st.columns([1, 1.4])
            with chart_col1:
                fig = go.Figure(data=[go.Pie(
                    labels=["Ham (Aman)", "Spam"],
                    values=[n_ham, n_spam],
                    hole=0.55,
                    marker=dict(colors=["#10B981", "#EF4444"]),
                    textfont=dict(color="white", family="Inter"),
                )])
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#E5E9F2"),
                    margin=dict(l=10, r=10, t=30, b=10),
                    height=280,
                    showlegend=True,
                    legend=dict(orientation="h", y=-0.1),
                )
                st.plotly_chart(fig, use_container_width=True)

            with chart_col2:
                st.markdown("<div style='font-size:0.85rem; color:#8993B0; margin-bottom:0.5rem;'>Tabel hasil klasifikasi (bisa diunduh):</div>", unsafe_allow_html=True)
                st.dataframe(result_df.head(50), use_container_width=True, height=280)

            csv_out = result_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️  Unduh Hasil Lengkap (CSV)", data=csv_out, file_name="hasil_klasifikasi_spam.csv", mime="text/csv")
