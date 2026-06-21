"""
train_model.py
Melatih model Naive Bayes untuk deteksi SMS Spam.
Menyimpan model + vectorizer untuk dipakai aplikasi Streamlit.
"""
import pandas as pd
import numpy as np
import joblib
import json
import html
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

def clean_text(text):
    """Bersihkan artefak anonimisasi (&lt;#&gt;, &lt;URL&gt;, dll) dan HTML entity."""
    text = html.unescape(text)              # &lt; -> <, &gt; -> >, &amp; -> &
    text = re.sub(r"<#>", " ", text)        # placeholder angka yang disensor
    text = re.sub(r"<url>", " ", text, flags=re.IGNORECASE)  # placeholder URL
    text = re.sub(r"<[^>]+>", " ", text)    # sisa tag mirip HTML lainnya
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ============================================================
# 1. LOAD & BERSIHKAN DATASET
# ============================================================
df = pd.read_csv("data/spam_raw.csv", encoding="latin-1")
df = df[["v1", "v2"]]
df.columns = ["label", "message"]
df = df.drop_duplicates().reset_index(drop=True)
df["message"] = df["message"].str.strip()
df["message"] = df["message"].apply(clean_text)
df = df[df["message"].str.len() > 0].reset_index(drop=True)

print("=" * 60)
print("RINGKASAN DATASET")
print("=" * 60)
print(f"Total pesan setelah hapus duplikat : {len(df)}")
print(df["label"].value_counts())
print(f"Proporsi spam : {(df['label']=='spam').mean()*100:.2f}%")

df.to_csv("data/spam_clean.csv", index=False)

# ============================================================
# 2. SPLIT DATA (80% latih, 20% uji, stratified)
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"],
    test_size=0.2, random_state=42, stratify=df["label"]
)

# ============================================================
# 3. VECTORIZATION (Bag-of-Words)
# ============================================================
vectorizer = CountVectorizer(stop_words="english", min_df=2, lowercase=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f"\nJumlah fitur (kata unik) setelah vectorization: {X_train_vec.shape[1]}")

# ============================================================
# 4. TRAIN MODEL NAIVE BAYES
# ============================================================
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ============================================================
# 5. EVALUASI
# ============================================================
y_pred = model.predict(X_test_vec)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, pos_label="spam")
rec = recall_score(y_test, y_pred, pos_label="spam")
f1 = f1_score(y_test, y_pred, pos_label="spam")
cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

print("\n" + "=" * 60)
print("HASIL EVALUASI MODEL")
print("=" * 60)
print(f"Akurasi   : {acc*100:.2f}%")
print(f"Precision : {prec*100:.2f}%  (dari semua yg diprediksi SPAM, berapa % benar spam)")
print(f"Recall    : {rec*100:.2f}%  (dari semua SPAM asli, berapa % terdeteksi)")
print(f"F1-Score  : {f1*100:.2f}%")
print("\nConfusion Matrix (baris=aktual, kolom=prediksi) [ham, spam]:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ============================================================
# 6. ANALISIS KATA PALING BERPENGARUH (mirip "feature importance")
# ============================================================
# Naive Bayes menyimpan log-probabilitas tiap kata per kelas.
# Selisih log-prob (spam - ham) menunjukkan seberapa kuat suatu kata
# mengindikasikan SPAM (nilai besar) atau HAM (nilai kecil/negatif).
feature_names = np.array(vectorizer.get_feature_names_out())
log_prob_ham = model.feature_log_prob_[list(model.classes_).index("ham")]
log_prob_spam = model.feature_log_prob_[list(model.classes_).index("spam")]
diff = log_prob_spam - log_prob_ham

# Filter token "sampah" (mojibake/karakter non-ASCII sisa encoding lama) hanya
# untuk tampilan kata teratas -- tidak memengaruhi model itu sendiri.
valid_mask = np.array([bool(re.fullmatch(r"[a-z0-9]{2,}", w)) for w in feature_names])

spam_order = np.argsort(diff)
spam_order = [i for i in spam_order[::-1] if valid_mask[i]][:15]
ham_order = [i for i in spam_order]  # placeholder, real logic below
ham_candidates = [i for i in np.argsort(diff) if valid_mask[i]][:15]

top_spam_words = [(feature_names[i], round(float(diff[i]), 3)) for i in spam_order]
top_ham_words = [(feature_names[i], round(float(diff[i]), 3)) for i in ham_candidates]

print("\n" + "=" * 60)
print("TOP 15 KATA PALING MENGINDIKASIKAN SPAM")
print("=" * 60)
for w, v in top_spam_words:
    print(f"  {w:15s} {v:+.3f}")

print("\n" + "=" * 60)
print("TOP 15 KATA PALING MENGINDIKASIKAN HAM (pesan normal)")
print("=" * 60)
for w, v in top_ham_words:
    print(f"  {w:15s} {v:+.3f}")

# ============================================================
# 7. SIMPAN MODEL, VECTORIZER, DAN METRIK
# ============================================================
joblib.dump(model, "model/nb_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

metrics = {
    "n_total": len(df),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "n_spam": int((df["label"] == "spam").sum()),
    "n_ham": int((df["label"] == "ham").sum()),
    "n_features": int(X_train_vec.shape[1]),
    "accuracy": round(acc * 100, 2),
    "precision": round(prec * 100, 2),
    "recall": round(rec * 100, 2),
    "f1": round(f1 * 100, 2),
    "confusion_matrix": cm.tolist(),
    "top_spam_words": top_spam_words,
    "top_ham_words": top_ham_words,
}
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nModel, vectorizer, dan metrics berhasil disimpan ke folder model/")
