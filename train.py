# train.py
# Run this once: python train.py

import os
import re
import joblib
import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
reviews_df = pd.read_csv("w_review_train.csv", header=None, names=["review"])

with open("food_dictionary.txt", encoding="utf-8", errors="ignore") as f:
    food_lines = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(reviews_df)} reviews")

# ─────────────────────────────────────────────
# 2. CLEAN DATA
# ─────────────────────────────────────────────
def normalize_text(text):
    text = str(text).lower()
    text = text.replace("|", " ")
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"([ก-๙a-z])\1{2,}", r"\1", text)   # ลดตัวซ้ำ เช่น อร่อยยยย → อร่อย
    text = re.sub(r"[^0-9a-zA-Zก-๙\s;:/.,'\\-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

rating_pattern = re.compile(r";([1-5])\s*$")

def extract_rating(text):
    m = rating_pattern.search(str(text))
    return int(m.group(1)) if m else None

def infer_restaurant_name(text):
    text = str(text)
    for pat in [r'ร้าน([ก-๙A-Za-z0-9\s]{2,40})', r'"([^"]{2,40})"']:
        m = re.search(pat, text)
        if m:
            name = normalize_text(m.group(1))
            if len(name) >= 2:
                return name
    return None

# Apply cleaning
reviews_df["clean_review"] = reviews_df["review"].apply(normalize_text)
reviews_df["rating"]       = reviews_df["review"].apply(extract_rating)
reviews_df["restaurant_name_inferred"] = reviews_df["review"].apply(infer_restaurant_name)
reviews_df["doc_id"] = np.arange(len(reviews_df))

print("Cleaned reviews")

# ─────────────────────────────────────────────
# 3. BUILD LEXICONS (same as notebook)
# ─────────────────────────────────────────────
CUISINE_MAP = {
    "thai":        ["อาหารไทย", "ไทย", "thai"],
    "chinese":     ["อาหารจีน", "จีน", "chinese", "ติ่มซำ", "dimsum"],
    "japanese":    ["ญี่ปุ่น", "japanese", "sushi", "ramen", "ราเมง", "ซูชิ"],
    "korean":      ["เกาหลี", "korean", "kimchi", "bbq"],
    "italian":     ["อิตาเลียน", "italian", "pizza", "พิซซ่า", "pasta"],
    "vietnamese":  ["เวียดนาม", "vietnamese", "เฝอ", "pho"],
    "isan":        ["อีสาน", "ส้มตำ", "ลาบ", "somtam"],
    "halal_muslim":["ฮาลาล", "มุสลิม", "halal"],
    "fusion":      ["fusion", "ฟิวชั่น"],
}

CATEGORY_MAP = {
    "seafood":       ["seafood", "ซีฟู้ด", "อาหารทะเล", "กุ้ง", "ปู", "ปลา", "หอย"],
    "pizza":         ["pizza", "พิซซ่า"],
    "bakery":        ["bakery", "เบเกอรี่", "bread", "cake", "เค้ก", "croissant"],
    "dessert_drinks":["dessert", "ของหวาน", "ice cream", "ไอศกรีม", "กาแฟ", "coffee"],
    "noodles":       ["ก๋วยเตี๋ยว", "บะหมี่", "noodle", "ramen", "udon"],
    "rice_curry":    ["ข้าวแกง", "แกงกะหรี่", "curry rice"],
    "made_to_order": ["ตามสั่ง", "กระเพรา", "กะเพรา", "ข้าวผัด", "fried rice"],
    "healthy":       ["healthy", "คลีน", "clean food", "สลัด", "salad"],
    "buffet":        ["บุฟเฟ่ต์", "buffet", "ชาบู", "หมูกระทะ", "ปิ้งย่าง"],
}

ATMOSPHERE_MAP = {
    "luxury":        ["luxury", "หรู", "fine dining"],
    "air_conditioned":["แอร์", "air-conditioned"],
    "open_air":      ["open air", "กลางแจ้ง", "outdoor"],
    "street_food":   ["street food", "ข้างทาง", "รถเข็น"],
    "quiet":         ["เงียบ", "สงบ", "quiet", "ชิล"],
    "beachside":     ["ริมทะเล", "ทะเล", "หาด", "beach", "seaview"],
    "cafe_style":    ["คาเฟ่", "cafe", "coffee", "กาแฟ"],
    "romantic":      ["romantic", "โรแมนติก", "เดท"],
}

PRICE_MAP = {
    "cheap":     ["ถูก", "ไม่แพง", "ราคาดี", "คุ้ม", "budget", "affordable"],
    "medium":    ["กลางๆ", "reasonable", "สมราคา"],
    "expensive": ["แพง", "แรง", "expensive", "premium", "ราคาแรง"],
}

LOCATION_KEYWORDS = [
    "เชียงใหม่", "พัทยา", "ภูเก็ต", "กรุงเทพ", "หัวหิน",
    "ระยอง", "เชียงราย", "ขอนแก่น", "สุราษฎร์", "สมุย",
]

# ─────────────────────────────────────────────
# 4. TAG EACH REVIEW
# ─────────────────────────────────────────────
def match_labels(text, label_map):
    return [label for label, kws in label_map.items() if any(k in text for k in kws)]

reviews_df["cuisine_tags"]    = reviews_df["clean_review"].apply(lambda x: match_labels(x, CUISINE_MAP))
reviews_df["category_tags"]   = reviews_df["clean_review"].apply(lambda x: match_labels(x, CATEGORY_MAP))
reviews_df["atmosphere_tags"] = reviews_df["clean_review"].apply(lambda x: match_labels(x, ATMOSPHERE_MAP))
reviews_df["price_tags"]      = reviews_df["clean_review"].apply(lambda x: match_labels(x, PRICE_MAP))
reviews_df["location_tags"]   = reviews_df["clean_review"].apply(lambda x: [p for p in LOCATION_KEYWORDS if p in x])

print("Tagged reviews")

# ─────────────────────────────────────────────
# 5. BUILD DOC TEXT (for TF-IDF)
# ─────────────────────────────────────────────
def build_doc_text(row):
    parts = []
    if pd.notna(row["restaurant_name_inferred"]):
        parts.append(f"restaurant {row['restaurant_name_inferred']}")
    parts.extend(row["cuisine_tags"])
    parts.extend(row["category_tags"])
    parts.extend(row["atmosphere_tags"])
    parts.extend(row["price_tags"])
    parts.extend(row["location_tags"])
    parts.append(row["clean_review"])
    return " ".join(map(str, parts))

reviews_df["doc_text"] = reviews_df.apply(build_doc_text, axis=1)

# ─────────────────────────────────────────────
# 6. TRAIN TF-IDF
# ─────────────────────────────────────────────
tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(reviews_df["doc_text"])

print(f"Trained TF-IDF — matrix shape: {X_tfidf.shape}")

# ─────────────────────────────────────────────
# 7. EXPORT EVERYTHING
# ─────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

# Save TF-IDF
joblib.dump(tfidf, "model/tfidf.joblib")
scipy.sparse.save_npz("model/X_tfidf.npz", X_tfidf)

# Save reviews DataFrame
cols = [
    "doc_id", "review", "clean_review", "rating",
    "restaurant_name_inferred", "doc_text",
    "cuisine_tags", "category_tags", "atmosphere_tags",
    "price_tags", "location_tags",
]
reviews_df[cols].to_pickle("model/reviews_df.pkl")

# Save lexicons
joblib.dump({
    "CUISINE_MAP":       CUISINE_MAP,
    "CATEGORY_MAP":      CATEGORY_MAP,
    "ATMOSPHERE_MAP":    ATMOSPHERE_MAP,
    "PRICE_MAP":         PRICE_MAP,
    "LOCATION_KEYWORDS": LOCATION_KEYWORDS,
}, "model/meta.joblib")

print("─" * 40)
print("✓ Saved to model/")
print("  Files:", os.listdir("model"))
print("─" * 40)
print("Now run:  uvicorn app.main:app --reload")