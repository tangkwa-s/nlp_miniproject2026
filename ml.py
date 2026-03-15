import joblib
import numpy as np
import pandas as pd
import scipy.sparse
import re
from pathlib import Path

BASE = Path(__file__).parent / "model"

def normalize_text(text):
    text = str(text).lower()
    text = text.replace("|", " ")
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"([ก-๙a-z])\1{2,}", r"\1", text)
    text = re.sub(r"[^0-9a-zA-Zก-๙\s;:/.,'\\-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class Model:
    def __init__(self):
        print("Loading model...")
        self.tfidf      = joblib.load(BASE / "tfidf.joblib")
        self.X_tfidf    = scipy.sparse.load_npz(BASE / "X_tfidf.npz")
        self.reviews_df = pd.read_pickle(BASE / "reviews_df.pkl")
        meta = joblib.load(BASE / "meta.joblib")
        self.CUISINE_MAP       = meta["CUISINE_MAP"]
        self.CATEGORY_MAP      = meta["CATEGORY_MAP"]
        self.ATMOSPHERE_MAP    = meta["ATMOSPHERE_MAP"]
        self.PRICE_MAP         = meta["PRICE_MAP"]
        self.LOCATION_KEYWORDS = meta["LOCATION_KEYWORDS"]
        print(f"✓ Ready — {len(self.reviews_df)} reviews loaded")

    def _match_labels(self, text, label_map):
        return [label for label, kws in label_map.items() if any(k in text for k in kws)]

    def _expected_tags(self, query):
        q = normalize_text(query)
        return {
            "cuisine":    self._match_labels(q, self.CUISINE_MAP),
            "category":   self._match_labels(q, self.CATEGORY_MAP),
            "atmosphere": self._match_labels(q, self.ATMOSPHERE_MAP),
            "price":      self._match_labels(q, self.PRICE_MAP),
            "location":   [p for p in self.LOCATION_KEYWORDS if p in q],
        }

    def _overlap_score(self, expected, row):
        score  = len(set(expected["cuisine"])    & set(row.get("cuisine_tags",    []))) * 2.0
        score += len(set(expected["category"])   & set(row.get("category_tags",   []))) * 2.0
        score += len(set(expected["atmosphere"]) & set(row.get("atmosphere_tags", []))) * 1.5
        score += len(set(expected["price"])      & set(row.get("price_tags",      []))) * 1.0
        score += len(set(expected["location"])   & set(row.get("location_tags",   []))) * 2.0
        return score

    def search(self, query: str, top_k: int = 3):
        # retrieve
        q_vec   = self.tfidf.transform([normalize_text(query)])
        scores  = (self.X_tfidf @ q_vec.T).toarray().ravel()
        top_idx = np.argsort(scores)[::-1][:20]

        candidates = self.reviews_df.iloc[top_idx].copy()
        candidates["tfidf_score"] = scores[top_idx]

        # rerank
        expected = self._expected_tags(query)
        candidates["final_score"] = candidates.apply(
            lambda row: row["tfidf_score"] + 0.05 * self._overlap_score(expected, row),
            axis=1,
        )
        candidates = candidates.sort_values("final_score", ascending=False).head(top_k)

        # format
        results = []
        for _, row in candidates.iterrows():
            name   = row.get("restaurant_name_inferred")
            rating = row.get("rating")
            text   = str(row["review"]).replace("\n", " ")

            reasons = []
            for field, label in [
                ("cuisine_tags", "cuisine"), ("category_tags", "category"),
                ("location_tags", "location"), ("atmosphere_tags", "atmosphere"),
                ("price_tags", "price"),
            ]:
                tags = row.get(field, [])
                if tags:
                    reasons.append(f"{label}: {', '.join(tags[:2])}")

            results.append({
                "doc_id":       int(row["doc_id"]),
                "name":         name if pd.notna(name) else f"Candidate #{int(row['doc_id'])}",
                "rating":       int(rating) if pd.notna(rating) else None,
                "rating_stars": "★" * int(rating) + "☆" * (5 - int(rating)) if pd.notna(rating) else "N/A",
                "reasons":      "; ".join(reasons) or "matched review text",
                "snippet":      text[:200] + "..." if len(text) > 200 else text,
            })

        return results


# load once when FastAPI starts
model = Model()
