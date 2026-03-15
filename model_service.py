from typing import List, Dict, Any


# =========================================================
# STEP 1: Try importing the real answer_query() pipeline
# =========================================================
REAL_PIPELINE_AVAILABLE = False

try:
    # Example:
    # from extracted_pipeline.pipeline import answer_query

    # Replace this import with your actual pipeline file
    # after you extract it from your notebook.
    from extracted_pipeline.pipeline import answer_query  # type: ignore

    REAL_PIPELINE_AVAILABLE = True
except Exception:
    REAL_PIPELINE_AVAILABLE = False


# =========================================================
# STEP 2: Mock fallback function
# Used if the real model pipeline is not ready yet
# =========================================================
def mock_answer_query(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """
    Mock fallback function for UI demo before the real model is connected.
    This helps the web app run even if your retrieval pipeline is not ready.
    """
    mock_results = [
        {
            "name": "Dragon Pearl Chinese Restaurant",
            "rating_stars": 4.4,
            "reasons": [
                "Matches Chinese cuisine intent",
                "Frequently mentioned for dim sum and roasted duck",
                "Suitable for users searching for ร้านอาหารจีน"
            ],
            "snippet": "Customers praised the authentic Chinese dishes, generous portions, and family-style dining atmosphere."
        },
        {
            "name": "Hokkaido Ramen House Chiang Mai",
            "rating_stars": 4.6,
            "reasons": [
                "Strong match for Japanese ramen in Chiang Mai",
                "Review evidence highlights rich broth and handmade noodles",
                "Popular among tourists and local students"
            ],
            "snippet": "The tonkotsu broth is creamy and flavorful, and the restaurant is a favorite ramen spot in Chiang Mai."
        },
        {
            "name": "Sea Breeze Thai Seafood Pattaya",
            "rating_stars": 4.5,
            "reasons": [
                "Strong match for Thai-style seafood near Pattaya beach",
                "Located close to the beach area",
                "Reviews mention fresh seafood and relaxing seaside vibe"
            ],
            "snippet": "A beachfront seafood restaurant with spicy Thai flavors, fresh grilled prawns, and a pleasant ocean view."
        },
        {
            "name": "Cafe Lom Dee",
            "rating_stars": 4.3,
            "reasons": [
                "Matches cafe atmosphere query",
                "Affordable price mentions appear in reviews",
                "Recommended for users searching for คาเฟ่บรรยากาศดี ราคาไม่แรง"
            ],
            "snippet": "A cozy café with a calm atmosphere, nice photo spots, and drinks at student-friendly prices."
        }
    ]

    # Very simple mock filtering by keyword
    q = query.lower()

    filtered = []
    for item in mock_results:
        text_blob = " ".join([
            item["name"],
            " ".join(item["reasons"]),
            item["snippet"]
        ]).lower()

        if (
            "จีน" in query or "chinese" in q and "chinese" in text_blob
            or "ramen" in q and "ramen" in text_blob
            or "chiang mai" in q and "chiang mai" in text_blob
            or "cafe" in q or "คาเฟ่" in query
            or "seafood" in q or "ทะเล" in query
            or "pattaya" in q
        ):
            filtered.append(item)

    if not filtered:
        filtered = mock_results[:top_k]

    return filtered[:top_k]


# =========================================================
# STEP 3: Public service function used by FastAPI
# =========================================================
def search_restaurants(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """
    Main function called by FastAPI routes.

    Behavior:
    - Uses real answer_query() if available
    - Falls back to mock function otherwise
    - Normalizes output for frontend safety
    """
    if REAL_PIPELINE_AVAILABLE:
        raw_results = answer_query(query=query, top_k=top_k)
    else:
        raw_results = mock_answer_query(query=query, top_k=top_k)

    return normalize_results(raw_results)


def normalize_results(results: Any) -> List[Dict[str, Any]]:
    """
    Normalize model output to ensure the frontend always receives
    a safe and predictable schema.

    Required schema:
    {
      "name": str,
      "rating_stars": float,
      "reasons": List[str],
      "snippet": str
    }
    """
    normalized = []

    if not isinstance(results, list):
        return normalized

    for item in results:
        if not isinstance(item, dict):
            continue

        name = str(item.get("name", "Unknown Restaurant"))
        rating_stars = item.get("rating_stars", 0)

        try:
            rating_stars = float(rating_stars)
        except Exception:
            rating_stars = 0.0

        reasons = item.get("reasons", [])
        if isinstance(reasons, str):
            reasons = [reasons]
        elif not isinstance(reasons, list):
            reasons = []

        reasons = [str(r).strip() for r in reasons if str(r).strip()]

        snippet = str(item.get("snippet", "")).strip()

        normalized.append(
            {
                "name": name,
                "rating_stars": rating_stars,
                "reasons": reasons,
                "snippet": snippet
            }
        )

    return normalized