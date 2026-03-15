from typing import List, Dict

def answer_query(query: str, top_k: int = 3) -> List[Dict]:
    sample_results = [
        {
            "name": "Hokkaido Ramen House Chiang Mai",
            "rating_stars": 4.6,
            "reasons": [
                "Matches Japanese ramen intent",
                "Relevant to Chiang Mai location"
            ],
            "snippet": "Rich broth, handmade noodles, and popular among ramen lovers in Chiang Mai."
        },
        {
            "name": "Sea Breeze Thai Seafood Pattaya",
            "rating_stars": 4.5,
            "reasons": [
                "Matches Thai-style seafood query",
                "Near Pattaya beach area"
            ],
            "snippet": "Fresh seafood with Thai flavors and nice seaside atmosphere."
        },
        {
            "name": "Cafe Lom Dee",
            "rating_stars": 4.3,
            "reasons": [
                "Good atmosphere",
                "Affordable pricing"
            ],
            "snippet": "Cozy café with beautiful decoration and reasonable price."
        }
    ]
    return sample_results[:top_k]