from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional
from ml import model

app = FastAPI(title="Wongnai Restaurant Search")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# ── HTML Frontend ──────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "query": "",
        "top_k": 3,
        "results": [],
        "error": None,
        "searched": False,
    })


@app.post("/", response_class=HTMLResponse)
async def search_page(
    request: Request,
    query: str = Form(...),
    top_k: int = Form(3),
):
    cleaned = query.strip()

    if not cleaned:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "query": query,
            "top_k": top_k,
            "results": [],
            "error": "Please enter a restaurant query.",
            "searched": True,
        })

    try:
        raw = model.search(cleaned, top_k=top_k)
        results = _format_for_template(raw)
        return templates.TemplateResponse("index.html", {
            "request": request,
            "query": cleaned,
            "top_k": top_k,
            "results": results,
            "error": None,
            "searched": True,
        })

    except Exception as e:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "query": cleaned,
            "top_k": top_k,
            "results": [],
            "error": f"System error: {str(e)}",
            "searched": True,
        })


def _format_for_template(raw_results):
    out = []
    for r in raw_results:
        rating = r.get("rating")
        out.append({
            "name": r["name"],
            "rating_stars": float(rating) if rating is not None else 0.0,
            "reasons": [s.strip() for s in r["reasons"].split(";") if s.strip()],
            "snippet": r["snippet"],
        })
    return out


# ── JSON API ───────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


class RestaurantResult(BaseModel):
    doc_id: int
    name: str
    rating: Optional[int]
    rating_stars: str
    reasons: str
    snippet: str


class SearchResponse(BaseModel):
    query: str
    results: list[RestaurantResult]


@app.get("/health")
def health():
    return {"status": "ok", "total_reviews": len(model.reviews_df)}


@app.post("/search", response_model=SearchResponse)
def search(body: SearchRequest):
    try:
        results = model.search(body.query, top_k=body.top_k)
        return SearchResponse(query=body.query, results=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/search")
def search_get(query: str, top_k: int = 3):
    return search(SearchRequest(query=query, top_k=top_k))
