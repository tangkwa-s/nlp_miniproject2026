from fastapi import FastAPI, Request, Form, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from model_service import search_restaurants
from ml import model

app = FastAPI(
    title="Restaurant Query Answering and Recommendation System",
    description="Academic demo web app for restaurant retrieval and recommendation using Wongnai Review Dataset.",
    version="1.0.0"
)

# Mount static folder for CSS / JS
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Templates folder
templates = Jinja2Templates(directory="app/templates")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """
    Render the main search page.
    Initially, there are no results yet.
    """
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "query": "",
            "top_k": 3,
            "results": [],
            "error": None,
            "searched": False
        }
    )


@app.post("/search", response_class=HTMLResponse)
async def search_page(
    request: Request,
    query: str = Form(...),
    top_k: int = Form(3)
):
    """
    Handle form submission from the frontend page.
    Runs the restaurant search pipeline and renders the result page.
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "query": query,
                "top_k": top_k,
                "results": [],
                "error": "Please enter a restaurant query.",
                "searched": True
            }
        )

    try:
        results = search_restaurants(cleaned_query, top_k)

        # Normalize empty / invalid outputs
        if not results or not isinstance(results, list):
            results = []

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "query": cleaned_query,
                "top_k": top_k,
                "results": results,
                "error": None,
                "searched": True
            }
        )

    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "query": cleaned_query,
                "top_k": top_k,
                "results": [],
                "error": f"System error: {str(e)}",
                "searched": True
            }
        )


@app.get("/api/search")
async def search_api(
    q: str = Query(..., description="Restaurant query in Thai, English, or mixed Thai-English"),
    top_k: int = Query(3, ge=1, le=20)
):
    """
    Optional JSON API endpoint.
    Useful for testing or future frontend separation.
    Example:
    /api/search?q=Japanese ramen in Chiang Mai&top_k=3
    """
    cleaned_query = q.strip()

    if not cleaned_query:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "query": q,
                "results": [],
                "error": "Query must not be empty."
            }
        )

    try:
        results = search_restaurants(cleaned_query, top_k)

        if not results or not isinstance(results, list):
            results = []

        return {
            "success": True,
            "query": cleaned_query,
            "top_k": top_k,
            "count": len(results),
            "results": results,
            "error": None
        }

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "query": cleaned_query,
                "results": [],
                "error": f"Model crashed: {str(e)}"
            }
        )