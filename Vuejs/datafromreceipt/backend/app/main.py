from fastapi import FastAPI
from app.api import endpoints
from app.core.config import settings

app = FastAPI(
    title="Receipt Analyzer Backend",
    description = "API for OCR, data extraction, and AI insights from receipts",

)

app.include_router(endpoints.router, prefix="/api")

@app.get("/")
async def root():
    return {"message": "Welcome to the Receipt Analyzer API!"}

# You might add CORS middleware here if your frontend is on a different origin
# from fastapi.middleware.cors import CORSMiddleware
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:8080"], # Replace with your Vue.js frontend URL
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )