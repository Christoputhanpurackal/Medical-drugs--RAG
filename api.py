from fastapi import FastAPI
from pydantic import BaseModel
from main import ask_drug_question

app = FastAPI(title="Medical Drug RAG API")

class DrugQuery(BaseModel):
    query: str

@app.get("/")
def root():
    return {"message": "Medical Drug RAG API is running 🚀"}

@app.post("/ask")
def ask_drug(query: DrugQuery):
    result = ask_drug_question(query.query)
    return result