"""
API FastAPI exposant l'agent RAG.

Lancer :
    uvicorn src.api:app --reload --port 8000

Tester :
    - Swagger UI (le plus simple) : http://localhost:8000/docs
    - curl (voir PLAN_PROJET.md section 6)
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.rag_chain import ask as rag_ask

app = FastAPI(
    title="Agent RAG - Assistance réglementaire IFOAD/UJKZ",
    description="API de question-réponse sur les règlements internes, avec citation des sources.",
    version="1.0.0",
)

FEEDBACK_LOG = Path(__file__).parent.parent / "feedback_log.json"


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    is_correct: bool
    comment: str = ""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")
    try:
        result = rag_ask(req.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors du traitement : {e}")


@app.post("/feedback")
def feedback_endpoint(req: FeedbackRequest):
    """Permet à l'utilisateur de signaler une réponse incorrecte ou incomplète
    (exigence explicite du sujet 7)."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": req.question,
        "answer": req.answer,
        "is_correct": req.is_correct,
        "comment": req.comment,
    }

    existing = []
    if FEEDBACK_LOG.exists():
        existing = json.loads(FEEDBACK_LOG.read_text(encoding="utf-8"))
    existing.append(entry)
    FEEDBACK_LOG.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"status": "feedback enregistré", "total_feedback": len(existing)}
