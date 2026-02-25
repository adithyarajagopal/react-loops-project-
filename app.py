import os
import sys

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Ensure CWD is s45-rag so ChromaDB resolves its relative path
_RAG_DIR = os.path.join(os.path.dirname(__file__), '..', 's45-rag')
os.chdir(_RAG_DIR)

from agent import run_agent

# ── app ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="DRHP ReAct Agent API")

# ── request / response models ─────────────────────────────────────────────────

class AgentRequest(BaseModel):
    question: str

class StepTrace(BaseModel):
    iteration:    int
    thought:      str
    action:       str | None
    action_input: str | None
    observation:  str | None
    answer:       str | None
    timestamp:    str

class AgentResponse(BaseModel):
    answer:           str
    reasoning_trace:  list[StepTrace]
    iterations:       int
    duration_seconds: float

# ── endpoint ──────────────────────────────────────────────────────────────────

@app.post("/agent/query", response_model=AgentResponse)
async def agent_query(request: AgentRequest):
    """
    Run the ReAct agent on the given question.
    Returns the final answer plus the full reasoning trace.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = run_agent(request.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result

# ── health check ──────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "ok", "endpoints": ["POST /agent/query"]}
