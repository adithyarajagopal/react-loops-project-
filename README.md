# Day 2 — ReAct Agent for DRHP Analysis

A reasoning agent that answers questions about the SK Minerals & Additives Limited DRHP
by thinking step-by-step, calling tools, observing results, and producing cited answers.

## How It Works

```
Question
   |
   v
[THOUGHT] → reasons about what to do
   |
   v
[ACTION] → calls a tool (search_document / calculate / web_search)
   |
   v
[OBSERVATION] → reads the tool result
   |
   v
[THOUGHT] → reasons again with new information
   |                       |
   v                       v
[ACTION] ...          [FINAL ANSWER] → done
```

The agent loops for up to **10 iterations**. Each iteration it produces a Thought,
optionally calls a tool, reads the Observation, and continues until it has enough
information to produce a Final Answer.

## Architecture

```
s45-agent/
  tools.py    — 3 tools: search_document, calculate, web_search
  agent.py    — ReAct loop, parse_response, run_agent()
  app.py      — FastAPI wrapper: POST /agent/query
```

Depends on `../s45-rag/` for the vectorstore (ChromaDB) and embedding model.

## Tools

| Tool | Description | Input |
|------|-------------|-------|
| `search_document` | Search DRHP vectorstore for relevant sections | Natural language query |
| `calculate` | Safe math evaluation (no eval) | Math expression string |
| `web_search` | Tavily API — top 3 web results | Search query string |

## Setup

```bash
pip install openai python-dotenv sentence-transformers chromadb tavily-python fastapi uvicorn
```

Copy the env template and fill in your keys:
```bash
cp .env.example .env
# edit .env with your actual API keys
```

Make sure the vectorstore is built first (from day 1):
```bash
cd s45-rag
python embed.py
```

## Run the Agent

### CLI

```bash
cd s45-rag
python ..\s45-agent\agent.py "Who are the promoters?"
```

### FastAPI

```bash
cd s45-agent
uvicorn app:app --port 8001
```

```bash
curl -X POST http://localhost:8001/agent/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Who are the promoters?"}'
```

Response:
```json
{
  "answer": "...",
  "reasoning_trace": [ ... ],
  "iterations": 2,
  "duration_seconds": 18.79
}
```

---

## Example Traces

### Q1: "What is the total fresh issue size?"

**3 iterations | 23.1s**

```
[Iteration 1]
  THOUGHT  : I need to search the DRHP document to find information
             about the fresh issue size of this IPO.
  ACTION   : search_document("fresh issue size total amount")
  OBSERVATION:
    Result 1: [Section: DETAILS OF ISSUE TO PUBLIC, Page: 1]
    Fresh Issue Size ... Up to 32,40,000 Equity Shares aggregating
    to Rs. [●] Lakhs.

    Result 2: [Section: THE ISSUE, Page: 370]
    The Issue consists of a Fresh Issue by our Company.

[Iteration 2]
  THOUGHT  : I found that the fresh issue consists of up to 32,40,000
             Equity Shares. The exact amount in Rupees is shown as
             "[●]" — not yet finalized. Let me search for the price band.
  ACTION   : search_document("issue price per share price band")
  OBSERVATION:
    Result 1: [Section: OBJECTS OF THE ISSUE, Page: 94]
    The Issue includes a fresh Issue of up to 32,40,000 Equity Shares
    at an Issue Price of Rs. [●] per Equity Share.

    Result 2: [Section: RISKS IN RELATION TO THE FIRST ISSUE, Page: 1]
    The face value of the Equity Shares is Rs. 10 each.

[Iteration 3]
  THOUGHT  : The fresh issue size is up to 32,40,000 Equity Shares.
             The exact amount in Rupees is not yet finalized.
             Face value is Rs. 10 per share. I have enough information.
  ANSWER   : The total fresh issue size is up to 32,40,000 Equity
             Shares (32.40 lakh shares). Face value is Rs. 10 per share.
             The rupee amount is yet to be determined (marked as [●]
             Lakhs in the DRHP). This is a 100% Fresh Issue with no OFS.
```

---

### Q2: "Who are the promoters and what is their experience?"

**8 iterations | 57.1s**

```
[Iteration 1]
  THOUGHT  : I need to search the DRHP document to find information
             about the promoters and their experience.
  ACTION   : search_document("Who are the promoters and what is their experience?")
  OBSERVATION:
    Result 1: [Section: EXPERIENCE OF OUR PROMOTERS, Page: 249]
    For details, refer to "Our Management" beginning on page 227.

    Result 3: [Section: OUR PROMOTERS, Page: 25]
    Mrs. Sunita Rani, Mr. Mohit Jindal, Mr. Rohit Jindal, Mr. Shubham Jindal.

[Iteration 2]
  THOUGHT  : I found the names but need more detail on their experience.
  ACTION   : search_document("promoters background experience Mrs. Sunita Rani
             Mr. Mohit Jindal Mr. Rohit Jindal Mr. Shubham Jindal management")
  OBSERVATION:
    Result 4: [Section: BRIEF BIOGRAPHIES OF OUR DIRECTORS, Page: 231]
    Mr. Mohit Jindal, aged 38 years, Chairman & Managing Director.
    Member of ICSI (2009), B.Com from Panjab University (2006),
    IIM Ahmedabad program (2024). 15 years experience in specialty chemicals.

[Iteration 3]
  THOUGHT  : Found info about Mohit Jindal. Need details on the others.
  ACTION   : search_document("Mrs. Sunita Rani biography experience director")
  OBSERVATION:
    Result 1: [Section: DETAILS OF OUR PROMOTERS, Page: 247]
    Mrs. Sunita Rani, aged 58 years. Sole proprietor of M/s SK Minerals.
    15 years experience in the specialty chemicals industry.

[Iteration 4–7]
  (Agent searches for Rohit Jindal and Shubham Jindal biographies
   across multiple sections of the document)

[Iteration 8]
  THOUGHT  : I have gathered sufficient information about all promoters.
  ANSWER   :
    1. Mrs. Sunita Rani (58 yrs) — Sole proprietor of M/s SK Minerals,
       15 years in specialty chemicals.
    2. Mr. Mohit Jindal (38 yrs) — Chairman & MD, B.Com, ICSI member,
       IIM Ahmedabad, 15 years in specialty chemicals.
    3. Mr. Rohit Jindal (36 yrs) — Executive Director since March 2025,
       originally Non-Executive Director (Feb 2022).
    4. Mr. Shubham Jindal (29 yrs) — Director, also holds directorships
       in SK Minerals Tech, One Link Tech, Quikbrick Developers.
```

---

### Q3: "What are the top 3 risk factors?"

**10 iterations | 64.9s | Max iterations reached**

This trace shows what happens when the agent can't find the answer —
the actual Risk Factors section (page 33) wasn't well-captured by the
section chunking heuristic.

```
[Iteration 1]
  THOUGHT  : I need to search the DRHP document for risk factors.
  ACTION   : search_document("top risk factors")
  OBSERVATION:
    Result 1: [Section: RISK FACTORS, Page: 28]
    "For details relating to risk factors, please refer section
     titled 'Risk Factors' beginning on page 33."
    (The section header points to page 33 but the actual content
     was chunked differently)

[Iteration 2]
  THOUGHT  : The results reference page 33 but don't contain the actual
             risk factors. Let me search with different keywords.
  ACTION   : search_document("risk factors page 33 internal external business risks")
  OBSERVATION: Same references — no actual risk factor content found.

[Iteration 3–4]
  THOUGHT  : Let me try searching for specific risk categories.
  ACTION   : search_document("revenue concentration customer dependency major risk")
  ACTION   : search_document("dependent reliance suppliers raw materials operations risk")
  OBSERVATION:
    Found: Dependency on imported raw materials & currency fluctuations.
    Found: Supply chain bottlenecks & logistics constraints.

[Iteration 5–8]
  (Agent searches for more specific risk factors using different
   keyword strategies — competition, regulatory, financial risks)

[Iteration 9–10]
  ACTION   : search_document("working capital debt borrowings interest rate financial risk")
  ACTION   : search_document("top customers concentration derive revenue significant portion")
  OBSERVATION:
    Found: 35%+ revenue from government customers.
    Found: Highly fragmented market with ~3000 players.

  ⚠ Max iterations (10) reached without a Final Answer.
  The agent returns a fallback message.
```

**Why it failed:** The DRHP's Risk Factors section (page 33–91) contains
long paragraphs without ALL-CAPS headings, so the section chunker grouped
them under broad headings that don't match "risk factor" search queries well.
This is a known limitation of the heading-based chunking approach.

---

## Return Format

`run_agent()` returns:

```python
{
    "answer":           str,           # final answer or fallback message
    "reasoning_trace":  list[dict],    # one dict per iteration
    "iterations":       int,           # how many loops it took
    "duration_seconds": float,         # wall clock time
}
```

Each step in `reasoning_trace`:

```python
{
    "iteration":    1,
    "thought":      "I need to find...",
    "action":       "search_document",     # or None on final step
    "action_input": "fresh issue size",    # or None on final step
    "observation":  "Result 1: [Section...",# or None on final step
    "answer":       None,                  # set only on final step
    "timestamp":    "2026-02-23T11:09:17"
}
```
