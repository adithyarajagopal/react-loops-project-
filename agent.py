import io
import json
import logging
import os
import re
import sys
import time
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOLS

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# Fix Windows cp1252 terminal — wrap stdout in UTF-8 so special chars don't crash
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── config ─────────────────────────────────────────────────────────────────────

OPENROUTER_API_KEY  = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL               = "anthropic/claude-opus-4-5"
MAX_ITERATIONS      = 10

# ── logging ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ── compiled regex patterns ────────────────────────────────────────────────────

# Try Final Answer first — prefer termination over another tool call
_PATTERN_ANSWER = re.compile(
    r"Thought:\s*(?P<thought>.+?)\nFinal Answer:\s*(?P<answer>.+)",
    re.DOTALL | re.IGNORECASE,
)

# Tool-call pattern
_PATTERN_ACTION = re.compile(
    r"Thought:\s*(?P<thought>.+?)\nAction:\s*(?P<action>\w+)\s*\nAction Input:\s*(?P<action_input>.+)",
    re.DOTALL | re.IGNORECASE,
)


# ── parse_response ─────────────────────────────────────────────────────────────

def parse_response(text: str) -> dict:
    """
    Parse raw LLM output into a structured dict.

    The LLM must produce either:
      Thought: ...
      Action: <tool_name>
      Action Input: <input>

    or:
      Thought: ...
      Final Answer: <answer>

    Returns
    -------
    dict with keys: thought, action, action_input, answer
    Missing fields are None. Both (action + action_input) or answer will be set.
    """
    text = text.strip()

    # Strip markdown code fences if the model wrapped its output
    text = re.sub(r"^```[a-z]*\n?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n?```$", "", text)
    text = text.strip()

    # Try Final Answer branch first
    m = _PATTERN_ANSWER.search(text)
    if m:
        return {
            "thought":      m.group("thought").strip(),
            "action":       None,
            "action_input": None,
            "answer":       m.group("answer").strip(),
        }

    # Try tool-call branch
    m = _PATTERN_ACTION.search(text)
    if m:
        return {
            "thought":      m.group("thought").strip(),
            "action":       m.group("action").strip(),
            "action_input": m.group("action_input").strip(),
            "answer":       None,
        }

    # Fallback — unrecognised format
    logger.warning("parse_response: unrecognised format. Raw: %s", text[:300])
    return {
        "thought":      text,
        "action":       None,
        "action_input": None,
        "answer":       None,
    }


# ── system prompt ──────────────────────────────────────────────────────────────

def _build_system_prompt() -> str:
    """Build the ReAct system prompt dynamically from the TOOLS registry."""
    tool_lines = []
    for name, meta in TOOLS.items():
        tool_lines.append(
            f"- {name}: {meta['description']}\n"
            f"  Input: {meta['input_description']}"
        )
    tools_block = "\n".join(tool_lines)
    tool_names  = ", ".join(TOOLS.keys())

    return f"""You are a reasoning agent that answers questions by thinking step-by-step and using tools.

## Available Tools

{tools_block}

## Output Format

You MUST respond using EXACTLY one of these two formats. Do not add any text before "Thought:" or after the last line.

Format 1 — when you need to use a tool:
Thought: <your reasoning about what to do next>
Action: <tool_name>
Action Input: <the exact string input for the tool>

Format 2 — when you have enough information to answer:
Thought: <your final reasoning>
Final Answer: <your complete answer to the user's question>

## Rules

1. Always begin your response with "Thought:".
2. "Action:" must be exactly one of: {tool_names}.
3. "Action Input:" must be a plain string — never JSON, never a dict.
4. After you receive an "Observation:", continue with another Thought.
5. Never fabricate Observations — only use what you are shown.
6. When you have sufficient information, use Final Answer instead of another Action.
7. Do not wrap your response in markdown code blocks."""


# ── observation formatter ──────────────────────────────────────────────────────

def _format_observation(tool_name: str, result) -> str:
    """Convert a tool's return value to a readable Observation string for the LLM."""

    if tool_name == "search_document":
        if not result:
            return "Observation: No relevant sections found in the document."
        parts = []
        for i, chunk in enumerate(result, 1):
            snippet = chunk["text"][:500].encode("utf-8", errors="replace").decode("utf-8")
            parts.append(f"Result {i}: {chunk['citation']}\n{snippet}")
        return "Observation:\n" + "\n\n".join(parts)

    elif tool_name == "calculate":
        return f"Observation: {result['expression']} = {result['result']}"

    elif tool_name == "web_search":
        if not result:
            return "Observation: No web results found."
        parts = []
        for i, r in enumerate(result, 1):
            title   = r["title"].encode("utf-8", errors="replace").decode("utf-8")
            content = r["content"][:400].encode("utf-8", errors="replace").decode("utf-8")
            parts.append(f"Result {i}: {title}\nURL: {r['url']}\n{content}")
        return "Observation:\n" + "\n\n".join(parts)

    else:
        return f"Observation: {json.dumps(result, default=str)}"


# ── tool executor ──────────────────────────────────────────────────────────────

def _execute_tool(tool_name: str, tool_input: str) -> str:
    """
    Look up the tool, call it with tool_input, return an Observation string.
    Never raises — errors are formatted as Observation: Error: ... strings.
    """
    if tool_name not in TOOLS:
        known = ", ".join(TOOLS.keys())
        return f"Observation: Error: Unknown tool '{tool_name}'. Available tools: {known}."

    tool_fn = TOOLS[tool_name]["function"]
    try:
        result = tool_fn(tool_input)
        return _format_observation(tool_name, result)
    except Exception as e:
        return f"Observation: Error: {type(e).__name__}: {e}"


# ── ReAct loop ─────────────────────────────────────────────────────────────────

def run_agent(question: str) -> dict:
    """
    Run the ReAct loop for up to MAX_ITERATIONS steps.

    Parameters
    ----------
    question : str — the user's question

    Returns
    -------
    dict with keys:
        answer           : str
        reasoning_trace  : list[dict]
        iterations       : int
        duration_seconds : float
    """
    start_time    = time.time()
    system_prompt = _build_system_prompt()
    client        = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)

    # Seed conversation history
    history = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": question},
    ]

    reasoning_trace: list[dict] = []

    logger.info("=" * 60)
    logger.info("Agent started")
    logger.info("Question: %s", question)
    logger.info("=" * 60)

    for iteration in range(1, MAX_ITERATIONS + 1):
        logger.info("--- Iteration %d / %d ---", iteration, MAX_ITERATIONS)

        # ── LLM call ──────────────────────────────────────────────────────────
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=1024,
            messages=history,
        )
        raw_text = response.choices[0].message.content
        logger.info("LLM response:\n%s", raw_text)

        # ── Parse ─────────────────────────────────────────────────────────────
        parsed       = parse_response(raw_text)
        thought      = parsed["thought"]
        action       = parsed["action"]
        action_input = parsed["action_input"]
        answer       = parsed["answer"]

        logger.info("Thought: %s", thought)

        # ── Final Answer branch ───────────────────────────────────────────────
        if answer is not None:
            logger.info("Final Answer: %s", answer)
            reasoning_trace.append({
                "iteration":    iteration,
                "thought":      thought,
                "action":       None,
                "action_input": None,
                "observation":  None,
                "answer":       answer,
                "timestamp":    datetime.utcnow().isoformat(),
            })
            duration = round(time.time() - start_time, 3)
            logger.info("Completed in %d iteration(s), %.3fs", iteration, duration)
            return {
                "answer":           answer,
                "reasoning_trace":  reasoning_trace,
                "iterations":       iteration,
                "duration_seconds": duration,
            }

        # ── Parse-failure guard ───────────────────────────────────────────────
        if action is None:
            logger.warning("Iteration %d: parse failure — no action or answer found.", iteration)
            history.append({"role": "assistant", "content": raw_text})
            history.append({
                "role":    "user",
                "content": (
                    "Your response did not follow the required format. "
                    "Please respond with EXACTLY:\n\n"
                    "Thought: <your reasoning>\n"
                    "Action: <tool_name>\n"
                    "Action Input: <input>\n\n"
                    "OR:\n\n"
                    "Thought: <your reasoning>\n"
                    "Final Answer: <answer>"
                ),
            })
            continue

        # ── Tool execution branch ─────────────────────────────────────────────
        logger.info("Action: %s", action)
        logger.info("Action Input: %s", action_input)

        observation = _execute_tool(action, action_input)
        logger.info("Observation: %s", observation[:400])

        reasoning_trace.append({
            "iteration":    iteration,
            "thought":      thought,
            "action":       action,
            "action_input": action_input,
            "observation":  observation,
            "answer":       None,
            "timestamp":    datetime.utcnow().isoformat(),
        })

        # ── Update conversation history ────────────────────────────────────────
        history.append({"role": "assistant", "content": raw_text})
        history.append({"role": "user",      "content": observation})

    # ── Max iterations exhausted ───────────────────────────────────────────────
    logger.warning("Max iterations (%d) reached without a Final Answer.", MAX_ITERATIONS)
    duration = round(time.time() - start_time, 3)
    fallback = "The agent reached the maximum number of iterations without producing a final answer."
    return {
        "answer":           fallback,
        "reasoning_trace":  reasoning_trace,
        "iterations":       MAX_ITERATIONS,
        "duration_seconds": duration,
    }


# ── __main__ ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    question = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else (
            "What is the total fresh issue size of the company, "
            "and if the face value is Rs. 10, how many shares is that "
            "per lakh of rupees of issue size?"
        )
    )

    result = run_agent(question)

    print("\n" + "=" * 60)
    print("REASONING TRACE")
    print("=" * 60)
    for step in result["reasoning_trace"]:
        print(f"\n[Iteration {step['iteration']}] {step['timestamp']}")
        print(f"  Thought      : {step['thought'][:200]}")
        if step["action"]:
            print(f"  Action       : {step['action']}")
            print(f"  Action Input : {step['action_input']}")
            obs_preview = (step["observation"] or "")[:300].encode("utf-8", errors="replace").decode("utf-8")
            print(f"  Observation  : {obs_preview}...")
        if step["answer"]:
            ans = step["answer"].encode("utf-8", errors="replace").decode("utf-8")
            print(f"  Final Answer : {ans}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    ans = result["answer"].encode("utf-8", errors="replace").decode("utf-8")
    print(f"Answer     : {ans}")
    print(f"Iterations : {result['iterations']}")
    print(f"Duration   : {result['duration_seconds']}s")
