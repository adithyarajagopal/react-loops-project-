import ast
import operator
import os
import sys

from dotenv import load_dotenv

# ── import query_vectorstore from sibling project ────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 's45-rag'))
from embed import query_vectorstore

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# ── Tavily API key ─────────────────────────────────────────────────────────────
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

# ── safe AST evaluator helpers ─────────────────────────────────────────────────
_SAFE_BIN_OPS = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.Pow:      operator.pow,
    ast.Mod:      operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_SAFE_UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Only numeric constants are allowed, got: {type(node.value).__name__}")
        return node.value
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _SAFE_BIN_OPS:
            raise ValueError(f"Operator '{op_type.__name__}' is not allowed")
        left  = _eval_node(node.left)
        right = _eval_node(node.right)
        return _SAFE_BIN_OPS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _SAFE_UNARY_OPS:
            raise ValueError(f"Operator '{op_type.__name__}' is not allowed")
        return _SAFE_UNARY_OPS[op_type](_eval_node(node.operand))
    else:
        raise ValueError(f"Unsupported expression node: '{type(node).__name__}'")


# ── public tools ───────────────────────────────────────────────────────────────

def search_document(query: str, n_results: int = 5) -> list[dict]:
    """
    Search the DRHP vectorstore for chunks relevant to the query.

    Parameters
    ----------
    query     : str — natural-language search phrase
    n_results : int — number of chunks to return (default 5)

    Returns
    -------
    list[dict] with keys: section, page_number, text, citation, distance
    """
    raw = query_vectorstore(query, n_results=n_results)
    results = []
    for chunk in raw:
        results.append({
            "section":     chunk["section"],
            "page_number": chunk["page_number"],
            "text":        chunk["text"],
            "citation":    f"[Section: {chunk['section']}, Page: {chunk['page_number']}]",
            "distance":    chunk["distance"],
        })
    return results


def calculate(expression: str) -> dict:
    """
    Safely evaluate a math expression without using eval().

    Supported: +, -, *, /, **, %, // and numeric constants (int/float).
    Raises ValueError for anything outside this set.

    Parameters
    ----------
    expression : str — math expression (e.g. '(10 * 1.5) / 3')

    Returns
    -------
    dict with keys: expression, result
    """
    try:
        tree = ast.parse(expression.strip(), mode='eval')
    except SyntaxError as e:
        raise ValueError(f"Invalid expression syntax: {e}")

    result = _eval_node(tree.body)
    return {"expression": expression, "result": result}


def web_search(query: str, n_results: int = 3) -> list[dict]:
    """
    Search the web via Tavily and return the top results.

    Parameters
    ----------
    query     : str — search query
    n_results : int — number of results to return (default 3)

    Returns
    -------
    list[dict] with keys: title, url, content
    """
    from tavily import TavilyClient
    client   = TavilyClient(api_key=TAVILY_API_KEY)
    response = client.search(query, max_results=n_results)
    results  = []
    for r in response.get("results", [])[:n_results]:
        results.append({
            "title":   r.get("title", ""),
            "url":     r.get("url", ""),
            "content": r.get("content", ""),
        })
    return results


# ── tools registry ─────────────────────────────────────────────────────────────

TOOLS = {
    "search_document": {
        "function":          search_document,
        "description":       "Search the DRHP prospectus for relevant sections. Use for questions about the company, issue details, financials, risk factors, or promoters.",
        "input_description": "A natural-language query string (e.g. 'Who are the promoters?', 'What is the issue size?').",
    },
    "calculate": {
        "function":          calculate,
        "description":       "Safely evaluate a mathematical expression and return the numeric result. No code execution — pure arithmetic only.",
        "input_description": "A math expression string (e.g. '2 + 2', '(10 * 1.5) / 3', '2 ** 8'). Supports +, -, *, /, **, %, //.",
    },
    "web_search": {
        "function":          web_search,
        "description":       "Search the web via Tavily and return the top 3 results with title, URL, and content snippet. Use for current events or information not in the DRHP.",
        "input_description": "A search query string (e.g. 'SK Minerals grey market premium', 'IPO allotment status 2025').",
    },
}


# ── smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Tool: calculate")
    print("=" * 60)
    exprs = ["2 + 2", "(100 * 32.4) / 12", "2 ** 8", "10 % 3"]
    for expr in exprs:
        result = calculate(expr)
        print(f"  {result['expression']} = {result['result']}")

    print()
    print("=" * 60)
    print("Tool: search_document")
    print("=" * 60)
    chunks = search_document("Who are the promoters?", n_results=2)
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}] {c['citation']}")
        print(f"      {c['text'][:200].encode('utf-8', errors='replace').decode('utf-8')}...")
        print()

    print("=" * 60)
    print("Tool: web_search  (requires valid TAVILY_API_KEY)")
    print("=" * 60)
    if TAVILY_API_KEY.startswith("tvly-your"):
        print("  Skipped — set TAVILY_API_KEY env var to test.")
    else:
        results = web_search("SK Minerals IPO India", n_results=3)
        for i, r in enumerate(results, 1):
            print(f"  [{i}] {r['title']}")
            print(f"       {r['url']}")
            print(f"       {r['content'][:150]}...")
            print()
