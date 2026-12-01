from crewai.tools import tool
from ddgs import DDGS


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web and return the top results as title, url and snippet."""
    try:
        hits = DDGS().text(query, max_results=5)
    except Exception as e:  # network/rate-limit: return the error so the agent can adapt
        return f"Search failed: {e}"
    if not hits:
        return "No results."
    return "\n\n".join(f"{h['title']}\n{h['href']}\n{h['body']}" for h in hits)
