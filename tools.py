from langchain.tools import tool
import os
import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


def get_secret(key: str, default: str | None = None) -> str | None:
    """Read a secret from st.secrets first, falling back to os.getenv."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    val = os.getenv(key)
    return val.strip() if val and val.strip() else default


def _get_tavily_client() -> TavilyClient:
    api_key = get_secret("TAVILY_API_KEY")
    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY is not configured. Add it to Streamlit Secrets or your .env file."
        )
    return TavilyClient(api_key=api_key)


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic . Returns Titles, URLs and snippets."""
    tavily = _get_tavily_client()
    try:
        results = tavily.search(query=query, max_results=5)
    except Exception as exc:
        raise RuntimeError(f"Tavily web search error: {exc}") from exc

    out = []
    for r in results.get("results", []):
        out.append(
            f"Title:{r['title']}\nURL:{r['url']}\nSnippet:{r['content'][:300]}\n"
        )

    return "\n-----\n".join(out) if out else "No search results found."

@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    clean_url = url.strip().rstrip(".,;)]】>\"'")
    try:
        resp = requests.get(clean_url, timeout=(5, 8), headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape URL:{str(e)}"

