from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from tools import get_secret, scrape_url, web_search

load_dotenv()

_OPENAI_COMPAT_PROVIDERS = {
    "groq": {
        "secret_key": "GROQ_API_KEY",
        "model_secret": "GROQ_MODEL",
        "default_model": "openai/gpt-oss-120b",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "openrouter": {
        "secret_key": "OPENROUTER_API_KEY",
        "model_secret": "OPENROUTER_MODEL",
        "default_model": "openai/gpt-4o-mini",
        "base_url": "https://openrouter.ai/api/v1",
    },
    "openai": {
        "secret_key": "OPENAI_API_KEY",
        "model_secret": "OPENAI_MODEL",
        "default_model": "gpt-4o-mini",
        "base_url": None,
    },
}

_ALL_PROVIDERS = ("gemini", "groq", "openrouter", "openai")


def extract_text(message) -> str:
    """Normalize an AIMessage or content payload (str or block list) to plain text."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if parts:
            return "\n".join(p for p in parts if p)
    return str(content)


def get_llm():
    """Resolve a working chat model from Streamlit Secrets or environment variables."""
    preferred = (get_secret("LLM_PROVIDER") or "").lower()
    if preferred and preferred not in _ALL_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{preferred}'. Choose from: {', '.join(_ALL_PROVIDERS)}."
        )

    order = (preferred,) if preferred else _ALL_PROVIDERS

    for provider in order:
        if provider == "gemini":
            api_key = get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")
            if not api_key:
                continue
            model = get_secret("GEMINI_MODEL", "gemini-2.5-flash")
            return ChatGoogleGenerativeAI(
                model=model,
                google_api_key=api_key,
                max_retries=2,
                timeout=60,
            )

        cfg = _OPENAI_COMPAT_PROVIDERS[provider]
        api_key = get_secret(cfg["secret_key"])
        if not api_key:
            continue
        model = get_secret(cfg["model_secret"], cfg["default_model"])
        kwargs = {
            "model": model,
            "api_key": api_key,
            "temperature": 0.2,
            "max_retries": 2,
            "timeout": 60,
        }
        if cfg["base_url"]:
            kwargs["base_url"] = cfg["base_url"]
        return ChatOpenAI(**kwargs)

    raise ValueError(
        "No LLM API key configured. Set GEMINI_API_KEY (recommended), GROQ_API_KEY, "
        "OPENROUTER_API_KEY, or OPENAI_API_KEY in Streamlit Secrets or .env."
    )


# 1st agent
def build_search_agent():
    return create_agent(
        model=get_llm(),
        tools=[web_search],
        system_prompt=(
            "You are a research search assistant. Use web_search with a non-empty string "
            "`query` argument to gather recent, reliable sources. Always include the exact "
            "verbatim https:// URLs returned by web_search in a Sources list at the end."
        ),
    )


# 2nd agent
def build_reader_agent():
    return create_agent(
        model=get_llm(),
        tools=[scrape_url],
        system_prompt=(
            "You are a research reader assistant. Use scrape_url with a valid string "
            "`url` argument from the search results to extract detailed content."
        ),
    )


# writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])


def build_writer_chain():
    return writer_prompt | get_llm() | StrOutputParser()


writer_chain = RunnableLambda(lambda inputs: build_writer_chain().invoke(inputs))


# critic chain
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])


def build_critic_chain():
    return critic_prompt | get_llm() | StrOutputParser()


critic_chain = RunnableLambda(lambda inputs: build_critic_chain().invoke(inputs))