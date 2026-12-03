from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from tools import get_secret, scrape_url, web_search

load_dotenv()

_GROQ_FALLBACK_MODELS = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
)

_OPENAI_COMPAT_PROVIDERS = {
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

_ALL_PROVIDERS = ("groq", "gemini", "openrouter", "openai")
MAX_CRITIC_REPORT_CHARS = 6000
_CACHED_GROQ_MODEL: str | None = None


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


def _provider_order() -> tuple[str, ...]:
    preferred = (get_secret("LLM_PROVIDER") or "").lower()
    if preferred and preferred not in _ALL_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{preferred}'. Choose from: {', '.join(_ALL_PROVIDERS)}."
        )
    if preferred:
        return (preferred,) + tuple(p for p in _ALL_PROVIDERS if p != preferred)
    return _ALL_PROVIDERS


def _groq_model_candidates() -> list[str]:
    custom = get_secret("GROQ_MODEL")
    candidates: list[str] = []
    for m in [custom, _CACHED_GROQ_MODEL, *_GROQ_FALLBACK_MODELS]:
        if m and m not in candidates:
            candidates.append(m)
    return candidates


def _build_llm_for_provider(provider: str, model_override: str | None = None):
    if provider == "groq":
        api_key = get_secret("GROQ_API_KEY")
        if not api_key:
            return None
        model = model_override or _groq_model_candidates()[0]
        return ChatGroq(
            model=model,
            api_key=api_key,
            temperature=0.2,
            max_retries=3,
            timeout=45,
        )

    if provider == "gemini":
        api_key = get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")
        if not api_key:
            return None
        model = model_override or get_secret("GEMINI_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash"
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            max_retries=2,
            timeout=45,
        )

    cfg = _OPENAI_COMPAT_PROVIDERS[provider]
    api_key = get_secret(cfg["secret_key"])
    if not api_key:
        return None
    model = model_override or get_secret(cfg["model_secret"], cfg["default_model"]) or cfg["default_model"]
    kwargs = {
        "model": model,
        "api_key": api_key,
        "temperature": 0.2,
        "max_retries": 2,
        "timeout": 45,
    }
    if cfg["base_url"]:
        kwargs["base_url"] = cfg["base_url"]
    return ChatOpenAI(**kwargs)


def get_configured_providers() -> list[str]:
    """Return provider names that currently have an API key configured, in priority order."""
    configured = []
    for provider in _provider_order():
        if provider == "groq":
            if get_secret("GROQ_API_KEY"):
                configured.append(provider)
        elif provider == "gemini":
            if get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY"):
                configured.append(provider)
        elif get_secret(_OPENAI_COMPAT_PROVIDERS[provider]["secret_key"]):
            configured.append(provider)
    if not configured:
        raise ValueError(
            "No LLM API key configured. Set GROQ_API_KEY (recommended), GEMINI_API_KEY, "
            "OPENROUTER_API_KEY, or OPENAI_API_KEY in Streamlit Secrets or .env."
        )
    return configured


def get_llm(provider: str | None = None, model: str | None = None):
    """Resolve a working chat model from Streamlit Secrets or environment variables."""
    if provider:
        llm = _build_llm_for_provider(provider, model_override=model)
        if llm is None:
            raise ValueError(f"API key for provider '{provider}' is not configured.")
        return llm

    for candidate in get_configured_providers():
        llm = _build_llm_for_provider(candidate, model_override=model)
        if llm is not None:
            return llm

    raise ValueError(
        "No LLM API key configured. Set GROQ_API_KEY (recommended), GEMINI_API_KEY, "
        "OPENROUTER_API_KEY, or OPENAI_API_KEY in Streamlit Secrets or .env."
    )


def _is_fallback_worthy_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if "tavily" in msg:
        return False
    markers = (
        "429",
        "402",
        "401",
        "403",
        "404",
        "500",
        "503",
        "resource_exhausted",
        "quota",
        "rate_limit",
        "rate limit",
        "billing",
        "credits",
        "insufficient_quota",
        "permission",
        "model_not_found",
        "tool_use_failed",
        "decommissioned",
    )
    return any(m in msg for m in markers)


def _call_with_optional_model(fn, provider: str, model: str | None):
    try:
        return fn(provider, model)
    except TypeError:
        return fn(provider)


def invoke_with_provider_fallback(fn_for_provider):
    """Run fn_for_provider across Groq models and configured providers on errors."""
    global _CACHED_GROQ_MODEL
    providers = get_configured_providers()
    targets: list[tuple[str, str | None]] = []
    for provider in providers:
        if provider == "groq":
            for groq_model in _groq_model_candidates():
                targets.append(("groq", groq_model))
        else:
            targets.append((provider, None))

    last_exc: Exception | None = None
    for idx, (provider, model_name) in enumerate(targets):
        try:
            result = _call_with_optional_model(fn_for_provider, provider, model_name)
            if provider == "groq" and model_name:
                _CACHED_GROQ_MODEL = model_name
            return result
        except Exception as exc:
            last_exc = exc
            if provider == "groq" and model_name == _CACHED_GROQ_MODEL:
                _CACHED_GROQ_MODEL = None
            has_next = idx < len(targets) - 1
            if has_next and _is_fallback_worthy_error(exc):
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No LLM providers configured.")


def truncate_report_for_critic(report: str, max_chars: int = MAX_CRITIC_REPORT_CHARS) -> str:
    """Cap very long reports passed to Critic Chain to avoid token/quota spikes."""
    if not report or len(report) <= max_chars:
        return report
    return (
        report[:max_chars].rstrip()
        + "\n\n[... Report truncated for critic review to stay within token limits ...]"
    )


# 1st agent
def build_search_agent(provider: str | None = None, model: str | None = None):
    return create_agent(
        model=get_llm(provider, model=model),
        tools=[web_search],
        system_prompt=(
            "You are a research search assistant. Use web_search with a non-empty string "
            "`query` argument to gather recent, reliable sources. Always include the exact "
            "verbatim https:// URLs returned by web_search in a Sources list at the end."
        ),
    )


# 2nd agent
def build_reader_agent(provider: str | None = None, model: str | None = None):
    return create_agent(
        model=get_llm(provider, model=model),
        tools=[scrape_url],
        system_prompt=(
            "You are a research reader assistant. Call scrape_url at most once or twice "
            "with a valid string `url` argument from the search results, then immediately "
            "summarize the extracted content without making additional tool calls."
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


def build_writer_chain(provider: str | None = None, model: str | None = None):
    return writer_prompt | get_llm(provider, model=model) | StrOutputParser()


writer_chain = RunnableLambda(
    lambda inputs: invoke_with_provider_fallback(
        lambda provider, model: build_writer_chain(provider, model=model).invoke(inputs)
    )
)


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


def build_critic_chain(provider: str | None = None, model: str | None = None):
    return critic_prompt | get_llm(provider, model=model) | StrOutputParser()


def _run_critic_with_fallback(inputs: dict) -> str:
    report = truncate_report_for_critic(str(inputs.get("report", "")))
    payload = {**inputs, "report": report}
    return invoke_with_provider_fallback(
        lambda provider, model: build_critic_chain(provider, model=model).invoke(payload)
    )


critic_chain = RunnableLambda(_run_critic_with_fallback)