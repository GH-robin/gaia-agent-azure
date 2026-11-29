"""GAIA final assignment agent built with LangGraph (Azure OpenAI / Microsoft Foundry version).

Runs in GitHub Codespaces. The LLM is called through the Azure OpenAI v1 API
(OpenAI-compatible endpoint: https://<resource>.openai.azure.com/openai/v1/).

Required Codespaces secrets (environment variables):
  AZURE_OPENAI_ENDPOINT    e.g. https://my-gaia-aoai.openai.azure.com/
  AZURE_OPENAI_API_KEY     KEY 1 of the Azure resource
  AZURE_OPENAI_DEPLOYMENT  deployment name, e.g. gpt-4.1
Optional:
  AZURE_TRANSCRIBE_DEPLOYMENT  deployment name of a speech-to-text model (whisper / gpt-4o-transcribe)
  TEMPERATURE                  default "0". Set to "" for reasoning models (o-series, gpt-5) that reject it.
"""
import base64
import contextlib
import io
import mimetypes
import os
import re
import tempfile
import traceback
from typing import Annotated, TypedDict

import requests
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

API_URL = "https://agents-course-unit4-scoring.hf.space"
USER_AGENT = "GAIA-course-agent/1.0 (educational project; python-requests)"


def _azure_base_url() -> str:
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
    if not endpoint.endswith("/openai/v1"):
        endpoint += "/openai/v1"
    return endpoint + "/"


def _deployment() -> str:
    return os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")


SYSTEM_PROMPT = """You are a careful research assistant answering questions from the GAIA benchmark.

How to work:
- Think step by step. Use tools to look things up instead of guessing.
- Use web_search to find sources, then fetch_webpage to read the most promising page (Wikipedia is often useful).
- Use run_python for any calculation, counting, sorting, or for reading attached files (pandas is available).
- Use describe_image for attached images and transcribe_audio for attached audio files.
- Read the question very carefully, including tricky details and the exact answer format requested.

How to answer:
- When you are done, end your reply with a line of the form:
FINAL ANSWER: <answer>
- <answer> must be as short as possible: a number, a few words, or a comma-separated list.
- Never put explanations, markdown or apologies in <answer>. If unsure, give your single best guess.
- Numbers: no thousands separators and no units unless the question asks for them.
- Strings: no articles or abbreviations unless asked; write digits as numerals unless told otherwise.
- Follow any formatting the question requests (ordering, capitalization, decimal places, etc.).
"""


# ---------------------------------------------------------------- tools
@tool
def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and short snippets of the top results."""
    from ddgs import DDGS

    try:
        results = DDGS(timeout=15).text(query, max_results=6)
    except Exception as e:
        return f"Search error: {e}. Try a different query or fetch a Wikipedia URL directly."
    if not results:
        return "No results."
    return "\n\n".join(
        f"{r.get('title')}\n{r.get('href')}\n{r.get('body')}" for r in results
    )


@tool
def fetch_webpage(url: str, start: int = 0) -> str:
    """Fetch a web page and return its text as Markdown (tables included).
    Output is limited to 15000 characters; pass start=15000, 30000, ... to read further."""
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    try:
        resp = requests.get(url, timeout=20, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
    except Exception as e:
        return f"Fetch error: {e}"
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = re.sub(r"\n{3,}", "\n\n", markdownify(str(soup)))
    chunk = text[start : start + 15000]
    if start + 15000 < len(text):
        chunk += f"\n\n[... truncated, total {len(text)} chars. Use start={start + 15000} to continue]"
    return chunk


_PY_GLOBALS: dict = {}


@tool
def run_python(code: str) -> str:
    """Execute Python code and return what it prints. Always use print() to show results.
    pandas and openpyxl are available. Variables persist between calls within one question."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, _PY_GLOBALS)
    except Exception:
        return buf.getvalue() + "\n" + traceback.format_exc(limit=2)
    out = buf.getvalue()
    return out[:10000] if out else "(no output - use print())"


@tool
def describe_image(path: str, question: str) -> str:
    """Look at a local image file (png/jpg) and answer a question about it.
    Be specific in `question`, e.g. 'List every piece on the chessboard with its square'."""
    from openai import OpenAI

    try:
        mime = mimetypes.guess_type(path)[0] or "image/png"
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        client = OpenAI(base_url=_azure_base_url(), api_key=os.environ["AZURE_OPENAI_API_KEY"])
        resp = client.chat.completions.create(
            model=_deployment(),
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }],
        )
        return resp.choices[0].message.content or "(empty)"
    except Exception as e:
        return f"Image error: {e}"


@tool
def transcribe_audio(path: str) -> str:
    """Transcribe a local audio file (mp3/wav/m4a) to text."""
    from openai import AzureOpenAI, OpenAI

    deployment = os.environ.get("AZURE_TRANSCRIBE_DEPLOYMENT")
    if not deployment:
        return "Audio transcription is not configured (AZURE_TRANSCRIBE_DEPLOYMENT is not set)."
    endpoint = os.environ.get("AZURE_TRANSCRIBE_ENDPOINT", os.environ["AZURE_OPENAI_ENDPOINT"]).rstrip("/")
    key = os.environ.get("AZURE_TRANSCRIBE_API_KEY", os.environ["AZURE_OPENAI_API_KEY"])
    errors = []
    for make_client in (
        lambda: OpenAI(base_url=endpoint + "/openai/v1/", api_key=key),
        lambda: AzureOpenAI(azure_endpoint=endpoint, api_key=key, api_version="2025-03-01-preview"),
    ):
        try:
            with open(path, "rb") as f:
                return make_client().audio.transcriptions.create(model=deployment, file=f).text
        except Exception as e:
            errors.append(str(e))
    return "Transcription error: " + " | ".join(errors)

TOOLS = [web_search, fetch_webpage, run_python, describe_image, transcribe_audio]


# ---------------------------------------------------------------- graph
class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_graph():
    kwargs = {}
    temperature = os.environ.get("TEMPERATURE", "0")
    if temperature != "":
        kwargs["temperature"] = float(temperature)
    llm = ChatOpenAI(
        model=_deployment(),  # on Azure, "model" is the deployment name
        base_url=_azure_base_url(),
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        timeout=120,
        max_retries=2,
        **kwargs,
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    def assistant(state: State):
        msg = llm_with_tools.invoke(state["messages"])
        for tc in getattr(msg, "tool_calls", None) or []:
            print(f"  -> {tc['name']}({str(tc['args'])[:120]})", flush=True)
        return {"messages": [msg]}
    
    graph = StateGraph(State)
    graph.add_node("assistant", assistant)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "assistant")
    graph.add_conditional_edges("assistant", tools_condition)  # tool call -> tools, else END
    graph.add_edge("tools", "assistant")
    return graph.compile()


# ---------------------------------------------------------------- helpers
def download_task_file(task_id: str, file_name: str) -> str:
    path = os.path.join(tempfile.gettempdir(), file_name)
    sources = [(f"{API_URL}/files/{task_id}", {})]
    token = os.environ.get("HF_TOKEN")
    if token:
        sources.append((
            f"https://huggingface.co/datasets/gaia-benchmark/GAIA/resolve/main/2023/validation/{file_name}",
            {"Authorization": f"Bearer {token}"},
        ))
    errors = []
    for url, headers in sources:
        try:
            resp = requests.get(url, headers=headers, timeout=60)
            resp.raise_for_status()
            with open(path, "wb") as f:
                f.write(resp.content)
            return path
        except Exception as e:
            errors.append(f"{url} -> {e}")
    raise RuntimeError(" / ".join(errors))

def clean_answer(content) -> str:
    if isinstance(content, list):  # some providers return content blocks
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    text = (content or "").strip()
    matches = re.findall(r"FINAL ANSWER:?\s*(.*)", text, re.I)
    if matches:
        text = matches[-1]  # use the last FINAL ANSWER line only
    text = text.splitlines()[0] if text else ""
    text = re.sub(r"[*_`]+", "", text)  # drop markdown emphasis
    return text.strip().strip('"').rstrip(".").strip()


# ---------------------------------------------------------------- agent
class BasicAgent:
    def __init__(self):
        self.graph = build_graph()
        print(f"BasicAgent initialized with Azure deployment {_deployment()}")

    def __call__(self, question: str, task_id: str | None = None, file_name: str | None = None) -> str:
        _PY_GLOBALS.clear()
        prompt = question
        if task_id and file_name:
            try:
                path = download_task_file(task_id, file_name)
                prompt += (
                    f"\n\nAttached file saved at: {path}\n"
                    "(Read data/code files with run_python, images with describe_image, "
                    "audio with transcribe_audio.)"
                )
            except Exception as e:
                prompt += f"\n\n(The attached file could not be downloaded: {e})"
        try:
            result = self.graph.invoke(
                {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(prompt)]},
                config={"recursion_limit": 30},
            )
            answer = clean_answer(result["messages"][-1].content)
        except Exception as e:
            print(f"Agent error: {e}")
            answer = ""
        print(f"Answer: {answer!r}")
        return answer
