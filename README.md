# gaia-agent-azure

A **LangGraph** ReAct agent for the GAIA benchmark (Level 1, the 20 questions from the Hugging Face AI Agents Course, Unit 4). It runs on **Azure OpenAI / Microsoft Foundry** from **GitHub Codespaces**.

The original Hugging Face version passed the course with **55% (11/20)**. This port added file, image and audio handling, and reached **tool-grounded answers on 18 of 20 questions**. The remaining 2 are YouTube videos. The course was already certified, so these answers were not resubmitted for scoring.

AWS version: [gaia-agent-aws](https://github.com/GH-robin/gaia-agent-aws).

## Architecture

```mermaid
flowchart TD
    S([START]) --> A["assistant<br/>gpt-4.1 + tool schemas"]
    A -->|tool call| T["ToolNode<br/>web_search · fetch_webpage · run_python<br/>describe_image · transcribe_audio"]
    T --> A
    A -->|no tool call| E([END]) --> C["clean_answer<br/>last FINAL ANSWER line only"]
```

| Tool | Purpose |
|---|---|
| `web_search` | DuckDuckGo (`ddgs`) |
| `fetch_webpage` | Page → Markdown in 15k-character windows (tables included) |
| `run_python` | Calculations, Excel (pandas / openpyxl), attached code |
| `describe_image` | Image questions via gpt-4.1 vision |
| `transcribe_audio` | `gpt-4o-transcribe`, deployed in a second resource in East US 2 (not available in Japan East) |

## What made the difference

| Problem | Fix |
|---|---|
| All 5 attachment questions failed: the scoring API's `/files/{task_id}` returned 404 | Fallback download from the gated GAIA dataset on Hugging Face (`HF_TOKEN`) |
| Transcription returned `404 DeploymentNotFound` | Listed the deployments per resource with `curl`: the model was in the East US 2 resource. Added a separate endpoint and key for transcription |
| `429` token-rate limits as fetched pages piled up in context | Raised the deployment TPM. `max_retries=6` honours retry-after |
| Runs seemed to hang for minutes | Logged every tool call from the assistant node, and added timeouts to search and the LLM |
| Exact-match scoring | `clean_answer` keeps only the last `FINAL ANSWER` line and strips Markdown and trailing punctuation |

## Results by question type

| Type | Count | Status |
|---|---|---|
| Web search / Wikipedia | 10 | Answered with search and page evidence |
| Attachments (image, audio ×2, Python, Excel) | 5 | 0 → 5 after the dataset fallback and transcription |
| Reasoning / calculation | 3 | Answered |
| YouTube video | 2 | Not supported; guessed |

To keep the benchmark fair, the GAIA question text, gold answers and the agent's answers are **not** published here. `answers.json` stays local.

## Run it

Set these as **Codespaces** secrets (not Actions secrets); they take effect after a restart: `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_TRANSCRIBE_*`, `HF_TOKEN`, `HF_USERNAME`.

```bash
python run.py one     # one random question, with live tool-call log
python run.py all     # all 20, saved to answers.json (blank answers are retried)
python run.py submit  # submit to the course scoring API
```

**Next steps:** a YouTube transcript tool, a more stable search API, and deterministic handling when the agent cannot answer. The AWS port added timeouts, step-limit recovery and a fix for the answer-saving bug.
