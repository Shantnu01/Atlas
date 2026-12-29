# GAIA Agent (Atlas)

A **LangGraph**-based multi-tool AI agent built for the **GAIA benchmark** (Hugging Face Agents Course — Unit 4).

- **Latest submitted score:** `16/20` (**80.0%**)
- **Tools:** 20 tools across Web, Documents, Media, and sandboxed Python execution
- **LLM fallback chain:** Gemini 3.1 Flash Lite → Groq (`qwen/qwen3.8-27b`) → local Ollama (`qwen2.5:7b`)

---

## Architecture

![GAIA Research Agent Architecture](gaia_agent_linkedin.svg)

---

## Toolset (20 Tools)

| Category | Tools |
|---|---|
| **Web (6)** | `web_search`, `fallback_search`, `read_webpage`, `archived_webpage`, `wikipedia_search`, `wikipedia_page` |
| **Documents (7)** | `read_pdf`, `read_docx`, `read_pptx`, `read_excel`, `read_csv`, `read_text`, `extract_zip` |
| **Media (6)** | `analyze_image`, `analyze_video`, `youtube_transcript`, `analyze_youtube`, `transcribe_audio`, `chess_best_move` |
| **Compute (1)** | `execute_python` (isolated Docker container — no network, read-only, 256MB / 15s) |

---

## How to Use

### 1. Setup
```bash
python -m venv venv
venv\Scripts\activate      # Windows (or source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

### 2. Environment (`.env`)
```env
GOOGLE_API_KEY=...
GROQ_API_KEY=...
TAVILY_API_KEY=...
HF_USERNAME=...
HF_SPACE_URL=...
# Optional override
GEMINI_MODEL=gemini-3.1-flash-lite
```

### 3. Run a Single Question
```python
from agent import graph

result = graph.invoke({"question": "What is the capital of France?"})
print(result["final_answer"])
```

### 4. Run the Full Benchmark & Submit
```bash
python evaluation.py
```
Fetches the 20 GAIA questions, resolves attachments (from `attachments/` if the API returns 404), saves answers to `results.json`, and posts them to the Hugging Face scoring endpoint.

### 5. Run Tests
```bash
python -m pytest
```

---

## Certificate

![Certificate of Excellence — Hugging Face Agents Course](assets/certificate.webp)
