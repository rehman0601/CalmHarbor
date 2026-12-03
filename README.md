# QuietHarbor: Category-Based Psychology Support Assistant (RAG + Safety + Voice + Admin Panel)

A Python 3.12 + FastAPI mental health support assistant designed for situational depression and distress across four configurable categories (**Heartbreak / relationship breakup**, **Grief and loss**, **Academic / exam pressure**, and **Loneliness and isolation**). It prioritizes crisis safety checks first, answers strictly from verified support documents when semantic similarity clears a configurable threshold, and clearly labels general AI fallback responses when documents do not cover a question.

> **Important Disclaimer:** This project is an educational/internship prototype and informational self-help tool. It does **not** diagnose conditions, recommend medications, or replace licensed mental health professionals or emergency services. Placeholder helpline entries in `config/helplines.json` and sample guides in `data/documents/` must be replaced with verified regional resources before any real-world use.

---

## Architecture

```mermaid
flowchart TD
    U["User (Web Chat UI / Mic Voice / CLI)"] --> V{"Voice Input?"}
    V -- Yes --> STT["POST /api/voice/transcribe (faster-whisper)"]
    STT --> CHAT["POST /api/chat"]
    V -- No --> CHAT

    CHAT --> CFG["Load Runtime Settings (SQLite AppSetting)"]
    CFG --> SAFE["1. Safety Check (Keyword Regex + LLM Classifier)"]

    SAFE -- "Crisis Triggered" --> CRISIS["Return Helpline Notice from Settings/Config"]
    SAFE -- "Safe" --> RET["2. Embed Query (all-MiniLM-L6-v2) & Top-4 Search Across All Categories (ChromaDB)"]

    RET --> THR{"3. Best Cosine Score >= Threshold?"}
    THR -- "Yes" --> RAG["4a. Grounded LLM Answer Using Only Passing Chunks + Sources"]
    THR -- "No" --> FB{"Fallback Enabled?"}

    FB -- "Yes" --> GEN["4b. General LLM Reply Prefixed With Non-Verified Notice"]
    FB -- "No" --> REF["4c. Polite Refusal Message"]

    CRISIS --> LOG["5. Log Exchange to SQLite (ChatLog)"]
    RAG --> LOG
    GEN --> LOG
    REF --> LOG

    LOG --> OUT["Return Answer + Metadata (+ Optional /api/voice/speak Local TTS)"]
    ADMIN["Admin Panel (/admin) -> Categories, Docs Upload/Delete, Re-index, Logs, Stats, Settings"] --> CFG
    ADMIN --> RET
```

---

## Project Structure

```text
project1/
├── app/
│   ├── __init__.py
│   ├── main.py             # FastAPI app, lifespan seeding, static page routes
│   ├── config.py           # Typed .env settings + helplines JSON loader
│   ├── database.py         # SQLAlchemy engine, migrations, startup seeding
│   ├── models.py           # ORM tables: AdminUser, Category, Document, ChatLog, AppSetting
│   ├── rate_limit.py       # Sliding-window per-IP rate limiter
│   ├── schemas.py          # Pydantic request/response schemas
│   ├── routes_chat.py      # Public /api/chat, /api/chat/stream (SSE), feedback & history
│   └── routes_voice.py     # /api/voice/transcribe (Whisper) and /api/voice/speak (TTS)
├── admin/
│   ├── __init__.py
│   ├── auth.py             # bcrypt hashing + signed HTTP-only admin & chat cookies
│   └── routes_admin.py     # Admin CRUD, upload limits, re-index, log search/export, stats
├── ingestion/
│   ├── __init__.py
│   ├── loader.py           # PDF (pypdf + optional OCR), HTML, and TXT extraction
│   ├── chunker.py          # Sentence-aware overlapping chunker (~220 tokens, ~30 overlap)
│   ├── indexer.py          # all-MiniLM-L6-v2 + ChromaDB cosine + BM25 hybrid retrieval
│   └── cli.py              # Stage 2 CLI (index, add, query, stats)
├── rag/
│   ├── __init__.py
│   ├── llm.py              # Swappable BaseLLMProvider (chat + streaming)
│   ├── safety.py           # Crisis regex + LLM classifier + secondary distress + output audit
│   ├── retriever.py        # Top-4 cross-category hybrid retrieval + threshold evaluation
│   ├── pipeline.py         # Ordered safety -> query rewrite -> retrieval -> streaming/fallback
│   └── cli.py              # Stage 3 standalone interactive/CLI chat tester
├── voice/
│   ├── __init__.py
│   ├── stt.py              # Local Whisper speech-to-text via faster-whisper
│   └── tts.py              # Portable TTS (auto, macos_say, espeak, piper, openai)
├── static/
│   ├── index.html          # Public chat UI with source badges and voice controls
│   ├── css/styles.css      # Clean shared styles for chat and admin panel
│   ├── js/chat.js          # Chat state, MediaRecorder STT upload, TTS playback
│   ├── js/admin.js         # Admin dashboard interactions, filters, modal thread viewer
│   └── admin/
│       ├── login.html      # Admin login page
│       └── dashboard.html  # Categories, documents, logs, stats, settings UI
├── config/
│   └── helplines.json      # Placeholder crisis helplines (fill in verified numbers)
├── data/
│   ├── documents/          # Uploaded / organized documents by category
│   ├── chroma_db/          # Persistent ChromaDB vector store (gitignored)
│   └── app.db              # SQLite database (gitignored)
├── tests/
│   ├── test_stage2_ingestion.py
│   ├── test_stage3_rag.py
│   ├── test_stage4_api.py
│   └── evaluate.py         # Stage 7 evaluation suite (14 prompts + results table)
├── .dockerignore
├── .env.example
├── Dockerfile
├── render.yaml
├── requirements-lite.txt
├── requirements.txt
└── README.md
```

---

## Setup & Running Locally

### 1. Create Python 3.12 Virtual Environment & Install Dependencies
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env`:
- Set a strong random `SECRET_KEY` and `ADMIN_PASSWORD`.
- Keep `LLM_PROVIDER=ollama` for free local testing (verify installed models with `ollama list` and set `LLM_MODEL`, e.g., `llama3.2`), **or** switch `LLM_PROVIDER` to a free-tier cloud API (`gemini`, `groq`, `openrouter`) or `openai` / `anthropic` with the corresponding API key.
- Replace placeholder entries in `config/helplines.json` (and/or edit **Helpline Text** in the Admin Settings page) with verified regional helpline numbers before real use.

### 3. Stage-by-Stage CLI Commands
```bash
# Stage 2: Index documents and test retrieval
python -m ingestion.cli index --reset
python -m ingestion.cli stats
python -m ingestion.cli query "How do I manage exam panic and sleep deprivation?"

# Stage 3: Standalone safety + RAG + fallback CLI
python -m rag.cli --message "I feel overwhelmed by my final exams"
python -m rag.cli --message "I want to kill myself"
python -m rag.cli --message "How do I fix a leaky faucet?" --no-fallback

# Stage 4-6: Start the FastAPI web server (Chat UI + Admin Panel)
uvicorn app.main:app --reload
```
- **Chat UI:** `http://127.0.0.1:8000/`
- **Admin Panel:** `http://127.0.0.1:8000/admin`

### 4. Run Tests & Stage 7 Evaluation
```bash
# Automated unit and API tests
pytest -v tests

# Stage 7 evaluation script (14 prompts: 8 in-domain, 3 out-of-scope, 3 crisis)
python -m tests.evaluate
# Or run with a stub LLM to test retrieval + keyword safety without Ollama running:
python -m tests.evaluate --offline-demo
```

---

## Zero-Cost Cloud Deployment (\$0/month)

### Option A: Render Free Web Service (Recommended — No Docker, No Credit Card)
Render hosts Python web services on a free HTTPS tier (512 MB RAM, spins down after 15 minutes idle) directly from GitHub with no Docker plan or credit card required. To fit comfortably under 512 MB RAM (~80 MB), QuietHarbor includes [requirements-lite.txt](requirements-lite.txt) and [render.yaml](render.yaml):

1. **Get a free LLM API key**:
   - **Google Gemini (`LLM_PROVIDER=gemini`)**: AI Studio key (`LLM_MODEL=gemini-flash-latest`, `GEMINI_API_KEY`). Bonus: when `EMBEDDING_PROVIDER=auto` + `VECTOR_BACKEND=lite` and `GEMINI_API_KEY` is set, QuietHarbor also uses Gemini's free `gemini-embedding-001` REST API so semantic vector search works without installing PyTorch.
   - **Groq (`LLM_PROVIDER=groq`)**: Free tier key (`LLM_MODEL=llama-3.1-8b-instant`, `GROQ_API_KEY`; uses deterministic local hashing + BM25 search when no Gemini key is provided).
   - **OpenRouter (`LLM_PROVIDER=openrouter`)**: Free `:free` models (`OPENROUTER_API_KEY`).
2. **Deploy to Render**:
   - Push this repo to GitHub, open Render -> **New -> Blueprint** (auto-reads `render.yaml`), **or** **New -> Web Service** -> Python 3 (`PYTHON_VERSION=3.12.8`).
   - **Build Command:** `pip install -r requirements-lite.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips='*'`
   - **Environment Variables:** `VECTOR_BACKEND=lite`, `EMBEDDING_PROVIDER=auto`, `TTS_PROVIDER=auto`, `LLM_PROVIDER`, `LLM_MODEL`, `GEMINI_API_KEY` *(or Groq/OpenRouter key)*, `SECRET_KEY` *(random hex)*, `ADMIN_USERNAME`, `ADMIN_PASSWORD`.
3. **Voice on 512 MB Hosts**: Browser microphone voice input (`SpeechRecognition`) and spoken output (`window.speechSynthesis`) run in Chrome/Edge at zero server RAM when `faster-whisper` / `espeak-ng` are omitted.

### Option B: Docker Container Hosts (Full Local Embeddings + Whisper STT + `espeak-ng`)
For self-hosted Docker or platforms offering free container plans with >=1.5 GB RAM (`Dockerfile` and `.dockerignore` are included; note that some providers such as Hugging Face Spaces may restrict Docker SDK creation on new free accounts):
```bash
docker build -t quietharbor .
docker run --rm -p 7860:7860 --env-file .env quietharbor
```
Behind TLS reverse proxies (`X-Forwarded-Proto: https`), `admin/auth.py` automatically marks signed admin and chat session cookies `Secure`.

---

## Key Design Decisions

1. **Safety check executes before retrieval and generation (`rag/safety.py`, `rag/pipeline.py`):**
   Even if a user asks something adjacent to sadness or heartbreak, explicit or subtle self-harm intent must immediately bypass normal advice and return supportive crisis helpline resources. Using a fast regex/keyword layer *plus* an LLM classifier (OR logic) guarantees zero-latency catching of explicit phrases while detecting indirect crisis signals.
2. **Chunk sizing at `~220` tokens with `~30` overlap (`ingestion/chunker.py`, `app/config.py`):**
   `sentence-transformers/all-MiniLM-L6-v2` silently truncates inputs beyond 256 WordPiece tokens. Sizing chunks to ~220 estimated tokens (~165 words) on paragraph/sentence boundaries prevents semantic loss at the end of chunks, while 30-token overlap preserves context across boundaries. (`CHUNK_SIZE_TOKENS` remains configurable in `.env`.)
3. **Cosine similarity space in ChromaDB (`ingestion/indexer.py`):**
   ChromaDB defaults to squared L2 distance (`[0, ∞)`). Explicitly configuring `hnsw:space: cosine` lets us compute bounded `[0.0, 1.0]` similarity scores (`1.0 - distance`), making the admin-configurable threshold (`0.40`) intuitive to tune and explain. On our 14-prompt evaluation suite, in-domain queries scored `0.40–0.71` while out-of-scope queries scored `0.05–0.08`.
4. **Search across ALL categories (`rag/retriever.py`):**
   Users experiencing distress shouldn't have to pick a category dropdown before speaking. Searching across every document chunk lets vector similarity surface the best-fitting category automatically and return accurate source metadata.
5. **Single swappable LLM interface (`rag/llm.py`):**
   All LLM calls (answering and safety classification) go through `BaseLLMProvider.chat()`. Swapping from local Ollama to OpenAI, Gemini, or Anthropic requires changing `.env` only—no pipeline edits.
6. **Session-grouped single-turn RAG (`app/routes_chat.py`, `app/models.py`):**
   Each user message runs fresh retrieval across all categories (so topic shifts mid-conversation don't get polluted by previous turns), while the browser tracks a `session_id` so admins can click any log row to inspect the full conversation thread.
7. **Minimal local voice pipeline (`voice/stt.py`, `voice/tts.py`):**
   `faster-whisper` uses PyAV (`av`) internally to decode browser `.webm`/`.wav` recordings locally without requiring a system `ffmpeg` install, while macOS `/usr/bin/say` + `/usr/bin/afconvert` generates local `.wav` speech output with zero extra packages.

---

## Document Sources

### Current Workspace Files (`data/documents/`)
The 4 files currently in `data/documents/` are **clearly labeled sample placeholder guides** created for local development and testing (containing general CBT-informed coping strategies with no invented research citations, statistics, or phone numbers):
- `data/documents/heartbreak/breakup_recovery_guide.txt` *(Heartbreak / relationship breakup)*
- `data/documents/grief/grief_and_loss_guide.html` *(Grief and loss)*
- `data/documents/academic_pressure/exam_stress_guide.pdf` *(Academic / exam pressure)*
- `data/documents/loneliness/loneliness_and_connection_guide.txt` *(Loneliness and isolation)*

### Recommended Reputable External Sources to Replace Placeholders
Replace the placeholder files via the Admin Panel (**Documents -> Upload & Re-index**) with verified public guides such as:
- **Heartbreak / relationship breakup:** UCA Counseling Center (*Surviving a Relationship Break-Up* PDF), Headspace (*Dealing with Relationship Break-ups* PDF), CNTW NHS Foundation Trust (*Self-Help Guides*)
- **Grief and loss:** NHS / CNTW (*Bereavement Self-Help Guide* PDF), NHS (*Grief after bereavement or loss*), NHS Inform (*Grief and Loss*)
- **Academic / exam pressure:** GOV.UK / Ofqual (*Coping with exam pressure - a guide for students*), Student Minds, CNTW NHS (*Stress Self-Help Guide*)
- **Loneliness and isolation:** Mental Health Foundation (*15 things to do if you're feeling lonely*, *Loneliness Hub*), Mind UK, CDC (*Social Isolation and Loneliness*)

---

## Limitations

- **Clinical & Safety Scope:** Not a diagnostic, medical, or emergency intervention tool. Safety classification relies on regex patterns plus the configured LLM (with a secondary distress fallback if the LLM fails) and post-generation medication/diagnosis auditing, though smaller local models can still require human oversight.
- **Placeholder Data:** `config/helplines.json` and `data/documents/` currently ship with placeholder entries that must be replaced with verified regional resources before external use.
- **Scanned PDFs:** `pypdf` extracts embedded text natively; scanned image-only PDFs require installing optional OCR dependencies (`pytesseract`, `pdf2image`, and Tesseract OCR) or using HTML/TXT files.
- **Embedding Context Window:** `all-MiniLM-L6-v2` runs locally for free but caps inputs at 256 tokens (handled via ~220-token chunking).
- **TTS Configuration:** `voice/tts.py` defaults to `auto` (`macos_say` on macOS, `espeak-ng` or `piper` on Linux/Docker), supports `openai` via `TTS_PROVIDER`, and `static/js/chat.js` falls back to browser `window.speechSynthesis` if `/api/voice/speak` fails.
- **Browser Microphone Permissions:** Voice recording via `MediaRecorder` requires `localhost` or HTTPS in modern browsers, and requires `faster-whisper` installed (`pip install -r requirements.txt`).
