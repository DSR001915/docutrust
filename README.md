<div align="center">

<img src="assets/readme/banner.svg" alt="DocuTrust: a self-correcting RAG platform that grades its own retrieval before answering" width="100%"/>

<br/>

<a href="#-quickstart"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12"/></a>
<img src="https://img.shields.io/badge/FastAPI-WebSocket-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
<img src="https://img.shields.io/badge/LangGraph-State%20Machine-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangGraph"/>
<img src="https://img.shields.io/badge/ChromaDB-Vectors-FF6F61?style=for-the-badge" alt="ChromaDB"/>
<img src="https://img.shields.io/badge/MongoDB-Traces-47A248?style=for-the-badge&logo=mongodb&logoColor=white" alt="MongoDB"/>
<img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"/>

<a href="https://github.com/DSR001915/docutrust/actions/workflows/ci.yml"><img src="https://github.com/DSR001915/docutrust/actions/workflows/ci.yml/badge.svg" alt="CI status"/></a>
<img src="https://img.shields.io/badge/tests-71%20passing-3DDC84?style=flat-square&logo=pytest&logoColor=white" alt="71 tests passing"/>
<img src="https://img.shields.io/badge/mode-mock%20%7C%20local%20%7C%20API-F2A93B?style=flat-square" alt="Provider modes"/>
<img src="https://img.shields.io/badge/license-MIT-8C94A6?style=flat-square" alt="MIT license"/>

<h3>
  <a href="#-the-problem">Problem</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-quickstart">Quickstart</a> ·
  <a href="#-security">Security</a> ·
  <a href="#-internship--certifications">Certifications</a> ·
  <a href="#-author">Author</a> ·
  <a href="README-detailed.md">📘 Detailed docs</a>
</h3>

<sub>Want the deep dive? Architecture decisions, API reference, configuration, the interview Q&amp;A and more are in <a href="README-detailed.md"><b>README-detailed.md</b></a>.</sub>

</div>

<img src="assets/readme/divider.svg" width="100%" alt=""/>

## 🎯 The problem

Naive RAG (embed → fetch top-k → stuff into the LLM → generate) **can't tell when retrieval failed**. If the retrieved chunks are irrelevant, the LLM still writes a fluent, confident answer from whatever it was given. From the outside, a retrieval miss and a retrieval hit look identical.

**DocuTrust** closes that gap with the **Corrective RAG (CRAG)** pattern, built as an explicit [LangGraph](https://github.com/langchain-ai/langgraph) state machine. Every retrieval is scored by a cross-encoder and graded against tuned thresholds before it is allowed anywhere near the answer.

<table>
<tr>
<td width="33%" valign="top">

### 🟢 Answer
Retrieval graded **correct** → generate a cited answer from the chunks that individually cleared the relevance bar.

</td>
<td width="33%" valign="top">

### 🟠 Self-correct
Retrieval graded **ambiguous / incorrect** → rewrite the query and retrieve again, up to a hard cap.

</td>
<td width="33%" valign="top">

### 🔴 Escalate
Still poor after the cap → fall back to web search and **say so** in the answer, instead of bluffing.

</td>
</tr>
</table>

<img src="assets/readme/divider.svg" width="100%" alt=""/>

## ⚙️ How it works

<div align="center">
<img src="assets/readme/pipeline.svg" alt="CRAG pipeline: retrieve, grade, then generate; or rewrite and retry up to twice; or escalate to web fallback and corrective generation" width="100%"/>
</div>

The iteration cap is enforced in [`backend/graph/edges.py`](backend/graph/edges.py), so the correction loop **always terminates**, and a test pins that guarantee down. The full node-by-node breakdown is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

<details>
<summary><b>📐 Text version of the graph</b></summary>

```
retrieve → grade_documents ─┬─→ generate ──────────────────────→ END
                ▲            │
                │            ├─→ rewrite_query → (loop back to retrieve, capped)
                │            │
                │            └─→ web_fallback → corrective_generate → END
                └─────────────────────────┘
```

</details>

### 🧰 Tech stack

<div align="center">

<img src="https://skillicons.dev/icons?i=python,fastapi,mongodb,docker,js,html,css&theme=dark" alt="Python, FastAPI, MongoDB, Docker, JavaScript, HTML, CSS"/>

</div>

| Layer | Choice |
|---|---|
| 🧠 Agent orchestration | **LangGraph**: an explicit state machine, not implicit chains |
| 🔎 Embeddings | `BAAI/bge-small-en-v1.5` (local, free) |
| ⚖️ Reranker / grader | `BAAI/bge-reranker-v2-m3` cross-encoder (local, free) |
| 🗄️ Vector store | ChromaDB |
| ⚡ Backend | FastAPI + WebSocket streaming |
| 📜 Trace / metadata store | MongoDB (in-memory fallback if unreachable) |
| 💬 LLM | Anthropic Claude or Ollama (local), pluggable |
| 🌐 Web fallback | Tavily |
| 🖥️ Frontend | Vanilla HTML / CSS / JS, no build step |

<img src="assets/readme/divider.svg" width="100%" alt=""/>

## 📊 Results

Evaluated on **25 hand-written questions** (20 in-corpus, 5 deliberately out-of-corpus) against a sample corporate policy handbook. The per-question breakdown is in [`docs/EVAL_RESULTS.md`](docs/EVAL_RESULTS.md).

<div align="center">

| Metric | Naive RAG | CRAG |
|:--|:--:|:--:|
| ✅ Faithfulness (in-corpus) | 95.0% | 95.0% |
| 🛡️ Correctly handled (out-of-corpus) | **0.0%** | **100.0%** |

</div>

Naive RAG has no way to notice that retrieval missed, so it presents whatever it retrieved as a confident answer, every time. CRAG's grading step catches this and either abstains or discloses a web-search fallback on every out-of-corpus question.

> [!NOTE]
> These numbers come from the deterministic **mock providers** (see [provider modes](#-provider-modes-mock--local--api)). The control-flow result is architectural: naive RAG never catches bad retrieval, while CRAG does. The absolute faithfulness numbers will shift with real embedding, reranker and LLM models.

<img src="assets/readme/divider.svg" width="100%" alt=""/>

## 🚀 Quickstart

```bash
git clone https://github.com/DSR001915/docutrust.git
cd docutrust
docker-compose up
```

Open **http://localhost:8000**. The default config runs entirely in **mock mode**: no API keys, no model downloads, no external network calls. Upload `sample_data/corporate_policy_handbook.pdf`, ask a question, and watch the live verification ledger.

<details>
<summary><b>🐍 Running without Docker</b></summary>

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-mock.txt   # or requirements.txt for real local models
python scripts/generate_sample_pdf.py  # regenerates the sample PDF
uvicorn backend.main:app --reload
```

MongoDB is optional in mock-mode local dev. If it's unreachable, trace logging and document metadata fall back to in-memory storage. You'll see a one-line warning, not a crash.

</details>

<details>
<summary><b>🧪 Running the tests</b></summary>

```bash
pytest backend/tests/ -v
```

71 tests cover:
- chunking, including a regression test for overlap duplication
- the reranker's grading thresholds
- per-chunk relevance filtering before generation
- provider caching
- query triage (greetings, empty library) and stalled-rewrite detection
- low-confidence disclosure, and source numbering that matches the answer's [n] markers
- the CRAG graph's routing logic and its iteration-cap termination guarantee
- the library API (reconciliation, delete, clear-all, upload validation)
- security: access key on REST and WebSocket, WebSocket origin check, headers, prompt-injection fencing
- LLM failure handling: placeholder keys, rejected keys, refusals (no network calls)

Tests never touch your real MongoDB or `chroma_data` (see `backend/tests/conftest.py`).

</details>

<details>
<summary><b>📈 Running the eval</b></summary>

```bash
python -m backend.eval.run_eval
```

Compares naive RAG against CRAG on the golden dataset and regenerates `docs/EVAL_RESULTS.md`.

</details>

<details>
<summary><b>🔑 Using real models (Claude, Ollama, local search)</b></summary>

All settings live in a `.env` file next to `.env.example`. It's git-ignored, so keys never get committed.

```bash
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

**Option A: Claude (best answers, paid per use)**
1. Create an API key at [console.anthropic.com](https://console.anthropic.com) → *API keys*, and add billing credit.
2. In `.env`, set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY=` followed by your key.
3. Optional: `ANTHROPIC_MODEL` defaults to `claude-opus-5-5`; `claude-sonnet-5-5` or `claude-haiku-5-5` cost less per question.

**Option B: Ollama (free, runs on your machine)**
1. Install [Ollama](https://ollama.com), then run `ollama pull llama3.1:8b` once.
2. In `.env`, set `LLM_PROVIDER=ollama`.

**Better search (free, local):** run `pip install -r requirements.txt`, then set `DOCUTRUST_PROVIDER_MODE=local`. About 2.5 GB of models download on first start.

**Web fallback (optional):** set `WEB_SEARCH_PROVIDER=tavily` and `TAVILY_API_KEY` (free tier at [tavily.com](https://tavily.com)).

Restart the server after editing `.env`, then click the status pill in the top bar. It shows which models are actually running. If a provider can't start (for example a missing or placeholder key), DocuTrust falls back to demo mode and the panel explains why, instead of failing on your first question.

</details>

## 🔒 Security

DocuTrust is safe by default on your own machine, and has one switch to flip before you expose it to anyone else.

- **Local-only by default.** Docker publishes the app and MongoDB on `127.0.0.1` only. MongoDB has no password, so its port must never be published to your network.
- **Access key.** Set `DOCUTRUST_ACCESS_KEY` in `.env` before exposing the app. Every API and WebSocket call must then present it, and the UI asks for it once per browser. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
- **No cross-site access.** CORS is off unless you list origins in `CORS_ORIGINS`, and WebSocket connections from other websites are refused.
- **Hardened responses.** A Content-Security-Policy, no framing, and `nosniff`. Error messages never include stack traces.
- **Prompt-injection fencing.** Document and web text is escaped and wrapped in `<document>` tags, and the model is instructed to treat it as data, never as instructions.
- **Container.** Runs as an unprivileged user, ships without compilers, and has a health check. `.dockerignore` keeps `.env`, `.venv` and local data out of the image.
- **Uploads.** PDF signature check, 25 MB limit, and filenames are sanitized.

Not included yet: HTTPS (put DocuTrust behind a reverse proxy such as Caddy or nginx), per-user accounts, and rate limiting.

## 🔌 Provider modes: mock / local / API

Every model-dependent component (embedder, reranker, LLM, web search) is written against a small interface with both a real implementation and a deterministic mock. `backend/config.py`'s `Settings` class has three independent switches: `docutrust_provider_mode`, `llm_provider` and `web_search_provider`.

This isn't just a dev convenience. It's the same abstraction boundary you'd want in production, so you can swap embedding models or LLM vendors without touching the graph logic. The full rationale and the mocks' known limitations are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#known-limitations-of-the-mock-providers-read-before-trusting-eval-numbers-at-face-value).

## 🗂️ Project structure

```
backend/
├── config.py        # centralized settings (provider modes, CRAG thresholds, …)
├── main.py          # FastAPI app: REST + WebSocket routes
├── ingestion/       # PDF parsing, chunking, embedding, vector store, idempotent upload
├── graph/           # the CRAG state machine: nodes, edges, build_graph, state
├── reranker/        # cross-encoder grading
├── llm/             # generation providers (Anthropic / Ollama / mock)
├── db/              # MongoDB clients with in-memory fallback
├── eval/            # naive-vs-CRAG comparison + golden dataset
└── tests/           # pytest suite (71 tests)
frontend/            # vanilla JS, WebSocket-driven live trace UI
docs/                # architecture write-up + eval results
assets/              # README graphics + certificates
sample_data/         # generated sample PDF used throughout
```

## 🛣️ Roadmap

- [ ] A second grading pass on web-fallback results (today they're trusted once retrieved)
- [ ] Hybrid retrieval (BM25 + vector) for exact keywords and jargon
- [ ] RAGAS / LLM-as-judge scoring alongside the substring-match proxy
- [ ] Multi-document corpus evaluation
- [ ] Threshold calibration for the real `bge-reranker` score scale

<img src="assets/readme/divider.svg" width="100%" alt=""/>

## 🏅 Internship & Certifications

<div align="center">
<img src="assets/readme/certificates.svg" alt="Internship and certifications: AI and Machine Learning with Python, Venura, May to June 2026" width="100%"/>
</div>

<br/>

<table>
<tr>
<td width="50%" align="center" valign="top">

### 🎓 Certificate of Internship

<a href="assets/certificates/internship-certificate.pdf">
  <img src="assets/certificates/internship-certificate.jpg" alt="Certificate of Internship: AI and Machine Learning with Python, Venura" width="100%"/>
</a>

<a href="assets/certificates/internship-certificate.pdf"><img src="https://img.shields.io/badge/View%20PDF-Internship-F97316?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="View internship certificate PDF"/></a>

</td>
<td width="50%" align="center" valign="top">

### 🤝 Certificate of Participation

<a href="assets/certificates/participation-certificate.pdf">
  <img src="assets/certificates/participation-certificate.jpg" alt="Certificate of Participation: AI and Machine Learning with Python training program, Venura Tech" width="100%"/>
</a>

<a href="assets/certificates/participation-certificate.pdf"><img src="https://img.shields.io/badge/View%20PDF-Participation-0B1F3A?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="View participation certificate PDF"/></a>

</td>
</tr>
</table>

### 📌 Details

<table>
<tr>
<th align="left"></th>
<th align="left">🎓 Internship</th>
<th align="left">🤝 Participation</th>
</tr>
<tr><td><b>Name</b></td><td colspan="2">Devansh Singh Raghuvanshi</td></tr>
<tr><td><b>Program</b></td><td>Artificial Intelligence &amp; Machine Learning with Python</td><td>AI &amp; Machine Learning with Python (training program)</td></tr>
<tr><td><b>Organization</b></td><td>Venura</td><td>Venura Tech</td></tr>
<tr><td><b>Duration</b></td><td colspan="2">01 May 2026 – 30 June 2026</td></tr>
<tr><td><b>Issued on</b></td><td>11 July 2026</td><td>12 July 2026</td></tr>
<tr><td><b>Certificate ID</b></td><td><code>VEN/INC/AI/26/111</code></td><td><code>VEN/PC/AI/26/231</code></td></tr>
<tr><td><b>Signed by</b></td><td>Thanuja Reddy, Program Director</td><td>Satya Nagendra, Program Director</td></tr>
</table>

### 💡 Key learnings

<table>
<tr>
<td align="center" width="16%">💻<br/><b>Python</b><br/><sub>Programming</sub></td>
<td align="center" width="16%">🧠<br/><b>Machine</b><br/><sub>Learning</sub></td>
<td align="center" width="16%">🕸️<br/><b>Deep</b><br/><sub>Learning</sub></td>
<td align="center" width="16%">📊<br/><b>Data Analysis</b><br/><sub>&amp; Visualization</sub></td>
<td align="center" width="16%">🏋️<br/><b>AI Model</b><br/><sub>Training</sub></td>
<td align="center" width="16%">🌍<br/><b>Real-world</b><br/><sub>AI Applications</sub></td>
</tr>
</table>

### 📖 Description

Successfully completed a two-month internship in **Artificial Intelligence & Machine Learning with Python** at **Venura** (Learn · Build · Launch). The work covered real-world AI and ML concepts end to end: Python programming, machine learning, deep learning, data analysis and visualization, AI model training, and applying these to real-world AI applications. The certificate recognises dedication, consistency, teamwork and a strong willingness to learn throughout the internship.

<img src="assets/readme/divider.svg" width="100%" alt=""/>

## 👨‍💻 Author

<div align="center">

**Devansh Singh Raghuvanshi**<br/>
🎓 B.Tech Computer Science · Chandigarh University

<a href="https://github.com/DSR001915"><img src="https://img.shields.io/badge/GitHub-DSR001915-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
<a href="mailto:devanshsinghraghuvanshi@gmail.com"><img src="https://img.shields.io/badge/Email-Contact-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Email"/></a>

</div>

## 📜 License

Released under the [MIT License](LICENSE).

<div align="center">
<br/>
<sub>⭐ If DocuTrust was useful or interesting, consider starring the repo.</sub>
</div>
