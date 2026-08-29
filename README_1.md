# Autonomous Multi-Agent Financial Research Engine

A LangGraph-powered app with two agents:
- **Researcher** — retrieves context from an ingested SEC filing (local Qdrant) and live web search (Tavily), then drafts an answer.
- **Critic** — reviews the draft, and sends it back to the Researcher (up to 2 revisions) if it finds unsupported claims or missing citations.

## 1. Set up the environment

```bash
mkdir aie-research-agent   # skip if you already have this folder
cd aie-research-agent
python -m venv venv
```

Activate it:
- Mac/Linux: `source venv/bin/activate`
- Windows: `venv\Scripts\activate`

Install dependencies:
```bash
pip install -r requirements.txt
```

## 2. Add your API keys

Copy `.env.example` to `.env` and fill in your real keys:
```bash
cp .env.example .env
```
- **OpenAI**: https://platform.openai.com (LLM + embeddings)
- **Tavily**: https://tavily.com (AI web search — free tier available)
- **LangSmith**: https://smith.langchain.com (optional, for tracing — the app works without it, just remove/leave blank the `LANGCHAIN_*` lines if you skip it)

## 3. Add your financial data

```bash
mkdir data
```
Download a 10-K PDF (e.g. from SEC EDGAR — https://www.sec.gov/edgar — or search "NVIDIA 10-K PDF") and save it as:
```
data/sample_10k.pdf
```

Your folder should now look like:
```
aie-research-agent/
├── data/
│   └── sample_10k.pdf
├── venv/
├── .env
├── requirements.txt
├── ingest.py
├── graph.py
└── app.py
```

## 4. Ingest the PDF

```bash
python ingest.py
```
This splits the PDF into chunks, embeds them, and writes them to a new local folder `local_qdrant/`. Wait for "Ingestion complete!".

## 5. Run the dashboard

```bash
streamlit run app.py
```
This opens `http://localhost:8501`. Try a question like:

> What are the primary risk factors mentioned in the SEC filing regarding supply chain, and has there been any news this week confirming those risks?

## 6. (Optional) Watch the traces

If you set `LANGCHAIN_API_KEY`, log into https://smith.langchain.com and open the **Multi-Agent-Research** project to see a live trace of the Researcher pulling context, calling Tavily, and the Critic's approve/revise loop, with token costs per step.

## Notes on how it works

- `ingest.py` — one-time (or re-run whenever your PDF changes) script that builds the vector index.
- `graph.py` — defines the `AgentState`, the two nodes (`researcher_node`, `critic_node`), and the conditional edge that loops back to the Researcher up to `MAX_REVISIONS` (default 2) times if the Critic isn't satisfied.
- `app.py` — thin Streamlit UI that calls `run_query()` from `graph.py` and displays the final answer, the critique, and the raw context used.

## Troubleshooting

- `FileNotFoundError: local_qdrant not found` → run `python ingest.py` before `streamlit run app.py`.
- Tavily/OpenAI auth errors → double-check your `.env` keys and that you activated `venv` in the terminal you're running from.
- Want a different filing? Just replace `data/sample_10k.pdf` and re-run `python ingest.py` (delete the old `local_qdrant/` folder first to avoid mixing documents).
