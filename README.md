# Company Insights RAG Chatbot

An **investor research assistant** built with Python, LangChain, ChromaDB, and the OpenAI API. Ask natural language questions about earnings, strategy, and risks across 7 major public companies — Apple, Alphabet, Microsoft, Meta, Amazon, NVIDIA, and Tesla.

## Architecture

```
data/company_insights.csv  (earnings · strategy · risks per company)
            │
            ▼
  CSV Loader → LangChain Documents
  (each row = one insight record with metadata: ticker, category, year)
            │
            ▼
  RecursiveCharacterTextSplitter
  (chunk_size=700, overlap=120 — preserves cross-sentence financial metrics)
            │
            ▼
  OpenAI text-embedding-3-small → ChromaDB Vector Store
  (persisted to ./chroma_db/, collection: company_insights)
            │
  User Query ──► MMR Retriever (k=6, fetch_k=12)
                      │
                      ▼
         ConversationalRetrievalChain
         ├── ChatOpenAI (gpt-3.5-turbo, temp=0.1)
         ├── ConversationBufferMemory
         └── Custom Analyst Prompt (cite company + period, flag gaps)
                      │
                      ▼
         Answer with source cards (company · ticker · category · period)
```

## Design Decisions (Interview Q&A)

| Decision | Choice | Why |
|---|---|---|
| Vector DB | **ChromaDB** | Persistent across restarts; metadata filtering enables `where={"ticker": "NVDA"}` queries |
| Embeddings | `text-embedding-3-small` | 5× cheaper than ada-002, strong on business/financial text |
| Retrieval | **MMR** (k=6) | Pulls diverse company chunks vs. 6 near-duplicate Apple paragraphs |
| Chunk overlap | 120 tokens | Financial sentences often span boundaries ("revenue grew 19% to $27.5B. Operating income was...") |
| Temperature | **0.1** | Factual financial Q&A — hallucinated numbers are dangerous |
| Prompt design | Analyst persona + citation instruction | Forces grounding in retrieved data; mimics real DS tool requirements |
| k=6 | Higher than typical | Business questions often need multi-company context for comparisons |

## Data Coverage

| Company | Ticker | Data |
|---------|--------|------|
| Apple | AAPL | Q4 FY2024 Earnings · Strategy · Risks |
| Alphabet | GOOGL | Q3 2024 Earnings · Strategy · Risks |
| Microsoft | MSFT | Q1 FY2025 Earnings · Strategy · Risks |
| Meta Platforms | META | Q3 2024 Earnings · Strategy · Risks |
| Amazon | AMZN | Q3 2024 Earnings · Strategy · Risks |
| NVIDIA | NVDA | Q2 FY2025 Earnings · Strategy · Risks |
| Tesla | TSLA | Q3 2024 Earnings · Strategy · Risks |

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/rag-chatbot.git
cd rag-chatbot

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

echo "OPENAI_API_KEY=sk-..." > .env
```

## Usage

**Streamlit Web UI:**
```bash
streamlit run app.py
```

**CLI:**
```bash
python cli.py               # Build index and chat
python cli.py --load_index  # Reuse saved index (no re-embedding)
```

## Sample Questions

- *"How did NVIDIA's data center revenue grow in the latest quarter?"*
- *"Compare AWS vs Azure vs Google Cloud growth rates."*
- *"What are the biggest regulatory risks facing Apple and Meta?"*
- *"Which company has the highest operating margins?"*
- *"What is Microsoft's AI strategy and how is Copilot monetized?"*
- *"How is Tesla positioning itself beyond EVs?"*

## Extending the Dataset

Add rows to `data/company_insights.csv` with columns:
```
id, company, ticker, category, quarter, year, content
```
Categories: `Earnings`, `Strategy`, `Risks`

Re-run `python cli.py` (or click Build in the UI) to re-index.

## Tech Stack

- **LangChain** — chains, memory, loaders, splitters
- **OpenAI API** — `text-embedding-3-small` + `gpt-3.5-turbo`
- **ChromaDB** — persistent local vector database
- **Streamlit** — interactive web UI
- **Python** — CSV ingestion, metadata management

## License

MIT
