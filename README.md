# AgenticShop

Demo online shop with AI agents. Agents search products, read reviews, check stock, and write a personal section on each product page.

Based on [Azure-Samples/postgres-agentic-shop](https://github.com/Azure-Samples/postgres-agentic-shop) (MIT license). Changes:

- No Azure services needed. Runs locally with Docker.
- LangChain and LangGraph instead of LlamaIndex.
- Any LLM or embedding provider, chosen by config.

## Quick start

Needs Docker with Compose 2.24 or newer, and an Anthropic API key (or another provider, see below).

```bash
cp .env.example .env
```

Set `ANTHROPIC_API_KEY` in `.env`. Then:

```bash
docker compose up --build
```

| URL | What |
|---|---|
| http://localhost:8080 | Shop |
| http://localhost:8000/docs | API docs |
| http://localhost:6006 | Phoenix: every LLM call (optional) |

First start takes longer: it downloads the embedding model and creates 1,397 embeddings on your CPU (about 3 minutes on 4 cores). Later starts skip this.

Delete all data and start again:

```bash
docker compose down --volumes
```

**Try it:** choose a user, search "headphones with good noise cancellation", open a product. On the product page, type "always show critical reviews". Click **Agentic Flow** to see what each agent did.

## Architecture

```
frontend (nginx) --/api, /data--> backend (FastAPI + LangGraph) --> db (Postgres 17 + pgvector + Apache AGE)
                                        |--> LLM API
                                        |--> ollama (embeddings)
                                        '--> phoenix (optional)
migrate (runs once: tables + demo data)
```

Personalization workflow (`backend/src/workflows/multi_agent_workflow.py`):

```
load_context -> planning -> [personalize | review | inventory] -> presentation
                                        review <-> evaluate   (self-correction demo only)
```

## Configuration

All settings are in `.env`. After a change, run `docker compose up -d` again.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `anthropic:claude-opus-5-6` | `<provider>:<model>` |
| `LLM_KWARGS` | `{"effort": "low", "max_tokens": 16000}` | Provider options as JSON. Change together with `LLM_MODEL`. |
| `EMBEDDING_MODEL` | `ollama:nomic-embed-text` | `<provider>:<model>` |
| `EMBEDDING_KWARGS` | `{}` | Provider options as JSON |
| `EMBEDDING_DIMS` | `768` | Vector size of the embedding model |
| `COMPOSE_PROFILES` | `ollama,phoenix` | Optional containers to start |
| `PHOENIX_COLLECTOR_ENDPOINT` | Phoenix container | Empty = no tracing |
| `BACKEND_EXTRAS` | empty | Extra providers to install: `aws`, `google` |

More options (timeouts, limits): `backend/src/config/config.py`.

### Providers

The LLM must support tool calls.

| Provider | Settings |
|---|---|
| Anthropic, cheaper | `LLM_MODEL=anthropic:claude-sonnet-5-6` or `anthropic:claude-haiku-5-5` |
| OpenAI | `LLM_MODEL=openai:gpt-4o`, `LLM_KWARGS={}`, `OPENAI_API_KEY=...` |
| Azure OpenAI | `LLM_MODEL=azure_openai:gpt-4o`, `LLM_KWARGS={"azure_deployment": "...", "api_version": "..."}`, `AZURE_OPENAI_ENDPOINT=...`, `AZURE_OPENAI_API_KEY=...` |
| Ollama (no API key) | `LLM_MODEL=ollama:qwen3:8b`, `LLM_KWARGS={"num_ctx": 8192, "reasoning": false}`. Slow without a GPU, see below. |
| Google Gemini | `BACKEND_EXTRAS=google`, `LLM_MODEL=google_genai:<model>`, `LLM_KWARGS={}`, `GOOGLE_API_KEY=...` |
| AWS Bedrock | `BACKEND_EXTRAS=aws`, `LLM_MODEL=bedrock_converse:<model id>`, `LLM_KWARGS={}`, `AWS_REGION=...` and AWS keys |

After changing `BACKEND_EXTRAS`, add `--build`.

**Error "This API key is not scoped to a workspace"** (Anthropic): use a key that belongs to one workspace, or add the workspace ID to `LLM_KWARGS`:

```
LLM_KWARGS={"effort": "low", "max_tokens": 16000, "default_headers": {"anthropic-workspace-id": "wrkspc_..."}}
```

Slow local model: set `AGENT_TIMEOUT=600`, `MULTIAGENT_WORKFLOW_TIMEOUT=2400` and `MAX_PRODUCTS_FOR_PERSONALIZATION=0`. Smaller models (3B) often choose the wrong category or tool.

OpenAI embeddings: `EMBEDDING_MODEL=openai:text-embedding-3-small`, `EMBEDDING_DIMS=1536`. Then you can remove `ollama` from `COMPOSE_PROFILES`.

**Changing the embedding model** creates all embeddings again and resets user memory at the next start.

### Good to know

- **Cost:** one personalization makes about 5–8 LLM calls. One search starts it for 2 products (`MAX_PRODUCTS_FOR_PERSONALIZATION`).
- **Data retention:** Claude Opus 5.6 needs 30-day retention at Anthropic. With zero data retention, use `anthropic:claude-opus-5-5`.
- **Security:** demo only. No login; the user ID is a plain header. All ports are open only on your computer. Phoenix login is off. Add authentication before you make any of it public.

## Running in a cloud

Standard containers, so any container platform works. Only the database needs attention:

- It needs both `pgvector` and Apache AGE. AWS RDS and Google Cloud SQL do not offer AGE.
- Option 1: run the image from `db/` yourself, with a persistent disk.
- Option 2: remove AGE. It is used for one query, in `backend/src/repository/graph.py`. The equal plain SQL query is in `backend/tests/test_seed_and_graph.py`. Also remove the graph steps in `backend/src/seed.py` and the first migration.

Backend settings: `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`. Frontend setting: `BACKEND_URL`. Before the first backend start, run once: `alembic upgrade head && python -m src.seed`.

Search compares all vectors (no index). Good for this data (56 products, 1,341 reviews). Add an HNSW index from about 10,000 rows.

## From LlamaIndex to LangChain/LangGraph

| Original | Here |
|---|---|
| LlamaIndex `Workflow` and events | LangGraph `StateGraph` |
| `FunctionAgent` | `create_agent`, or one model call for agents without tools |
| `AzureOpenAI`, `AzureOpenAIEmbedding` | `init_chat_model`, `init_embeddings` |
| `PGDiskAnnVectorStore` | pgvector tables + SQLAlchemy |
| `NLSQLTableQueryEngine` (LLM writes SQL) | Two typed inventory tools |
| `azure_ai` SQL functions | LLM call in Python |
| Debug panel reads Phoenix traces | Debug panel reads the `agent_steps` table |

Also fixed: LLM text was put directly into a graph query (injection risk), an empty plan waited until timeout, and the self-correction loop had no limit.

## Development

Needs [uv](https://docs.astral.sh/uv/) and Node.js 22.

Backend tests use fake models, so no API key. They create their own database, `shop_test`.

```bash
docker compose up -d db
```

```bash
cd backend && uv run pytest
```

Frontend with live reload (backend must run on port 8000):

```bash
cd frontend && npm ci && VITE_BE_APP_ENDPOINT=http://localhost:8000/ npm run dev
```
