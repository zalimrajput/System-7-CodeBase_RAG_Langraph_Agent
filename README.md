# Codebase-RAG-LangGraph-Agent

A stateful, multi-step **agentic RAG** assistant for understanding codebases. Connect a
GitHub repository, index it into Supabase (PostgreSQL + pgvector), then ask natural-language
questions about its architecture, functions, dependencies and execution flow.

Instead of a single retrieval step, a LangGraph agent plans multiple searches, fuses
keyword and semantic results with RRF, reranks the shortlist with a cross-encoder, checks
whether the evidence is actually complete, follows callers/callees/imports and runs the
targeted lookups it asked for, assembles one numbered evidence block, and only then answers
and verifies citations.

```
Next.js UI ──► FastAPI ──► intent detection ──┬─► direct DB retrieval (no LLM)
                                              │      listings, file contents,
                                              │      file paths, index metadata
                                              └─► LangGraph agent
                                                    │  plan
                                                    │   └─► retrieve (hybrid + RRF) ─► rerank (cross-encoder)
                                                    │                                      │
                                                    │  reflect ◄───────────────────────────┘
                                                    │    ├─(gaps)──► expand + targeted lookup ──► rerank again
                                                    │    └─(enough)─► assemble ─► answer ─► verify
                                                    └─► messages / agent_runs / agent_checkpoints
                     │
                     └─► Supabase PostgreSQL + pgvector (code_chunks.embedding)
                     └─► GitHub (per-user OAuth token, read-only GETs)
```

## Repository layout

```
Codebase-RAG-LangGraph-Agent/
├── alembic.ini                  # Alembic config (URL loaded from backend/.env or environment)
├── migrations/
│   ├── env.py                   # Alembic environment
│   └── versions/
│       ├── 20240101_initial_tables.py   # 12 tables + pgvector + ivfflat index
│       ├── 20240102_profiles_drop_auth_fk.py
│       ├── 20240103_rls_policies.py      # RLS policies for the user-owned tables
│       ├── 20240104_code_structure.py    # parsed code map on repository_files
│       ├── 20240105_repositories_per_user.py  # unique (user_id, github_repo_id)
│       └── 20240106_tokens_encrypted.py  # encrypt stored GitHub OAuth tokens
├── backend/
│   ├── .env                     # DATABASE_URL, Gemini + GitHub credentials
│   ├── requirements.txt
│   ├── app.py                   # DB layer (CRUD for all 12 tables, vector search)
│   ├── auth.py                  # Bearer-token verification (Supabase JWKS + session JWT)
│   ├── github_auth.py           # per-user OAuth reads (+ app fallback), read-only GETs
│   ├── indexer.py               # repo → chunks → embeddings → pgvector
│   ├── code_structure.py        # Tree-sitter code map (symbols, imports, calls, routes)
│   ├── retrieval_intent.py      # regex rules for listing/file-content/path questions
│   ├── intent_router.py         # intent detection + direct DB answers (no LLM)
│   ├── question_plan.py         # structured question plan (type, files, symbols, evidence)
│   ├── cross_encoder.py         # (question, passage) reranker for the candidate shortlist
│   ├── agent.py                 # plan → retrieve → rerank → reflect → expand/assemble → verify
│   ├── main.py                  # FastAPI application
│   └── tests/                   # unittest suite (python -m unittest tests.<module>)
└── frontend/
    ├── .env.local.example
    ├── lib/api.ts               # typed API client
    ├── lib/supabase.ts          # Supabase client + GitHub sign-in
    └── app/page.tsx             # repo picker + indexing status + chat UI
```

## Prerequisites

- Python 3.11+
- Node.js 18+
- A Supabase project (PostgreSQL + pgvector)
- A GitHub OAuth App (sign-in plus the `repo` scope for reading each user's repositories)
- Optional: a GitHub App, only for a single-user/local deployment that sets
  `GITHUB_ALLOW_INSTALLATION_FALLBACK=1`

## 1. Database

Tables, the `vector` extension and the `ivfflat` index on `code_chunks.embedding`
(768 dimensions) are managed by Alembic:

```bash
# from the repository root
export DATABASE_URL="postgresql://postgres.<ref>:<password>@<host>:5432/postgres"

alembic upgrade head       # create/upgrade the schema
alembic current            # show the applied revision
alembic downgrade -1       # roll back one revision
```

Alembic reads `DATABASE_URL` from the process environment or `backend/.env`; no database
credential is stored in `alembic.ini`. After upgrading to `20240104_code_structure`, re-index
existing repositories so their code maps are populated. `20240105_repositories_per_user`
replaces the global unique index on `github_repo_id` with a unique `(user_id, github_repo_id)`,
so the same GitHub repository can be imported independently by different users.

`20240106_tokens_encrypted` encrypts stored GitHub OAuth tokens with Fernet and removes the
plaintext columns after backfilling. Before applying it to an existing database, back up the
database and configure a persistent `GITHUB_ENCRYPTION_KEY` for both migration and backend
processes. Keep the key outside source control and retain it securely; losing or changing it
makes stored tokens unreadable. Local development can use the ignored
`backend/github_encryption_key.txt` fallback, but deployments should use a secret manager.

| Table | Purpose |
|-------|---------|
| `profiles` | Local user profile (id is a UUID; one per GitHub account) |
| `github_accounts` | GitHub identity + that user's own access token (never returned by the API) |
| `repositories` | Imported repositories and indexing metadata (unique per user) |
| `repository_files` | Per-file metadata and parsed code structure |
| `code_chunks` | Code chunks + `vector(768)` embeddings |
| `ingestion_jobs` | Indexing progress/status |
| `conversations` / `messages` | Chat history + retrieved sources + token usage |
| `agent_runs` | One row per agent execution (query, status, tokens) |
| `agent_checkpoints` | LangGraph state snapshot per node (plan/retrieve/rerank/reflect/expand/assemble/answer/verify) |
| `repository_branches` / `repository_commits` | Branch + commit metadata for re-indexing |

If the tables already exist (for example they were created by hand), mark the baseline as
applied before upgrading:

```bash
alembic stamp 20240101_initial
alembic upgrade head
```

## 2. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000
```

On Windows, run `.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000`
from `backend` if you have not activated the virtual environment.

`backend/.env`:

```ini
DATABASE_URL=postgresql://postgres.<ref>:<password>@<host>:5432/postgres

# Index every readable text file, including hidden configs, lockfiles, and
# generated/vendor source. Known secrets and binary formats remain excluded.
# Set either limit to a positive number to cap files or bytes per file.
INDEX_MAX_FILES=0
INDEX_MAX_FILE_BYTES=0

# Retrieval and evidence budgets
TOP_K=8
EXHAUSTIVE_TOP_K=48
MAX_EXPANSION_FILES=20
MAX_EXPANSION_SPANS=40
MAX_SPAN_LINES=200
MAX_PLAN_SEARCHES=4
MAX_ANSWER_CONTEXT_CHARS=60000
RERANK_CANDIDATES=40

# Google AI Studio key ("AIza..." or "AQ...."). Tried first for embeddings and
# chat; if it is missing, out of quota, or errors, the backend falls back to
# OpenRouter. If both chat providers fail, the agent shows retrieved excerpts;
# if both embedding providers fail, search falls back to keywords.
GEMINI_API_KEY=AQ...
GEMINI_CHAT_MODEL=gemini-3.5-flash
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
# Embedding requests are batched (default max 8) and locally throttled to
# 24,000 estimated tokens/minute to leave headroom under the common free-tier cap.
# Adjust to your provider quota; rate-limit responses are retried when possible.
# EMBEDDING_BATCH=8
# GEMINI_EMBEDDING_TPM=24000
# Free-tier quota is per model (gemini-3.5-flash allows 20 requests/day), so an
# exhausted model is skipped for the retry delay the API reports and the next
# configured model answers instead. Override the chain with a comma-separated
# list; the default is GEMINI_CHAT_MODEL followed by gemini-3.1-flash-lite and
# gemini-3.5-flash-lite. The heavy flash models (3.6, 3.7, 3.8) answer 503/504
# on the free tier, so they are not in the default chain.
# GEMINI_CHAT_MODELS=gemini-3.5-flash,gemini-3.1-flash-lite,gemini-3.5-flash-lite
# Optional request timeout in seconds (defaults to 30).
# GEMINI_TIMEOUT=60
# Output token budget per reply (defaults to 8192). Thinking tokens count
# against it on the flash models, so a small value cuts answers off.
# GEMINI_MAX_TOKENS=8192

# Fallback provider. Embeddings are requested at 768 dims to match vector(768).
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=openrouter/free
# Comma-separated fallback chain; the default is OPENROUTER_MODEL followed by
# baidu/ernie-5.5-flash-preview:free and openrouter/free.
# OPENROUTER_MODELS=openai/gpt-4o-mini,baidu/ernie-5.5-flash-preview:free
# Output token budget per reply (defaults to 8192). Reasoning models bill hidden
# reasoning tokens against this budget, so a small value can return empty text.
# OPENROUTER_MAX_TOKENS=8192
# Rate limits that clear within this many seconds are waited out inline
# (defaults to 10); longer ones move to the next model.
# OPENROUTER_SHORT_WAIT=10
# No paid OpenRouter embedding fallback is configured; search uses keywords
# when Gemini embeddings are unavailable.

# Cross-encoder reranking of the retrieved shortlist. Downloads
# cross-encoder/ms-marco-MiniLM-L-6-v2 (~90 MB) on first use and runs on CPU.
# Set RERANK_ENABLED=0 (or remove sentence-transformers) to skip it; retrieval
# then keeps its deterministic semantic/lexical/structural/graph blend.
# RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
# RERANK_MAX_CHARS=2000

# GitHub OAuth App (backend session flow; the UI signs in through Supabase)
GITHUB_CLIENT_ID=...
GITHUB_CLIENT_SECRET=...
GITHUB_REDIRECT_URI=http://localhost:8000/api/auth/github/callback

# GitHub App — optional, only for a single-user/local installation fallback
GITHUB_APP_ID=...
GITHUB_INSTALLATION_ID=...
GITHUB_PRIVATE_KEY_PATH=./your-app.private-key.pem
# Off by default: users without their own GitHub token cannot list/index the
# installation's repositories. Set to 1 only for a single-user/local setup.
GITHUB_ALLOW_INSTALLATION_FALLBACK=0

FRONTEND_URL=http://localhost:3000

# Auth: Supabase JWT verification
SUPABASE_URL=https://<project-ref>.supabase.co
# Only for legacy HS256 (JWT-secret) projects; new projects verify via JWKS.
SUPABASE_JWT_SECRET=
# Signs the session tokens issued by the GitHub OAuth callback (any long random string).
SESSION_JWT_SECRET=<64+ random chars>
SESSION_TTL_HOURS=168
```

Two GitHub integrations are configured separately, and each has its own callback URL:

| Integration | Where it is configured | Callback URL |
| --- | --- | --- |
| OAuth App for sign-in and per-user reads (required) | Supabase → **Authentication → Providers → GitHub**, plus that OAuth App's settings | `https://<project-ref>.supabase.co/auth/v1/callback` |
| GitHub App (optional installation fallback) | GitHub → App settings → **Identifying and authorizing users** | `http://localhost:8000/api/auth/github/callback` |

The GitHub App's callback must match `GITHUB_REDIRECT_URI` **exactly**. In particular it is
`/api/auth/github/callback`, not `/api/github/callback` — the latter does not exist and the
OAuth login flow returns 404. Do not put the Supabase callback on the GitHub App; that URL
belongs to the OAuth App whose Client ID/Secret you paste into Supabase.

The Supabase OAuth App needs `read:user user:email`; the frontend also requests `repo` at
sign-in so the backend can list and index that user's own private repositories. If you do use
the optional GitHub App fallback, give it read access to **Contents**, **Metadata** and
**Commit statuses**. In Supabase, also set
**Authentication → URL Configuration → Site URL** to `FRONTEND_URL` and add
`http://localhost:3000/**` to **Redirect URLs**.

#### Whose repositories are indexed

Each signed-in user connects their **own** GitHub account and indexes their **own**
repositories:

1. The browser signs in through Supabase, which exposes the GitHub OAuth token as
   `session.provider_token`.
2. The frontend posts that token once to `POST /api/auth/github/link`. The backend stores it in
   `github_accounts` for the caller's `profiles.id` (`/api/auth/me` only reports
   `has_repository_token`, never the token itself).
3. `POST /api/repos/sync` lists repositories with that user's token
   (`GET /user/repos?affiliation=owner`) and prunes rows for repos they no longer own — a
   collaborator's repository someone else owns never appears. The indexer reads
   trees/blobs/branches/commits with the same token. Ownership checks then scope every repo,
   conversation and run to that user.
4. `GITHUB_APP_*` / `GITHUB_INSTALLATION_ID` are **not** used for normal users: `sync` and
   `index` answer `403` when the caller has no personal token, so nobody can see or index our
   repositories. Set `GITHUB_ALLOW_INSTALLATION_FALLBACK=1` only for a single-user/local
   deployment that still relies on the installation.

Indexing is strictly **read-only**: `github_auth.py` exposes a single request helper that only
issues `GET`, so no repository content, branch, commit or setting is ever modified. The `repo`
OAuth scope is requested only because GitHub has no read-only scope for private repositories.

### Authentication

Every endpoint except `/api/health` and the two OAuth endpoints requires
`Authorization: Bearer <jwt>`. Two token types are accepted:

1. **Supabase access token** — verified against `SUPABASE_URL/auth/v1/.well-known/jwks.json`
   (ES256/RS256), or with `SUPABASE_JWT_SECRET` for older HS256 projects. **This is what the
   frontend sends**: it signs in through Supabase Auth (GitHub provider) and passes the
   session's `access_token` as the bearer token.
2. **Backend session token** — minted by `/api/auth/github/callback` (HS256,
   `SESSION_JWT_SECRET`, 7-day default) and returned in the redirect fragment `#token=`.
   Kept for non-browser clients (curl, scripts); the web UI no longer uses it.

The user id is always the token's `sub` claim; the client cannot name itself anymore. Every
resource lookup is scoped to that id and mismatches return `404` so ids can't be probed.

```bash
# mint a session token for local testing
cd backend && python -c "import auth; print(auth.create_session_token('00000000-0000-4000-8000-00000000f001','tester'))"

curl -H "Authorization: Bearer <token>" http://localhost:8000/api/repos
```

### API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | DB, pgvector version and table list |
| `GET` | `/api/auth/github/login` | Returns the GitHub consent URL |
| `GET` | `/api/auth/github/callback` | Exchanges the code, upserts profile, redirects with `#token=` |
| `GET` | `/api/auth/me` | Current profile + linked GitHub account |
| `POST` | `/api/auth/github/link` | Store the caller's GitHub OAuth token for own-repository access |
| `POST` | `/api/repos/sync` | Import the caller's own GitHub repositories (403 without a personal token) |
| `GET` | `/api/repos` | List the caller's repositories (+ chunk counts) |
| `GET` | `/api/repos/{id}` | Repository details, latest ingestion job, chunk count |
| `POST` | `/api/repos/{id}/index` | Start indexing in the background (403 without a personal token) |
| `POST` | `/api/conversations` | Create a conversation |
| `GET` | `/api/conversations` | List the caller's conversations |
| `GET` | `/api/conversations/{id}/messages` | Conversation history |
| `POST` | `/api/chat` | Run the agent and persist the exchange |
| `GET` | `/api/runs/{id}/checkpoints` | Inspect a run's LangGraph state |

Interactive docs: <http://localhost:8000/docs>

## 3. Frontend

```bash
cd frontend
npm install
cp .env.local.example .env.local
npm run dev                          # http://localhost:3000
```

`frontend/.env.local`:

```ini
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_SUPABASE_URL=https://<project-ref>.supabase.co
NEXT_PUBLIC_SUPABASE_ANON_KEY=<anon public key>
```

### Enable GitHub sign-in in Supabase

1. Supabase Dashboard → **Authentication → Providers → GitHub**: enable it and paste the
   GitHub OAuth App **Client ID** and **Client Secret**.
2. In the GitHub OAuth App, set the **Authorization callback URL** to
   `https://<project-ref>.supabase.co/auth/v1/callback` (not the backend URL).
3. Supabase Dashboard → **Authentication → URL Configuration**: add `http://localhost:3000`
   to **Site URL** / **Redirect URLs** (and your production origin later).
4. Put the project's **anon public key** in `NEXT_PUBLIC_SUPABASE_ANON_KEY`.

Sign-in requests the `repo` scope, so each user's private repositories can be indexed on their
account. If the token is unavailable (scope declined), the backend refuses to list or index
repositories for that user until they reconnect — it never falls back to the shared GitHub App
installation unless `GITHUB_ALLOW_INSTALLATION_FALLBACK=1`.

The UI uses `supabase.auth.signInWithOAuth({ provider: "github" })` (PKCE flow) and sends the
resulting Supabase access token to the backend, which verifies it against Supabase's JWKS.
Access tokens are refreshed automatically and retried once on `401`. If a refresh fails, the
local session is cleared and the UI returns to the GitHub sign-in prompt; repository indexes
remain in the database. GitHub failures are separate from session expiry: `401`/`403`
responses marked `X-GitHub-Reconnect: 1` keep the session and show a **Reconnect GitHub**
banner instead, because only a fresh GitHub authorization can fix missing or revoked access.

Usage: **Sign in with GitHub** → **Sync** repositories → pick one → **Index repository**
(watch progress) → ask questions. Each answer lists the source chunks it was grounded in.

## How indexing works

1. Read the repository's default branch head SHA and recursive file tree via the GitHub API,
   using the repository owner's stored OAuth token (read-only `GET` calls).
2. Index readable text/source files across the repository, including hidden configs,
   lockfiles, generated/vendor directories, and unknown extensions. By default,
   `INDEX_MAX_FILES=0` and `INDEX_MAX_FILE_BYTES=0` mean no file-count or file-size
   cap. Known secret files, binary formats, and system metadata are still excluded;
   content that cannot be decoded as UTF-8 is reported as skipped. Exclusion counts
   and representative skipped paths are shown in the completed indexing status.
3. Split each file into overlapping 60-line windows (`INDEX_CHUNK_LINES` /
   `INDEX_CHUNK_OVERLAP`).
4. Embed the chunks with Gemini `gemini-embedding-001` (768-dim) using bounded
   batches and a rolling token budget, then store them in `code_chunks`. If Gemini
   is temporarily rate-limited, the provider's retry delay is honored; OpenRouter
   embeddings are used only when `OPENROUTER_EMBEDDING_MODEL` is configured.
   Without a working embedding provider, indexing still stores text for keyword
   search. Coverage reports indexed files separately from chunks with embeddings
   and chunks still pending. A completed job can include pending embeddings;
   running re-index retries only missing/changed chunk embeddings and preserves
   successful vectors for unchanged content. Progress is written to `ingestion_jobs`.
5. `repository_branches` / `repository_commits` are refreshed for incremental re-indexing.

During indexing, Tree-sitter parses supported source files and stores a per-file map of
functions, classes, signatures, imports, calls, exports, and detected HTTP routes alongside
the file metadata. Unsupported languages or parser failures do not prevent chunk indexing;
those files still participate in text search.

Before the graph runs, `intent_router.py` classifies the question. Deterministic
requests — listing indexed folders and files, showing a complete indexed file,
finding file paths, and reporting index metadata — are answered directly from
PostgreSQL without a plan, retrieval, rerank, or model call. A filename in the
question is first matched whole against the indexed paths (whitespace-tolerant,
case-insensitive, and aware of full relative paths such as
`docs/Neural Networks.md`); when a bare basename exists in several folders the
answer lists those folders and asks which one is meant, and a close misspelling
of an indexed name still resolves while unrelated single words do not. Everything that
needs explanation, reasoning, comparison, algorithm understanding, flow tracing
or cross-file relationships is routed to the LangGraph agent below. The chosen
intent is stored in an `intent` checkpoint, so direct answers are auditable in
`agent_runs` / `agent_checkpoints` just like agent runs.

The outer `intent_router` chooses **direct database lookup vs. LangGraph**. Inside
LangGraph, `question_plan.py` turns the question into one structured plan: its type
(overview, listing, file, symbol, flow or concept), the files and folders it names, the
symbols it names resolved to the exact Tree-sitter `start_line`/`end_line` span, the
required evidence, and the relationships (callers, callees, imports, routes) that must be
followed. Retrieval reads exact symbol spans and named files first, then combines semantic
vector search with PostgreSQL keyword search using Reciprocal Rank Fusion (RRF). Rerank
blends semantic distance, keyword coverage, exact symbol and path matches, and
graph proximity. Reflection checks the plan's required evidence deterministically and asks
the model only for what is still missing, expressed as a structured action (`find_symbol`,
`find_caller`, `find_callee`, `find_file`, `find_import`, `find_route`). Expansion then
follows callers, callees and resolvable imports one hop instead of loading unrelated
files. Memory and expansion share a bounded search budget, and if embeddings are
unavailable keyword search remains available.

Evidence is merged into one numbered run per contiguous line range, so overlapping
chunks are not duplicated and a function is not cut at a chunk boundary; requested files
and symbol spans are packed first. The answer prompt treats the code map as navigation
metadata, not proof: technical claims must cite exact indexed `path:line` evidence. A verification step checks citations against
the source lines supplied to the model and asks the model to remove unsupported claims. If
no answer can be produced or verified (for example every chat provider is rate-limited),
the agent still answers from the index: the best-matching file is quoted with its exact
`path:line` citation and the symbol spans the code map recorded, ending with a one-line
note that it was assembled from the source rather than generated.

Repository-overview questions prioritize README files, other discovered documentation,
and root-level files from the repository itself. No fixed build-manifest names are
required, so overview discovery also works for unfamiliar ecosystems and layouts.

When a question names an indexed file or symbol, the agent resolves it through the code map
before semantic search and loads that file's chunks. Requests to show the file return its
indexed source verbatim; other questions use the source and local dependency context for a
grounded explanation.

For requests to list main folders, the agent enumerates top-level folders from all indexed
file paths and loads a representative README or source file from each folder. This avoids
omitting folders simply because they were not among the highest-ranked search results.

For requests such as “show all files in the frontend folder,” the agent lists indexed file
paths recursively beneath the named folder instead of searching code chunks. The listing
contains files accepted by the indexer's text, secret-file, and binary filters; it
is not a listing of secret or binary files.

For exhaustive requests that name a repository-specific folder or collection, the agent
matches the words against the indexed path segments and loads the matching indexed files.
This does not assume fixed names such as `backend`, `frontend`, `tasks`, or `week3`.
Focused questions such as “explain the `forward` function” continue to use hybrid-ranked
chunks. When `INDEX_MAX_FILES` is exceeded, selection is balanced across discovered
top-level directories and the indexing status reports the omitted file count and examples.
`INDEX_MAX_FILE_BYTES` still applies when explicitly configured to a positive value.

The default chat configuration tries Gemini Flash's free tier in a chain —
`gemini-3.5-flash`, then `gemini-3.1-flash-lite`, then `gemini-3.5-flash-lite` — and falls
back to OpenRouter's chain (`OPENROUTER_MODEL`, then
`baidu/ernie-5.5-flash-preview:free`, then `openrouter/free`). Only models that actually
answer with a free-tier key are listed: the heavy flash models (3.6, 3.7, 3.8) return
503/504, and the 2.x models are no longer available to new keys. An exhausted model is
skipped for its reported cooldown while the next one in the chain answers. Both providers
require their respective API keys; free-tier quotas and availability still apply. The
OpenRouter router may select a model from a provider other than Google. No paid OpenRouter
chat or embedding model is configured. If Gemini embeddings
are unavailable, semantic embeddings are skipped and search falls back to keywords. If all
chat providers fail, the agent returns retrieved source chunks instead of failing the request.
The backend logs provider failures with model names and error details (API keys are redacted);
check the backend terminal when troubleshooting model configuration, quota, or connectivity.
Gemini 503 (temporary unavailability) and 504 (provider timeout) errors are each retried once.
Because `openrouter/free` can route to a reasoning model, replies are requested with an
`OPENROUTER_MAX_TOKENS` budget large enough for reasoned output; replies truncated with no
content are logged and retried once with a doubled budget. Chat nodes tolerate a total
provider outage: the planner and retrieval reviewer fall back to heuristics, and the answer
step validates citations locally so a cited draft is not discarded when only the verifier
model is unavailable.

The Gemini integration uses the maintained `google-genai` SDK for both chat and embeddings.
From the project root, install backend dependencies after upgrading with
`pip install -r backend/requirements.txt`.

## Notes and limitations

- **Auth:** requests need a Supabase access token or a backend session token (see
  [Authentication](#authentication)). The browser keeps the Supabase session in
  `localStorage`, so an XSS bug would expose it; for production, consider moving the session
  into httpOnly cookies.
- **RLS:** every table has Row Level Security enabled and policies scoped to the owning user
  (`20240103_rls_policies` covers profiles, repositories, code_chunks, ingestion_jobs and
  conversations; messages, agent runs/checkpoints, branches and commits were already covered).
  The backend connects as the database owner (pooler role), which bypasses RLS, so these
  policies only matter if you query Supabase directly with a user's access token.
- **Embedding dimension is fixed at 768** by the `vector(768)` column and the `ivfflat`
  index. Changing models requires a migration and a re-index.
- **DB latency:** the Supabase pooler adds ~0.3 s per round trip; the backend pools
  connections (`app.prewarm`). Code-map lookups, multi-query retrieval, reflection, and
  source expansion can add round trips; retrieval is bounded to five attempts.
- **Reranking cost:** the cross-encoder is loaded lazily, so the first question of a backend
  process waits for the model (~30 s on CPU, weights cached afterwards); scoring 24 code
  spans adds ~0.4 s per rerank pass. If the package or weights are unavailable the stage is
  skipped and the run continues on the deterministic blend, recorded as
  `rerank.method = "blend"` in the `rerank` checkpoint.
