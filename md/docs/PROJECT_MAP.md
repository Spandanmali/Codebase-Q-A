# Project map

This map describes the checked-out source and configuration as inspected. The
working tree already contained edits before this document was created. Generated
`__pycache__` and package metadata files are omitted from the functional map.

## 1. Folder and file map

### Project root

- `config.py` — Loads typed settings from process environment, then `.env`, then defaults.
- `pyproject.toml` — Declares package metadata, Python/dependency constraints, and pytest/Ruff configuration.
- `README.md` — Describes setup, CLI commands, local services, models, and project structure.
- `start.ps1` — Starts the FastAPI and Streamlit processes in separate PowerShell windows.
- `docs/PROJECT_MAP.md` — This verified map of project structure, flows, dependencies, and settings.

### `src/app/`

- `src/app/__init__.py` — Marks the application package.
- `src/app/api.py` — Defines FastAPI index-job/status/ask endpoints and request validation.
- `src/app/cli.py` — Implements `index`, `ask`, and local `graph-stats` command-line commands.
- `src/app/ui.py` — Implements the Streamlit UI and its HTTP calls to the API.

### `src/chunking/`

- `src/chunking/__init__.py` — Re-exports chunking models and helper functions.
- `src/chunking/ast_chunker.py` — Splits Python source into syntax-aware chunks, with fixed-chunk fallback.
- `src/chunking/context.py` — Adds file and symbol metadata to text used for embeddings.
- `src/chunking/fixed.py` — Splits documents into overlapping, fixed-line windows.
- `src/chunking/models.py` — Defines the immutable `Chunk` data model.

### `src/evaluation/`

- `src/evaluation/__init__.py` — Marks the evaluation package.
- `src/evaluation/benchmark_schema.py` — Loads and validates YAML benchmark items and pinned repository evidence.
- `src/evaluation/metrics.py` — Computes file/chunk recall-at-k, MRR, and hit rate.
- `src/evaluation/run_eval.py` — Indexes benchmark repositories, runs retrieval configurations, and saves metrics.
- `src/evaluation/benchmarks/sample.yaml` — Contains benchmark questions for the GitHub project at a pinned commit.
- `src/evaluation/benchmarks/sample_repo.yaml` — Contains benchmark questions for the sample repository fixture.

### `src/generation/`

- `src/generation/__init__.py` — Marks the answer-generation package.
- `src/generation/answer.py` — Embeds a question, queries ChromaDB, builds a prompt, calls Ollama, and parses the answer.
- `src/generation/prompt.py` — Formats context, removes overlapping chunks, builds the prompt, and parses/validates model JSON and citation markers.
- `src/generation/support.py` — Estimates whether cited code supports a claim, using Ollama or lexical overlap.
- `src/generation/validate.py` — Checks citation file paths, line ranges, and overlap with retrieved chunks.

### `src/graph/`

- `src/graph/__init__.py` — Marks the graph package.
- `src/graph/build.py` — Builds, validates, saves, and loads NetworkX code graphs; also exposes graph navigation helpers.
- `src/graph/calls.py` — Extracts Python call edges and resolves targets conservatively.
- `src/graph/extract.py` — Extracts Python and JavaScript/TypeScript definitions and imports.
- `src/graph/parsers.py` — Selects JavaScript/TypeScript Tree-sitter parsers by extension.
- `src/graph/routes.py` — Extracts FastAPI/Flask-style route decorators and handler relationships.

### `src/indexing/`

- `src/indexing/__init__.py` — Marks the indexing package.
- `src/indexing/embedder.py` — Defines the embedding interface and sends batched embedding requests to local Ollama.
- `src/indexing/pipeline.py` — Orchestrates repository cloning/local access, discovery, chunking, embedding, ChromaDB storage, and BM25 indexing.
- `src/indexing/store.py` — Persists, queries, and manages repository chunks in ChromaDB collections.

### `src/ingestion/`

- `src/ingestion/__init__.py` — Marks the ingestion package.
- `src/ingestion/clone.py` — Validates GitHub URLs and performs bounded, temporary Git clones.
- `src/ingestion/discover.py` — Finds supported, safe text files while applying ignore, size, and file-count rules.
- `src/ingestion/languages.py` — Maps supported file extensions/names to language labels.
- `src/ingestion/overview.py` — Builds a README/dependency-file/tree overview document; it is not called by `index_repo`.

### `src/retrieval/`

- `src/retrieval/__init__.py` — Re-exports the hybrid retriever, rank-fusion function, and retrieval pipeline.
- `src/retrieval/bm25.py` — Tokenizes code identifiers and builds, persists, loads, and searches BM25 indexes.
- `src/retrieval/graph_expand.py` — Expands seed chunks through graph call/import relationships, reranks candidates, and applies a token budget.
- `src/retrieval/hybrid.py` — Implements vector/BM25 retrieval and reciprocal-rank fusion.
- `src/retrieval/pipeline.py` — Composes vector, BM25, hybrid, and reranking stages; its graph-expansion option currently only logs a stage.
- `src/retrieval/rerank.py` — Loads a CPU cross-encoder and reranks retrieved chunks.

### Tests and fixtures

- `tests/test_answer.py` — Tests empty retrieval and propagation of Ollama answer failures.
- `tests/test_api.py` — Tests API input validation, repository scoping, and retrieval-mode flag forwarding.
- `tests/test_bm25.py` — Tests code tokenization, persisted BM25 search, and empty indexes.
- `tests/test_chunking.py` — Tests fixed and AST chunking, metadata, fallback, and large-symbol splitting.
- `tests/test_clone.py` — Tests GitHub URL checks, clone cleanup, and clone-size limits.
- `tests/test_config.py` — Tests settings defaults, environment-over-dotenv precedence, and chunk constraints.
- `tests/test_context.py` — Tests metadata-rich embedding text.
- `tests/test_discover.py` — Tests supported-file discovery, exclusions, safety limits, and classifications.
- `tests/test_embedder.py` — Tests Ollama embedding batching, retries, dimensions, and model configuration.
- `tests/test_graph_build.py` — Tests graph nodes/edges, chunk links, serialization, and validation.
- `tests/test_graph_calls.py` — Tests call-target resolution and ambiguous/unresolved calls.
- `tests/test_graph_extract.py` — Tests Python definition/import extraction and relative-import resolution.
- `tests/test_graph_javascript.py` — Tests JavaScript/TypeScript graph extraction and local imports.
- `tests/test_graph_routes.py` — Tests route extraction and route-to-handler links.
- `tests/test_hybrid.py` — Tests reciprocal-rank fusion and hybrid candidate retrieval.
- `tests/test_metrics.py` — Tests file and line-range evaluation metrics and input validation.
- `tests/test_overview.py` — Tests README/dependency/tree overview generation.
- `tests/test_pipeline.py` — Tests empty/local indexing, skipped files, and repeated indexing.
- `tests/test_prompt.py` — Tests prompt context, JSON repair, citation checks, and overlap removal.
- `tests/test_rerank.py` — Tests cross-encoder loading/scoring and stable rerank ties.
- `tests/test_run_eval.py` — Tests benchmark indexing, metric aggregation, and output files.
- `tests/test_store.py` — Tests ChromaDB upsert, empty queries, dimensions, and commit isolation.
- `tests/test_support.py` — Tests model verdict mapping and lexical fallback for support checks.
- `tests/test_validate.py` — Tests citation path, range, context, and repository checks.
- `tests/fixtures/sample_questions.md` — Lists sample questions and expected source locations.
- `tests/fixtures/sample_repo/README.md` — Describes the small authentication fixture.
- `tests/fixtures/sample_repo/config.py` — Defines fixture application constants.
- `tests/fixtures/sample_repo/login.py` — Implements the fixture login function.
- `tests/fixtures/sample_repo/logout.py` — Implements the fixture logout function.
- `tests/fixtures/sample_repo/token.py` — Implements the fixture token-generation function.
- `tests/fixtures/sample_repo/users.py` — Defines fixture user data.
- `tests/fixtures/sample_js_repo/broken.js` — Provides malformed JavaScript for parser tests.
- `tests/fixtures/sample_js_repo/components.tsx` — Provides TSX definitions/imports for graph tests.
- `tests/fixtures/sample_js_repo/nested/index.ts` — Provides a nested TypeScript import target.
- `tests/fixtures/sample_js_repo/util.ts` — Provides a TypeScript helper import target.

## 2. Flow diagrams

### (a) Indexing a repository

```mermaid
flowchart TD
    URL["GitHub URL"] --> ENTRY["app.cli.main (index) or app.api._run_index"]
    ENTRY --> INDEX["indexing.pipeline.index_repo"]
    INDEX --> CLONE["ingestion.clone.clone_repo"]
    CLONE --> VALIDATE["_repository_url; _run_git; bounded temporary clone"]
    VALIDATE --> DISCOVER["ingestion.discover.discover_files"]
    DISCOVER --> CHOOSE{"chunker"}
    CHOOSE -->|ast| AST["chunking.ast_chunker.chunk_file / chunk_python"]
    CHOOSE -->|fixed| FIXED["chunking.fixed.chunk_fixed"]
    AST --> TEXT["chunking.context.build_embedding_text"]
    FIXED --> TEXT
    TEXT --> EMBED["indexing.embedder.Embedder.embed"]
    EMBED --> OLLAMA_EMBED["_ollama_request -> Ollama /api/embed"]
    OLLAMA_EMBED --> CHROMA["indexing.store.VectorStore.add_chunks -> ChromaDB"]
    AST --> BM25["retrieval.bm25.BM25Index.build -> rank_bm25 -> JSON"]
    FIXED --> BM25
    CHROMA --> DONE["VectorStore.mark_indexed"]
    BM25 --> DONE
    DONE --> CLEAN["index_repo removes temporary clone"]

    subgraph SeparateGraphPath["Separate graph operation; not part of index_repo"]
        STATS["app.cli.main (graph-stats)"] --> PYFILES["discover_files, then Python-file filter"]
        PYFILES --> BUILD["graph.build.build_graph"]
        BUILD --> EXTRACT["extract_files; extract_call_edges; extract_routes"]
        EXTRACT --> GRAPH["NetworkX graph: files, definitions, imports, calls, routes"]
    end
    INDEX -. "does not call build_graph or persist a graph" .-> NOTBUILT["No graph produced by repository indexing"]
```

`index_repo` also supports a local `Path` when explicitly enabled by the CLI.
The API fixes the chunker to `ast` and disables local paths. The graph operation
is separate: the CLI's `graph-stats` path selects Python files and prints node
and edge counts; it does not persist the graph.

### (b) Answering a question

```mermaid
flowchart TD
    ASK["Question + repo_id"] --> ENTRY["app.cli.main (ask) or app.api.ask_question"]
    ENTRY --> ANSWER["generation.answer.answer"]
    ANSWER --> SETTINGS["config.load_settings"]
    ANSWER --> QEMBED["Embedder.embed(question)"]
    QEMBED --> OLLAMA_EMBED["_ollama_request -> Ollama /api/embed"]
    OLLAMA_EMBED --> QUERY{"commit provided?"}
    QUERY -->|yes| COMMIT_QUERY["VectorStore.query"]
    QUERY -->|no| REPO_QUERY["VectorStore.query_repository"]
    COMMIT_QUERY --> EMPTY{"chunks found?"}
    REPO_QUERY --> EMPTY
    EMPTY -->|no| NOINFO["Return 'not enough information'"]
    EMPTY -->|yes| THRESHOLD{"reranker_score_threshold > 0?"}
    THRESHOLD -->|yes| RERANK["Reranker.rerank_with_scores"]
    THRESHOLD -->|no| DEDUP["deduplicate_overlapping_chunks"]
    RERANK --> CHECK{"top score below threshold?"}
    CHECK -->|yes| HINTS["Return not-enough-evidence response"]
    CHECK -->|no| DEDUP
    DEDUP --> PROMPT["generation.prompt.build_prompt -> format_context"]
    PROMPT --> CHAT["_ollama_chat_request -> Ollama /api/chat"]
    CHAT --> PARSE["parse_response_or_fallback -> parse_response"]
    PARSE --> VALIDATE["Validate JSON, retrieved citation locations, and inline markers"]
    VALIDATE --> RETURN["answer returns parsed answer text + retrieved chunks"]
    RETURN --> API_CITES["API builds citation entries from returned chunks"]
    API_CITES --> UI["app.ui renders answer and citations"]

    MODE["X-Retrieval-Mode -> _retrieval_flags"] -. "flags are passed to answer but ignored by its current implementation" .-> ANSWER
    PIPE["RetrievalPipeline.retrieve: vector / BM25 / RRF / optional rerank"] -. "used by evaluation; graph_expansion only logs" .-> NOTLIVE["Not the generation.answer path"]
    EXPAND["retrieval.graph_expand.expand"] -. "standalone helper; not called by answer or RetrievalPipeline" .-> NOTLIVE
    CITE_CHECK["generation.validate.validate_citations"] -. "standalone; not called by answer or API" .-> API_CITES
    SUPPORT["generation.support.check_support"] -. "standalone support estimate; not called by answer" .-> API_CITES
```

The answer function always performs vector retrieval. Although API modes forward
BM25/hybrid/rerank/graph flags, `answer` does not use them. Its configured score
threshold can independently trigger reranking; the current default threshold
is `0.0`, so that branch is off by default. `parse_response` validates the
model's citation objects against retrieved chunk positions and answer markers,
but `answer` returns only the parsed answer text and chunks. The API then
constructs its citation list from all returned chunks; it does not call
`validate_citations`.

## 3. Libraries and models

Third-party Python packages from `pyproject.toml` are listed first; optional
and development packages are marked. The later rows cover external tools,
services, and model names. The “why” column describes verified call-site usage,
not an undocumented reason for the original dependency choice.

| Name | What it is | Why it is used here | File where it is used |
|---|---|---|---|
| `pathspec` | Git-style path-pattern matcher | Applies repository `.gitignore` rules during discovery. | `src/ingestion/discover.py` |
| `psutil` | Process/system information library | Measures process resident memory around cross-encoder loading and reranking. | `src/retrieval/rerank.py` |
| `chromadb` | Embedded vector database | Persists chunk embeddings and metadata and performs nearest-vector queries. | `src/indexing/store.py` |
| `tree-sitter` | Incremental parsing framework | Provides parsers and syntax trees for chunking and source/graph extraction. | `src/chunking/ast_chunker.py`, `src/graph/calls.py`, `src/graph/extract.py`, `src/graph/parsers.py`, `src/graph/routes.py` |
| `tree-sitter-python` | Python Tree-sitter grammar | Parses Python for AST-aware chunking, definitions, calls, and routes. | `src/chunking/ast_chunker.py`, `src/graph/calls.py`, `src/graph/extract.py`, `src/graph/routes.py` |
| `tree-sitter-javascript` | JavaScript Tree-sitter grammar | Parses JavaScript and JSX graph inputs. | `src/graph/parsers.py` |
| `tree-sitter-typescript` | TypeScript/TSX Tree-sitter grammar | Parses TypeScript and TSX graph inputs. | `src/graph/parsers.py` |
| `pydantic` | Data validation/model library | Validates API request bodies and evaluation benchmark schemas. | `src/app/api.py`, `src/evaluation/benchmark_schema.py` |
| `fastapi` | Python web API framework | Exposes asynchronous indexing jobs, job status, and repository-scoped Q&A routes. | `src/app/api.py` |
| `PyYAML` (`yaml`) | YAML parser | Reads evaluation benchmark files. | `src/evaluation/benchmark_schema.py` |
| `rank-bm25` | BM25 ranking implementation | Scores tokenized code chunks for lexical retrieval. | `src/retrieval/bm25.py` |
| `networkx` | Graph data-structure/algorithm library | Stores and navigates code relationship graphs. | `src/graph/build.py` |
| `sentence-transformers` | Sentence embedding and cross-encoder library | Loads the configured CPU cross-encoder for reranking. | `src/retrieval/rerank.py` |
| `streamlit` (optional `ui`) | Python web UI framework | Renders the browser interface and communicates with the FastAPI backend. | `src/app/ui.py`, `pyproject.toml` |
| `pytest` (development) | Python test runner | Runs the automated test suite. | `tests/`, `pyproject.toml` |
| `ruff` (development) | Python linter/formatter | Supplies the configured lint rules and target Python version. | `pyproject.toml` |
| `uvicorn` | ASGI server | The README and startup script invoke it to serve `app.api:app`; it is not declared in `pyproject.toml`. | `README.md`, `start.ps1` |
| Ollama | Local model-serving process with HTTP API | Receives embedding and chat requests at `http://127.0.0.1:11434`; it is not a Python package dependency. | `src/indexing/embedder.py`, `src/generation/answer.py` |
| `nomic-embed-text` | Ollama embedding model name | Default model used to embed repository chunks and questions. | `config.py`, `src/indexing/embedder.py` |
| `qwen2.5-coder:3b` | Ollama chat model name | Default model used to generate answers and support-check responses. | `config.py`, `src/generation/answer.py`, `src/generation/support.py` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Sentence-Transformers cross-encoder model name | Default model used to score and rerank retrieved chunks. | `config.py`, `src/retrieval/rerank.py` |
| `qwen2.5-coder:7b` | Ollama chat model name documented for the diagnostic script | README documents it as that script's default chat model; it is not the configured application generation model. | `README.md` |

Python standard-library modules are also used (including `pathlib`, `subprocess`,
`urllib.request`, `json`, and `ast`); no extra package is required for them.

## 4. Important settings in `config.py`

Settings are resolved in this order: process environment, `.env`, then the
defaults below. At inspection time no `.env` file or corresponding environment
overrides were present, so the effective values matched these defaults.
Relative directories resolve under `PROJECT_ROOT` (`D:\Codebase Q&A` in this
checkout).

| Setting | What it controls | Default / effective value observed |
|---|---|---|
| `PROJECT_ROOT` | Root used to resolve relative settings paths. | Derived from `config.py`; `D:\Codebase Q&A` |
| `EMBEDDING_MODEL` | Ollama model used for chunk and question embeddings. | `nomic-embed-text` |
| `GENERATION_MODEL` | Ollama chat model used for answer generation and support checks. | `qwen2.5-coder:3b` |
| `CHUNK_SIZE` | Validated setting intended for chunk sizing; no current chunker reads it. AST chunking uses its own limit and fixed chunking uses its function arguments. | `800` |
| `CHUNK_OVERLAP` | Validated setting intended for chunk overlap; no current chunker reads it. Fixed chunking defaults to 10 overlapping lines. Must be smaller than `CHUNK_SIZE`. | `120` |
| `DATA_DIR` | Base directory for local data. | `data` -> `D:\Codebase Q&A\data` |
| `SOURCE_DIR` | Trusted base directory used for cloned repositories. | `data/source` -> `D:\Codebase Q&A\data\source` |
| `INDEX_DIR` | Local vector and BM25 index directory. | `data/index` -> `D:\Codebase Q&A\data\index` |
| `EVALUATION_DIR` | Configured evaluation-output directory; `run_eval.py` currently defaults output to `results` instead. | `data/evaluation` -> `D:\Codebase Q&A\data\evaluation` |
| `CLONE_TIMEOUT_SECONDS` | Timeout for Git clone/fetch operations. | `120` |
| `CLONE_MAX_SIZE_BYTES` | Maximum accepted cloned-repository size. | `209715200` (200 MiB) |
| `RERANKER_MODEL` | Sentence-Transformers cross-encoder name. | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `RERANKER_SCORE_THRESHOLD` | Positive threshold activates answer-path reranking and can reject low-scoring evidence. | `0.0` (threshold branch is disabled unless raised) |

The integer and float settings are parsed and checked for non-negative values;
the score threshold must also be finite. `CHUNK_OVERLAP >= CHUNK_SIZE` raises
`ValueError`.

## 5. Things not determined from the inspected code

- Whether Ollama is running, or whether the configured embedding, chat, and
  cross-encoder model artifacts are installed locally; this inspection did not
  query the local service or inspect its model store.
- Why these particular model names, chunk defaults, or retrieval thresholds
  were selected; the code defines their roles and values but not the selection
  rationale.
- Whether an externally supplied `uvicorn` installation is available; it is
  invoked/documented but not declared by `pyproject.toml`.
- Runtime call targets for dynamic Python calls and full runtime behavior of
  decorators, callbacks, inheritance dispatch, or rebinding. The graph call
  extractor explicitly uses conservative lexical resolution and leaves such
  targets unresolved or ambiguous.
- Whether a graph is built and consumed by any external caller beyond the
  checked-in CLI/tests. The checked-in `index_repo` and answer path do not
  build or expand a graph.
