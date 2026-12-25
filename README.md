# Codebase Q&A

Codebase Q&A is a local assistant for asking questions about a public GitHub repository.
It indexes repository files locally and generates answers with a local Ollama model.
Answers include file and line-range citations; the backend checks their markers against retrieved context.

## Pipeline

```mermaid
flowchart LR
    URL["GitHub URL"] --> API["app.api._run_index"]
    API --> INDEX["indexing.pipeline.index_repo"]
    INDEX --> CLONE["ingestion.clone.clone_repo"]
    CLONE --> DISCOVER["ingestion.discover.discover_files"]
    DISCOVER --> CHUNK["chunking.ast_chunker / chunking.fixed"]
    CHUNK --> EMBED["indexing.embedder.Embedder"]
    EMBED -->|Ollama /api/embed| CHROMA["indexing.store.VectorStore / ChromaDB"]
    CHUNK --> BM25["retrieval.bm25.BM25Index"]

    UI["app.ui -> app.api /ask"] --> ANSWER["generation.answer.answer"]
    ANSWER --> PIPELINE["retrieval.pipeline.RetrievalPipeline"]
    PIPELINE -->|when enabled| VECTOR["Vector search"]
    PIPELINE -->|when enabled| BM25["BM25 search"]
    VECTOR -->|hybrid mode| FUSION["Hybrid rank fusion"]
    BM25 --> FUSION
    VECTOR -->|rerank mode| RERANK["Cross-encoder reranking"]
    FUSION -->|rerank mode| RERANK
    VECTOR --> PROMPT["generation.prompt.build_prompt"]
    FUSION --> PROMPT
    RERANK --> PROMPT
    PROMPT -->|Ollama /api/chat| PARSE["generation.prompt.parse_response_or_fallback"]
    PARSE --> CITE["app.api maps citation markers to retrieved file and line ranges"]

    DISCOVER -. "separate CLI graph-stats operation" .-> GRAPH["graph.build.build_graph"]
    PIPELINE -. "flag currently logs a stage only" .-> EXPAND["Graph expansion (not implemented)"]
```

`/ask` passes the selected retrieval-mode flags through `generation.answer.answer` to `RetrievalPipeline`. `index_repo` builds both ChromaDB and BM25 indexes. Graph expansion is not implemented in the retrieval pipeline: enabling its flag only logs a stage, so graph mode currently returns the same retrieval results as hybrid + rerank.

## Requirements

- Python `>=3.11,<3.14` (Python 3.11, 3.12, or 3.13).
- [Ollama](https://ollama.com/) running locally at its default address, `http://127.0.0.1:11434`.
- The Ollama models configured by default in `config.py`:

  ```powershell
  ollama pull nomic-embed-text
  ollama pull qwen2.5-coder:7b
  ```

- The configured reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`. It is a `sentence-transformers` CrossEncoder, not an Ollama model; it is loaded by the separate reranking code when used.

The first answer can be slow while Ollama loads the generation model. The first embedding request may also take longer if its model is not already resident.

## Setup and run (Windows PowerShell)

From a fresh clone:

```powershell
git clone https://github.com/Spandanmali/Codebase-Q-A.git
Set-Location Codebase-Q-A
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ui]"
```

Install the Ollama models above and make sure Ollama is running.

## Quick start

From the project root, choose one command to start the app:

```powershell
.\start.ps1
.\start.ps1 -Trace
```

Stop the app with:

```powershell
.\stop.ps1
```

The first two commands start the backend and UI; `-Trace` enables backend request traces. If PowerShell blocks scripts, run `powershell -ExecutionPolicy Bypass -File .\start.ps1`.

Always use the project's `.venv` Python for app, test, and CLI commands. Keep both server windows open while using the UI. Restart the backend after changing `config.py`; the reload watcher is scoped to `src`.

## How to use it

1. In the sidebar, enter a public GitHub URL such as `https://github.com/owner/repository` and select **Index repository**.
2. Wait for the indexing job to finish. Its states are `queued` (waiting), `running` (indexing), `completed` (ready to ask), and `failed` (indexing stopped; an error is shown).
3. Choose a retrieval mode, enter a question, and submit it.
4. Read the answer, its status and any warnings. Expand a cited chunk to view its source file, line range, and text; expand **Also retrieved** to inspect other search results.

The four sidebar choices select these retrieval stages:

- **Vector**: vector similarity search only.
- **Hybrid**: vector and BM25 lexical search, combined with reciprocal-rank fusion.
- **Hybrid + rerank**: hybrid search followed by cross-encoder reranking.
- **Hybrid + rerank + graph**: the same hybrid search and reranking, with the graph-expansion flag enabled. Graph expansion is not implemented, so this currently returns the same results as **Hybrid + rerank**.

Hybrid retrieval requires a BM25 index. If that index is unavailable, the answer path warns and falls back to vector search. Reranking uses the configured local cross-encoder. `RERANKER_SCORE_THRESHOLD` defaults to `0.0`; a positive value filters reranked candidates by score.

Answer statuses:

- `supported`: the answer parser accepted the response and found no missing-citation warnings. It does not establish that cited files exist or that the answer is factually true.
- `partially_supported`: one or more repository claims lack a recognized citation or trigger a warning.
- `rejected`: the model response failed parsing/validation; the displayed answer explains the validation failure.

Warnings are displayed when the parser cannot associate a repository claim with a retrieved citation or finds a repository mention it cannot match. A no-context response such as `not enough information` can still have status `supported` because it makes no uncited repository claim.

The API also returns a per-citation `valid` or `invalid_file` label. In the live `/ask` route, `valid` means metadata contains a string file path that is not absolute; it does not check file existence, path traversal, or line bounds. The separate `generation.validate.validate_citations` helper checks file existence, line bounds, and overlap with retrieved context, but `/ask` does not call it.

## How it works

- **Chunking:** indexing uses AST-aware chunking for Python, JavaScript and TypeScript; other discovered files use fixed line windows in AST mode, and parser failures fall back to fixed chunking. Python functions and methods within both `CHUNK_MAX_LINES` (45 by default) and `CHUNK_MAX_TOKENS` (400 estimated as characters / 4) remain whole; longer functions are split into parts at statement boundaries where possible. JavaScript and TypeScript function-level chunks use the same limits and source-line metadata. Split parts include a full-path context header in indexed text, counted toward the token limit and excluded from displayed citation code. Changing either chunk setting requires rebuilding existing indexes.
- **Retrieval:** vector search uses ChromaDB; BM25 indexes chunk text separately. Hybrid mode fuses vector and BM25 result rankings. Hybrid + rerank adds a local sentence-transformers CrossEncoder after retrieval.
- **Graph expansion:** `graph.build.build_graph` is used by the separate CLI `graph-stats` flow. Although the answer pipeline accepts a graph-expansion flag, it currently only logs that stage and does not expand results.
- **Citation resolution:** the prompt numbers context chunks; the answer parser checks model markers against those chunks, and the API resolves each marker to that retrieved chunk's file and line range.
- **Validation:** the parser checks response/citation structure and reports missing-citation warnings. The standalone file/range/context validator is not invoked by `/ask`, and neither path proves that every cited statement is true.

## Supported files and languages

File discovery recognizes these labels/extensions: Python, JavaScript, TypeScript, Java, Kotlin, Scala, Go, Rust, C, C++, C#, PHP, Ruby, Swift, Dart, shell, SQL, HTML, CSS, SCSS, Less, Vue, Svelte, Markdown, reStructuredText, plain text, JSON, YAML, TOML, XML, Gradle, properties, INI, CFG, `.env.example`, Dockerfile, and Makefile. Discovery also skips ignored, generated, secret-named, binary, oversized, and otherwise unsafe files. AST-aware chunking covers Python, JavaScript and TypeScript; other discovered languages use fixed windows.

## Debugging traces

Use `.\start.ps1 -Trace` to set `DEBUG_TRACE=1` in the backend process and save a JSON trace for each `/ask` request. Traces are written under the project-root `debug/` directory as `ask-<uuid>.json` and may include the question, retrieved chunk locations, prompt, raw model output, and final answer. Keep them local if they contain repository content.

## Tests

Run the test suite from the project root in PowerShell (after installing the `dev` extra):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest
```

The current suite has **164 passing tests**. Tests cover configuration, clone and discovery safety, chunking, Ollama request handling, ChromaDB and BM25 storage/search, retrieval and reranking helpers, graph construction, prompt/citation parsing, the API/UI, and evaluation metrics. Most external-model behavior is tested with fakes; the suite is not an end-to-end model-quality benchmark.

## Tested so far

Manual, self-scored tests have been run on two repositories:

- **DevRoom** (written by the author): 8 questions; 6 correct, 1 probably correct, and 1 partly correct.
- **psf/requests**: 8 questions. Good answers covered cookies, the publish workflow, timeouts, the `Session` class, and basic authentication (the last was partly padded with documentation). A function lookup about redirects did not name `resolve_redirects`; a config-file question about supported Python versions also failed.

This is a small, self-scored sample, not a benchmark. There are no automated answer-quality numbers. The saved files `results/ast_vector.json`, `results/ast_bm25.json`, and `results/ast_hybrid.json` contain retrieval metrics, not generated-answer quality scores.

## Known limitations

- Questions about one specific function can miss it; in the manual sample, the reranker appeared to favor short chunks that repeat query words. Config-file questions can also miss.
- A small local model can state false details while producing citations that pass the parser's structural checks.
- `supported` means the parser found no missing-citation warnings. The `/ask` route does not verify that cited files exist, that line ranges are in bounds, or that every sentence is true. Its citation file label only checks for a non-absolute path.
- Only two repositories have been manually tested; the sample is small and self-scored, not a benchmark.
- Code-aware analysis and AST-aware chunking cover Python and JavaScript/TypeScript; other discovered file types can still be indexed as text with fixed-window chunking.
- The UI/API indexing flow is for public GitHub repositories and has no private-repository authentication. The CLI separately supports local paths with `--local`.
- Large repositories can take a long time to clone, chunk, and embed. Cloning is limited by the configured size limit (200 MiB by default); discovery also limits individual files to 500 KiB and repositories to 5,000 indexable files.
- Graph expansion is not implemented as a retrieval stage. The graph mode currently returns the same results as hybrid + rerank.

## Project structure

- `src/app/` - FastAPI backend, Streamlit UI, and CLI entry points.
- `src/ingestion/` - GitHub URL validation, cloning, and safe file discovery.
- `src/chunking/` - AST-aware Python, JavaScript and TypeScript chunking, fixed-window fallback, and chunk metadata.
- `src/indexing/` - Ollama embeddings, ChromaDB storage, and repository indexing pipeline.
- `src/retrieval/` - BM25, hybrid retrieval, reranking, and graph-expansion helpers.
- `src/graph/` - Code graph construction and source relationship extraction.
- `src/generation/` - Answer prompts, parsing, support checks, and citation validation.
- `src/evaluation/` - Retrieval benchmark schemas, runners, and metrics.
- `tests/` - Unit tests and small repository fixtures.
- `docs/` - Project map and developer guide.
- `scripts/` - Repository utility and diagnostic scripts.
- `results/` - Saved retrieval-metric JSON artifacts.
- `data/` - Local indexes and generated data; created/used at runtime.

After changing `CHUNK_MAX_LINES` or `CHUNK_MAX_TOKENS`, rebuild the repository index so its chunks reflect the new settings. First remove the existing indexes for that repository; the script asks for confirmation:

```powershell
.\.venv\Scripts\python.exe scripts/delete_index.py --repo psf/requests
.\.venv\Scripts\python.exe -m src.app.cli index https://github.com/psf/requests --force
```

The CLI `index` command also accepts `--force` to re-index an existing repository. Replace `psf/requests` with the repository identifier and URL you want to rebuild.

- `debug/` - Request traces when `DEBUG_TRACE=1`; created at runtime.
