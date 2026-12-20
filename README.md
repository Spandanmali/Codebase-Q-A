# Codebase Q&A

Codebase Q&A is a local, free-to-run assistant for asking questions about a public GitHub repository.
It indexes repository files locally and generates answers with a local Ollama model.
Answers include file and line-range citations that the backend checks against the retrieved context.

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
    ANSWER --> QUERY["VectorStore.query"]
    QUERY --> THRESHOLD{"RERANKER_SCORE_THRESHOLD > 0?"}
    THRESHOLD -->|yes| RERANK["retrieval.rerank.Reranker"]
    THRESHOLD -->|no| PROMPT["generation.prompt.build_prompt"]
    RERANK --> PROMPT
    PROMPT -->|Ollama /api/chat| PARSE["generation.prompt.parse_response_or_fallback"]
    PARSE --> CITE["app.api maps citation markers to retrieved file and line ranges"]

    DISCOVER -. "separate CLI graph-stats operation" .-> GRAPH["graph.build.build_graph"]
    BM25 -. "separate retrieval/evaluation path" .-> RETRIEVAL["retrieval.pipeline.RetrievalPipeline"]
    GRAPH -. "standalone helper, not used by /ask" .-> EXPAND["retrieval.graph_expand.expand"]
```

The UI's retrieval-mode options are currently not connected to the live answer retrieval: `/ask` always uses vector search. `index_repo` builds both ChromaDB and BM25 indexes, but BM25, hybrid retrieval, and the graph helpers are separate from that live answer path. Reranking in `generation.answer` is controlled by `RERANKER_SCORE_THRESHOLD`, which defaults to `0.0` (off).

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
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,ui]"
```

Install the Ollama models above, make sure Ollama is running, then start the app:

```powershell
.\start.ps1
```

`start.ps1` sets `DEBUG_TRACE=1` and `PYTHONPATH=src`, opens a new PowerShell window for the FastAPI backend on port `8000`, then a second for Streamlit on port `8501`, and opens `http://localhost:8501` in your browser after a short delay. Keep both server windows open while using the UI.

## How to use it

1. In the sidebar, enter a public GitHub URL such as `https://github.com/owner/repository` and select **Index repository**.
2. Wait for the indexing job to finish. Its states are `queued` (waiting), `running` (indexing), `completed` (ready to ask), and `failed` (indexing stopped; an error is shown).
3. Choose a retrieval mode, enter a question, and submit it.
4. Read the answer, its status and any warnings. Expand a cited chunk to view its source file, line range, and text; expand **Also retrieved** to inspect other search results.

The four sidebar choices send these flag combinations:

- **Vector**: vector similarity retrieval.
- **Hybrid**: vector plus BM25 lexical retrieval, with hybrid rank fusion.
- **Hybrid + rerank**: hybrid retrieval followed by cross-encoder reranking.
- **Hybrid + rerank + graph**: hybrid retrieval, reranking, and a graph-expansion request.

These are the intended flag configurations, not four currently distinct behaviors in the UI: `generation.answer.answer` ignores the mode flags and uses vector search. The separate `RetrievalPipeline` implements vector/BM25/hybrid/reranking; its graph-expansion option currently only logs a stage. `retrieval.graph_expand.expand` exists as a standalone helper but is not called by indexing or `/ask`.

Answer statuses:

- `supported`: the answer parser accepted the response and found no missing-citation warnings. This describes citation structure, not factual truth.
- `partially_supported`: one or more repository claims lack a recognized citation or trigger a warning.
- `rejected`: the model response failed parsing/validation; the displayed answer explains the validation failure.

Warnings are displayed when the parser cannot associate a repository claim with a retrieved citation or finds a repository mention it cannot match. A no-context response such as `not enough information` can still have status `supported` because it makes no uncited repository claim.

The API also returns a per-citation `valid` or `invalid_file` label. In the live `/ask` route this label is based only on whether metadata contains a string file path that is not absolute; it does not check file existence, path traversal, or line bounds there. The more complete `generation.validate.validate_citations` helper checks file existence, line bounds, and overlap with retrieved context, but `/ask` does not call it.

## How it works

- **Chunking:** indexing uses AST-aware chunking for Python; other discovered files use fixed line windows in AST mode, and Python parser failures fall back to fixed chunking. Python functions and methods within both `CHUNK_MAX_LINES` (45 by default) and `CHUNK_MAX_TOKENS` (400 estimated as characters / 4) remain whole; longer functions are split into parts at statement boundaries where possible. Each split part includes a full-path context header in indexed text, counted toward the token limit and excluded from displayed citation code; citation line ranges continue to refer to source lines.
- **Hybrid index:** each chunk is embedded through Ollama and stored in ChromaDB; BM25 indexes chunk text separately. The live answer path queries ChromaDB only.
- **Reranking:** the code has a local sentence-transformers CrossEncoder. The answer path runs it only when `RERANKER_SCORE_THRESHOLD` is positive; its default is zero.
- **Graph expansion:** `graph.build.build_graph` builds a graph in the separate CLI `graph-stats` flow, and `retrieval.graph_expand.expand` can expand seeds as a helper. Indexing and the live answer flow do not build/use that graph.
- **Citation resolution:** the prompt numbers context chunks; the answer parser checks model markers against those chunks, and the API resolves each marker to that retrieved chunk's file and line range.
- **Validation:** the parser checks response/citation structure and reports missing-citation warnings. The standalone file/range/context validator is not invoked by `/ask`, and neither path proves that every cited statement is true.

## Supported files and languages

File discovery recognizes these labels/extensions: Python, JavaScript, TypeScript, Java, Kotlin, Scala, Go, Rust, C, C++, C#, PHP, Ruby, Swift, Dart, shell, SQL, HTML, CSS, SCSS, Less, Vue, Svelte, Markdown, reStructuredText, plain text, JSON, YAML, TOML, XML, Gradle, properties, INI, CFG, `.env.example`, Dockerfile, and Makefile. Discovery also skips ignored, generated, secret-named, binary, oversized, and otherwise unsafe files. AST-aware chunking is specifically for Python; recognizing a file type does not mean every language has syntax-aware parsing.

## Debugging traces

Set `DEBUG_TRACE=1` in the backend process to save a JSON trace for each `/ask` request. The `start.ps1` launcher already enables it. Traces are written under the project-root `debug/` directory as `ask-<uuid>.json` and may include the question, retrieved chunk locations, prompt, raw model output, and final answer. Keep them local if they contain repository content.

## Tests

Run the test suite from the project root in PowerShell (after installing the `dev` extra):

```powershell
$env:PYTHONPATH = "src"
python -m pytest
```

Tests cover configuration, clone and discovery safety, chunking, Ollama request handling, ChromaDB and BM25 storage/search, retrieval and reranking helpers, graph construction, prompt/citation parsing, the API/UI, and evaluation metrics. Most external-model behavior is tested with fakes; the suite is not an end-to-end model-quality benchmark.

## Tested so far

Manually tested on one repository (DevRoom, written by the author) with 8 questions, self-scored using `git grep`: 6 correct, 1 probably correct (not fully verified), and 1 partly correct (a function name was likely wrong). One of the 6 correct answers was the Redis question, where the repository had no evidence and the system correctly said so. This is a small, self-scored sample, not a benchmark.

There are no automated answer-quality benchmark numbers yet. The repository does contain historical automated **retrieval** metrics in `results/ast_vector.json`, `results/ast_bm25.json`, and `results/ast_hybrid.json`; they measure retrieval locations, not whether generated answers are correct.

## Known limitations

- A small local model can state false details while producing citations that pass the parser's structural checks.
- `supported` means the parser found no missing-citation warnings; it does not prove that every sentence is true or that the file and line range exist in the checked-out source. The stronger citation validator is not currently connected to `/ask`.
- Only one repository has been manually tested so far; the manual sample is small and self-scored.
- Use public GitHub repositories; the project provides no supported private-repository authentication flow.
- Large repositories can take a long time to clone, chunk, and embed. Cloning is limited by the configured size limit (200 MiB by default); discovery also limits individual files to 500 KiB and repositories to 5,000 indexable files.
- Vector, BM25, hybrid retrieval, and reranking are wired into the live Q&A flow. The graph-expansion flag is forwarded, but graph expansion is not yet implemented as a retrieval stage.
- Supported file labels are listed above, but only Python receives AST-aware chunking in the indexing flow.

## Project structure

- `src/app/` - FastAPI backend, Streamlit UI, and CLI entry points.
- `src/ingestion/` - GitHub URL validation, cloning, and safe file discovery.
- `src/chunking/` - AST-aware Python and fixed-window chunking, plus chunk metadata.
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

After changing chunk settings or upgrading the chunk format, rebuild an existing repository index with `--force`:

```powershell
.\.venv\Scripts\python.exe -m src.app.cli index https://github.com/psf/requests --force
```
- `debug/` - Request traces when `DEBUG_TRACE=1`; created at runtime.

To explicitly remove every local index for a repository, run
`python scripts/delete_index.py --repo psf/requests`. The script lists matching
Chroma collections and BM25 files and requires confirmation before deleting them.
