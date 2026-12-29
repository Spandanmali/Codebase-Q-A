# Codebase Q&A

Codebase Q&A is a local question-and-answer tool for understanding a public GitHub repository.

- Local: repository data and model calls run on your computer.
- Free to run: it uses local Ollama models and local indexes.

- AST chunking: Python, JavaScript, and TypeScript files use Tree-sitter syntax boundaries.

## What it is and why it exists

An unfamiliar repository can contain many files, symbols, and documentation pages. Codebase Q&A indexes one repository and lets you ask about it.

You can ask questions such as:

- "Where is user authentication implemented?"
- "What does the `Session` class do?"
- "How are errors handled?"
- "What technologies does this project use?"

The answer is based on retrieved code chunks. It also shows the file and line range used by each citation.

## Features

- Clone and index one public GitHub repository.
- Search source with dense vector search.
- Optionally use BM25 keyword search and weighted rank fusion.
- Optionally rerank hybrid results with a cross-encoder.
- Add file-header chunks for missing top-of-file context.
- Return snippet-based citations mapped to real file and line ranges.
- Show supported, partially supported, or rejected answer statuses.
- Record debug traces with `start.ps1 -Trace`.

## Screenshot


![Home page](docs/images/image1.png)
![Indexing Process](docs/images/image3.png)
![Retrieval Mode](docs/images/image2.png)
![Indexing Completed](docs/images/image4.png)
![Generating Answer](docs/images/image5.png)
![Answer Generated](docs/images/image6.png)


## How it works

```mermaid
flowchart TD
    A[GitHub repository URL] --> B[Clone repository]
    B --> C[Discover supported text files]
    C --> D[Chunk files]
    D --> E[Embed chunk text with Ollama]
    E --> F[Store vectors in ChromaDB]
    E --> G[Build BM25 index]
    H[User question] --> I[Route question]
    I --> J[Retrieve chunks]
    F --> J
    G --> J
    J --> K[Build context prompt]
    K --> L[Generate answer with Ollama]
    L --> M[Validate citation markers and file locations]
    M --> N[Return answer and citations]
```

### 5.1 Cloning and choosing files

The API validates the URL as `https://github.com/<owner>/<repo>` without credentials, ports, queries, fragments, or redirects.

`src/ingestion/clone.py` clones into a fresh temporary directory under `data/source/`. The clone is limited by `CLONE_TIMEOUT_SECONDS` (120 seconds) and `CLONE_MAX_SIZE_BYTES` (200 MB).

`src/ingestion/discover.py` scans text files and skips:

- `.git`, dependencies, build output, caches, virtual environments, and other generated directories;
- lock files, minified files, source maps, generated declaration files, and generated Python files;
- secret-named files and key or certificate files;
- files larger than 500 KB;
- binary, unreadable, or UTF-8-invalid files;
- symlinks and files outside the repository.

The default limit is 5,000 indexable files. The repository's `.gitignore` is also applied.

### 5.2 Chunking

A chunk is a section of a file with a stable ID, start line, end line, text, and symbol metadata.

`src/chunking/ast_chunker.py` uses Tree-sitter AST chunking for Python, JavaScript, JSX, MJS, CJS, TypeScript, and TSX files. Other file types use fixed line windows.

`CHUNK_MAX_LINES` defaults to 45 and `CHUNK_MAX_TOKENS` defaults to 400. These limits apply to AST splits. AST chunking records a context header such as:

`file :: Class.function (part N of M)`

When a split function or method is too large, the chunker separates the signature, docstring, and body where possible. If one file fails, indexing falls back to fixed windows for that file and increments `chunk_fallbacks`.

Fixed chunking uses 60-line windows with 10 overlapping lines. It is used for unsupported file types and as a fallback.

Each chunk keeps file path, line range, language, chunker name, symbol name, symbol type, parent class, docstring, and context.

### 5.3 Embeddings

The default embedding model is `nomic-embed-text`. It runs through Ollama at `http://127.0.0.1:11434/api/embed`.

Existing indexes created with this model contain 768-dimensional vectors. The text embedded for each chunk combines the file path, parent class, symbol name, symbol type, and chunk source text.

### 5.4 Storage

ChromaDB is a local vector database. Collections use a commit-specific name based on repository, commit, chunker, and embedding model. The collection metadata uses cosine distance.

The collection stores chunk IDs, source text, embeddings, and metadata. BM25 code-aware search stores a JSON file under `data/index/bm25-<hash>.json`.

A collection is marked complete only after all chunks and the BM25 file are saved. The marker is stored in ChromaDB metadata and includes `index_version = 5` and `indexed = true`. Incomplete indexes are deleted and rebuilt.

The checked-in paths are:

| Path | Use |
|---|---|
| `data/source/` | Temporary Git checkouts |
| `data/index/` | ChromaDB collections and BM25 JSON files |
| `data/evaluation/` | Evaluation data |
| `debug/` | Optional JSON traces from `-Trace` |

### 5.5 Retrieval modes

| Mode | Behavior |
|---|---|
| `vector` | Dense similarity search. Default mode. |
| `hybrid` | Vector search plus BM25, combined with weighted rank fusion. |
| `hybrid+rerank` | Hybrid retrieval followed by cross-encoder reranking. |

Vector search is the default because a 10-question saved comparison found it equal to hybrid in hit count and easier to predict. `hybrid+rerank+graph` is accepted as a backward-compatible alias, but graph expansion is not implemented.

The cross-encoder is `cross-encoder/ms-marco-MiniLM-L-6-v2`. It runs locally through Sentence Transformers. The default rerank pool is 40 chunks.

### 5.6 Building the context given to the model

Retrieval starts with `RETRIEVAL_TOP_K` (8) final chunks and `RETRIEVAL_CANDIDATES` (40) candidates.

The answer builder:

1. Removes complete containment duplicates and overlapping chunks that are fully inside another chunk.
2. Keeps top-3 chunks even when they are short.
3. Applies `CONTEXT_MIN_CHUNK_LINES` (4) to other chunks.
4. Prefers source chunks over tests and docs when `SOURCE_PREFERENCE=true`, except for questions that mention tests or documentation.
5. Adds a file-header chunk when `INCLUDE_FILE_HEADER_CHUNK=true` and a retrieved chunk is from code.
6. Fits the prompt to a 4,096-word-based context budget.

Snippets are numbered in retrieval order: `[1]`, `[2]`, and so on.

### 5.7 Generation

The default answer model is `qwen2.5-coder:7b`. Ollama chat receives a plain-text prompt with exactly two sections:

- `General background`
- `In this repository`

The prompt tells the model to make repository claims only from the numbered snippets and to cite every repository sentence with `[n]`. The default generation temperature is 0 and the fixed seed is 42.

The timeout is `GENERATION_TIMEOUT_SECONDS` (180 seconds).

### 5.8 Citations and statuses

The parser maps a `[n]` marker to the `n`th retrieved chunk and replaces it with file and line metadata. Duplicate citations are removed. It also tries to attach citations automatically when a sentence names an identifier found in a chunk.

Statuses:

| Status | Meaning |
|---|---|
| `supported` | Repository sentences had usable citations and no validation warnings. |
| `partially_supported` | A missing marker, tiny citation, or unresolved repository mention produced a warning. |
| `rejected` | The answer was empty or had an invalid citation number, or another parser rule rejected it. |

Citation validation checks that a file exists inside the repository, its line range is valid, and its range overlaps retrieved context.

This does not prove that an answer is true or that the cited code supports the complete claim. The separate support checker is not in the live answer flow.

### 5.9 Question routing

The router checks questions in this order:

1. Greetings and thanks.
2. Project-overview patterns.
3. Code-like tokens and repository references.
4. A chit-chat pattern list.
5. Vector distance against the repository index.

The default distance threshold is `OFF_TOPIC_DISTANCE=0.50`. A question can be routed as off-topic only when it has no code-like token or repository reference and it matches a chit-chat pattern or is farther than the threshold.

| Model | Used for | Runs where | Setting |
|---|---|---|---|
| `nomic-embed-text` | Embedding source chunks and questions | Ollama | `EMBEDDING_MODEL` |
| `qwen2.5-coder:7b` | Generating answers | Ollama | `GENERATION_MODEL` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranking retrieved chunks | Sentence Transformers locally | `RERANKER_MODEL` |

## Tech stack

Python, FastAPI, Streamlit, Ollama, ChromaDB, Tree-sitter, BM25, Sentence Transformers, and NetworkX.

## Requirements and installation

- Windows PowerShell.
- Python 3.11 through 3.12; `pyproject.toml` requires Python 3.11 or newer and below 3.14.
- Ollama running at `http://127.0.0.1:11434`.
- Git.

Create the environment and install the project:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[ui,dev]"
ollama pull nomic-embed-text
ollama pull qwen2.5-coder:7b
```

Ollama must be running before indexing or asking a question.

## Quick start

Start Ollama, then run:

```powershell
.\start.ps1
```

Use `.\start.ps1 -Trace` to save one JSON trace per question under `debug/`. The script starts:

- Backend: `http://127.0.0.1:8000`
- API documentation: `http://127.0.0.1:8000/docs`
- UI: `http://localhost:8501`

Stop both services with:

```powershell
.\stop.ps1
```

In the UI:

1. Enter a public GitHub repository URL.
2. Select the retrieval mode.
3. Wait for the index status to become completed.
4. Ask a code question.

Example questions:

- "Where is user authentication implemented?"
- "How does the project handle errors?"
- "What does the `Session` class do?"

## Configuration

Copy `.env.example` to `.env` to override settings. Environment variables take priority over `.env`.

| Name | Default | What it does |
|---|---:|---|
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama model used to embed chunks and questions |
| `GENERATION_MODEL` | `qwen2.5-coder:7b` | Ollama model used to generate answers |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder used for reranking |
| `CHUNK_SIZE` | `800` | Config value; AST and fixed chunkers do not read it |
| `CHUNK_OVERLAP` | `120` | Config value; fixed chunking uses its own 60-line/10-line values |
| `CHUNK_MAX_LINES` | `45` | Maximum lines for AST chunks |
| `CHUNK_MAX_TOKENS` | `400` | Estimated maximum tokens for AST chunks |
| `CONTEXT_MIN_CHUNK_LINES` | `4` | Minimum context size for non-top-3 chunks |
| `SOURCE_PREFERENCE` | `true` | Prefer source code over tests and docs |
| `ANSWER_CONSTRAINTS` | `true` | Add short-answer and citation instructions to prompts |
| `NORMALIZE_SNIPPET_CITATIONS` | `true` | Normalize `snippet [n]` into `[n]` |
| `REQUIRE_VALIDATED_CITATIONS` | `true` | Require enough context lines for citation support |
| `DATA_DIR` | `data` | Base data directory |
| `SOURCE_DIR` | `data/source` | Repository checkout directory |
| `INDEX_DIR` | `data/index` | ChromaDB and BM25 directory |
| `EVALUATION_DIR` | `data/evaluation` | Evaluation directory |
| `CLONE_TIMEOUT_SECONDS` | `120` | Git operation timeout |
| `CLONE_MAX_SIZE_BYTES` | `209715200` | Maximum clone size, 200 MB |
| `RERANKER_SCORE_THRESHOLD` | `0.0` | Minimum reranker score when above zero |
| `RETRIEVAL_CANDIDATES` | `40` | Candidates requested from vector or BM25 retrieval |
| `RERANK_POOL` | `40` | Candidates passed to fusion or reranking |
| `RETRIEVAL_TOP_K` | `8` | Final chunks given to the answer builder |
| `HYBRID_VECTOR_WEIGHT` | `1.0` | Vector weight in weighted rank fusion |
| `HYBRID_BM25_WEIGHT` | `0.4` | BM25 weight in weighted rank fusion |
| `INCLUDE_FILE_HEADER_CHUNK` | `true` | Add a top-of-file chunk for retrieved code files |
| `GENERATION_TEMPERATURE` | `0.0` | Ollama generation temperature |
| `GENERATION_SEED` | `42` | Fixed Ollama generation seed |
| `GENERATION_TIMEOUT_SECONDS` | `180` | Ollama answer timeout |
| `OFF_TOPIC_DISTANCE` | `0.50` | Cosine-distance threshold used by routing |
| `DEBUG_TRACE` | unset | Set to `1` to save JSON traces |

Configuration changes require restarting the backend.

## Project structure

- `config.py` loads settings from `.env` and the process environment.
- `start.ps1` and `stop.ps1` manage the backend and Streamlit UI.
- `src/app/` contains the FastAPI API, Streamlit UI, and CLI.
- `src/ingestion/` contains cloning and file discovery.
- `src/chunking/` contains fixed and Tree-sitter chunking.
- `src/indexing/` embeds and stores repository chunks.
- `src/retrieval/` contains BM25, rank fusion, reranking, and pipeline code.
- `src/generation/` contains routing, prompting, answer generation, and validation.
- `src/graph/` contains separate graph extraction code.
- `src/evaluation/` contains benchmark definitions and evaluation metrics.
- `scripts/` contains trace, index, routing, mode, and answer scoring tools.
- `tests/` contains the pytest suite.
- `results/` contains saved comparison and answer-scoring reports.
- `docs/` contains project documentation.

## Testing

Run the full suite:

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m pytest -q
```

Real result: `250 passed in 62.81s`.

The suite covers cloning, discovery, chunking, embeddings, storage, BM25, hybrid retrieval, reranking, routing, answers, citations, API behavior, and scripts.

## Results so far

These are small, author-scored samples, not benchmarks.

- Manual questions covered four repositories: `Spandanmali/DevRoom`, `psf/requests`, `pallets/click`, and `tj/commander.js`.
- Typical code-question quality was about 7 to 8 out of 10 in the author's rating.
- The answer scorer used 10 fixed questions on three repositories in vector mode and `qwen2.5-coder:3b`.
- `results/score_answers_2026-12-24_baseline.json` records an average auto score of 6.9 and a source-hit rate of 0.4.
- `results/score_answers_2026-12-24.json` records an average auto score of 7.5 and a source-hit rate of 0.5.
- A later 7.9 score and 0.6 source-hit rate are mentioned in development notes but are not confirmed by a separate saved result file.

The auto score is computed for each question from five points:

- 4 points when the cited chunks contain the expected file and text;
- 2 points for no noisy citations, or 1 for one noisy citation;
- 2 points for no missing-citation warning, or 1 for one warning;
- 1 point if the answer does not leak snippet text;
- 1 point if the answer status is supported or partially supported.

The maximum score is 10.

The saved and rerun retrieval comparisons differ. The saved file before rerunning showed vector 8/10, hybrid 7/10, and hybrid+rerank 6/10. A fresh rerun produced vector 7/10, hybrid 7/10, and hybrid+rerank 6/10. The rerun summary is:

| Mode | Hits / 10 |
|---|---:|
| Vector | 7 |
| Hybrid | 7 |
| Hybrid + rerank | 6 |

The rerun used 10 questions and looked for the expected file and exact source text in the top 8 results.

Weak areas include redirect and other function-specific questions, configuration-file questions, and small local models choosing the wrong chunk.

## Known limitations

- Answers can be wrong.
- A `supported` status does not prove that the answer is factually correct.
- Graph expansion is not implemented in the answer pipeline.
- Graph retrieval mode is a backward-compatible alias, not graph expansion.
- Only public GitHub repositories are accepted by the API.
- AST chunking is implemented only for Python, JavaScript, and TypeScript.
- Other file types use fixed chunks.
- Evaluation covered only four repositories.
- The 7b answer model can time out on slow GPUs. The timeout is 180 seconds.
- Ollama must be running.
- The first request can be slow while models load.
- Some configuration-file and one-function questions can miss their source chunk.

## Future work

Possible improvements, not completed features, are:

- Private repository support and authentication.
- Graph expansion and call-graph-aware retrieval.
- Better chunking and reranking for configuration and documentation files.
- Larger and more representative answer-quality tests.
- Automated support scoring in the normal answer path.
- More language-specific AST chunkers.
- Faster local model and reranker loading.

## Problems faced and how we solved them

### Problem 1: Good answers were reported as "not enough information"

**What we saw:** The model answered, but project validation said "missing answer or citations".

**What we first assumed:** The model or prompt was too strict.

**What we actually found:** A debug trace showed a valid answer. The parser only understood one plain-text format, while the model returned `General background` and `In this repository` sections.

**How we fixed it:** `src/generation/prompt.py` and `src/generation/validate.py` now accept both formats. Rejection output contains the specific reason.

**Lesson:** Inspect raw model output and traces before changing the model.

### Problem 2: One missing citation rejected the whole answer

**What we saw:** A single missing marker replaced a usable answer.

**What we first assumed:** The answer should be rejected for any citation problem.

**What we actually found:** Most failures were warnings, not fatal malformed output.

**How we fixed it:** Missing markers now create warnings and `partially_supported`. Empty answers and invalid citation numbers remain rejected.

**Lesson:** Separate usable answers from fatal parser failures.

### Problem 3: The editor-sync library was wrong

**What we saw:** The answer named Socket.IO instead of Yjs.

**What we first assumed:** The model misread the question or answer.

**What we actually found:** Retrieval missed imports in `Editor.jsx` because it started near line 51.

**How we fixed it:** `INCLUDE_FILE_HEADER_CHUNK=true` adds the top-of-file chunk when any chunk from that file is retrieved.

**Lesson:** The answer may be wrong because the context omitted important setup code.

### Problem 4: The model invented file names and line numbers

**What we saw:** Citations could not be matched reliably to source.

**What we first assumed:** Better prompt wording would make the model cite exact locations.

**What we actually found:** The model should not generate filesystem locations.

**How we fixed it:** It now writes only snippet numbers. Project code maps `[n]` to the retrieved chunk file and line range.

**Lesson:** Keep deterministic location mapping outside the language model.

### Problem 5: The model sometimes omitted citation markers

**What we saw:** Valid claims appeared without `[n]`.

**What we first assumed:** Another prompt was enough.

**What we actually found:** Small models can omit markers or format them inconsistently.

**How we fixed it:** `src/generation/prompt.py` attaches a citation when an identifier in a sentence is found in a retrieved chunk. The citation is marked `auto_attached` and the status becomes `partially_supported`.

**Lesson:** Add deterministic fallback, but report that it is a fallback.

### Problem 6: Answers changed across runs

**What we saw:** The same question could produce different text.

**What we first assumed:** Retrieval was nondeterministic.

**What we actually found:** Generation temperature and seed were not fixed.

**How we fixed it:** `GENERATION_TEMPERATURE=0.0` and `GENERATION_SEED=42`.

**Lesson:** Record both settings in the debug trace.

### Problem 7: Supported status was too easy

**What we saw:** Socket.IO and `socket.io` were treated as an invented name.

**What we first assumed:** Exact string matching was sufficient.

**What we actually found:** Case, punctuation, and duplicate citations created false warnings.

**How we fixed it:** Name checks are case-insensitive and punctuation-tolerant. Remaining warnings prevent `supported`, and duplicate citation numbers are removed.

**Lesson:** A status check is useful but not proof.

### Problem 8: Four old tests failed

**What we saw:** One config default test, one evaluation fake, and two API tests failed.

**What we first assumed:** Production behavior or one test helper was broken.

**What we actually found:** The failures were stale tests and environment dependence.

**How we fixed it:** Tests now use current defaults and fakes accept the new argument. API tests isolate `DEBUG_TRACE`.

**Lesson:** Run with environment variables removed and keep tests independent.

### Problem 9: Large work remained uncommitted

**What we saw:** Multiple fixes had accumulated in the worktree.

**What we first assumed:** It was safe to keep working until the branch felt complete.

**What we actually found:** The repository was harder to track and roll back.

**How we fixed it:** A checkpoint branch was created, its changes were fast-forward merged to `main`, and the branch was pushed.

**Lesson:** Create checkpoints around substantial work.

### Problem 10: A backend restarted during requests indexing

**What we saw:** Indexing psf/requests restarted uvicorn in the middle of the job.

**What we first assumed:** Ollama or the indexer stopped the server.

**What we actually found:** Uvicorn watched the whole repository. New files under `data/source/` triggered reload, and jobs were stored only in memory.

**How we fixed it:** `start.ps1` uses `--reload-dir src`.

**Lesson:** Restart watches must exclude runtime data directories.

### Problem 11: The requests index looked complete but was incomplete

**What we saw:** It had 90 chunks and no `src/requests/sessions.py`.

**What we first assumed:** ChromaDB and normal retrieval had excluded the file.

**What we actually found:** Indexing stopped after a native chunker crash, but a non-empty collection was treated as complete.

**How we fixed it:** The completion marker is written only after chunks and BM25 are saved. Incomplete indexes are deleted and rebuilt. `scripts/delete_index.py` and `scripts/inspect_index.py` were added.

The crash did not reproduce with `.venv` and Tree-sitter 0.25.2. It was reported from another Python with Tree-sitter 0.26.0 outside the declared range. Git history and tests verify the marker and rebuild implementation.

**Lesson:** A non-empty store is not a complete index.

### Problem 12: Old servers answered from system Python

**What we saw:** Questions appeared to ignore code changes.

**What we first assumed:** The API or model cache was stale.

**What we actually found:** Duplicate servers were running system Python and held port 8000.

**How we fixed it:** `start.ps1` and `stop.ps1` stop project processes, check ports, and use `.\.venv\Scripts\python.exe`.

**Lesson:** Verify the process and interpreter serving the API.

### Problem 13: The UI retrieval selector did not change answers

**What we saw:** The UI sent a mode, but answers stayed vector-like.

**What we first assumed:** Retrieval behavior changed in `answer()`.

**What we actually found:** `answer()` ignored the flags and ran a plain top-5 vector query. The debug script used `RetrievalPipeline`, so it showed a working path that the app did not use.

**How we fixed it:** `answer()` now constructs `RetrievalPipeline` with the selected flags and settings.

**Lesson:** Test the live API path, not only a debugging script.

### Problem 14: A needed redirect function missed reranking

**What we saw:** `resolve_redirects` never reached the reranker.

**What we first assumed:** Reranking itself was the problem.

**What we actually found:** The rank fusion stage cut off the chunk at rank 32 while the rerank pool was 30.

**How we fixed it:** Weighted rank fusion uses vector weight 1.0 and BM25 weight 0.4. The rerank pool was raised to 40. A later live trace showed the chunk at vector rank 26 and reranked rank 25.

**Lesson:** The stage boundaries can discard a useful result before the final stage.

### Problem 15: Larger chunks made retrieval worse

**What we saw:** A 122-line, 1,232-token merged chunk was ranked poorly.

**What we first assumed:** More context around a function would help.

**What we actually found:** The reranker read at most 512 tokens and could miss details near the end.

**How we fixed it:** AST chunks are limited to 45 lines and 400 estimated tokens. Docstrings and signatures are split when needed. File-level chunking errors fall back to fixed windows.

**Lesson:** Chunk size must fit the model and retrieval stage.

### Problem 16: Context filtering removed useful chunks

**What we saw:** A 2-line rank-2 chunk disappeared, and a containment rule removed useful context.

**What we first assumed:** Short chunks and broad overlap removal were safe.

**What we actually found:** Top-ranked and partially overlapping chunks can still be useful.

**How we fixed it:** The short-chunk filter never drops a top-3 chunk. Overlap removal drops a chunk only when it lies entirely inside another chunk.

**Lesson:** Prefer containment over line overlap.

### Problem 17: Hybrid reranking was not the best mode

**What we saw:** The hybrid rerank mode was slower and did not win a 10-question comparison.

**What we first assumed:** Hybrid plus rerank would beat vector search.

**What we actually found:** A rerun found vector 7/10, hybrid 7/10, and hybrid plus rerank 6/10. The previous saved report had vector 8/10 and differs from the rerun.

**How we fixed it:** Vector remains the default. Hybrid and hybrid plus rerank remain available.

**Lesson:** Compare modes on a fixed question set and keep the baseline.

### Problem 18: The question router misclassified greetings and project questions

**What we saw:** Greetings and off-topic questions looked like code questions. `What is <repo>?` was not recognized consistently.

**What we first assumed:** One distance threshold could separate off-topic and repository questions.

**What we actually found:** The distance ranges overlap and differ by repository.

**How we fixed it:** The router now checks code-like tokens, repository words, chit-chat patterns, and only then vector distance. Project-overview patterns were expanded and the overview parser accepts prose.

**What the rerun found:** The tuner reported 28/30 routes correct for each completed repository group. It encountered a corrupt index collection on a later group and stopped.

**Lesson:** Use guards before an embedding threshold.

### Problem 19: JavaScript and TypeScript lacked AST chunking

**What we saw:** Their files were chunked only as fixed 60-line windows.

**What we first assumed:** AST support for JavaScript and TypeScript already existed.

**What we actually found:** Only Python had the first AST implementation.

**How we fixed it:** Tree-sitter chunkers now handle `.js`, `.jsx`, `.mjs`, `.cjs`, `.ts`, and `.tsx`. Top-level statement grouping prevents one chunk per statement.

**Lesson:** Verify the index implementation for every claimed language.

### Problem 20: Indexing could not connect to Ollama

**What we saw:** `Could not connect to Ollama (WinError 10061)`.

**What we first assumed:** The embedding code or index format was broken.

**What we actually found:** Ollama was not running.

**How we fixed it:** Start Ollama before indexing and asking questions.

**Lesson:** Check the local service before inspecting application code.

### Problem 21: Answer-quality scores and timeouts

**What we saw:** The first saved baseline used `qwen2.5-coder:7b`, but a later 7b run timed out.

**What we first assumed:** The 7b model would be practical for all runs.

**What we actually found:** The 7b model timed out in one run at 180 seconds, so scorer runs used the 3b model.

**How we fixed it:** The fixed answer scorer uses `qwen2.5-coder:3b`, vector mode, temperature 0, and the 10-question set.

**Verified results:**

- Baseline: average auto score 6.9, source-hit rate 0.4.
- First fix set: average auto score 7.5, source-hit rate 0.5.
- A later 7.9 score and 0.6 source-hit rate were not backed by a saved result file and are unverified.

**Lesson:** Keep the model and timeout consistent in comparative runs.

### Why we got stuck in loops

- We changed one thing and re-asked one question instead of measuring several questions.
- The app answered from an old backend started with a different Python, so code changes appeared to have no effect.
- The debug script and application used different retrieval code.
- A trace from hours earlier was mistaken for the latest run.
- We tuned the redirect question too long instead of building a question set.

### Where we were overconfident

- We assumed the model or prompt was the cause when project validation was replacing the answer.
- We assumed a test file caused a chunker crash when the wrong Python and Tree-sitter version were the cause.
- We assumed retrieval modes worked in the app because they worked in a script.
- We assumed larger chunks would improve retrieval.
- We assumed hybrid plus rerank would beat vector search.
- We assumed graph expansion existed.
- We treated `supported` as proof of correctness.
- We assumed AST chunking covered every code file.
- We put claims in documents before verifying them.
