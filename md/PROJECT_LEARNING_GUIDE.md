# Codebase Q&A: Learning and Interview Guide


This is a personal study guide to the implementation currently in this
repository. It is intentionally more candid than a product brochure: the
presence of a module does not mean that the live application calls it.

## How to read implementation status

- **Live path** means the Streamlit/API path currently reaches it.
- **Implemented separately** means code exists and can be called or evaluated,
  but it is not part of live Q&A.
- **Partial / not wired** means there is a component or UI option, but the
  complete feature does not currently run end to end.
- **Evaluation / helper only** means it supports experiments or standalone
  checks, not normal Q&A.

The code establishes what is implemented, not why the original author chose
each option. The “why it fits” explanations below are engineering reasoning
you can use to defend a decision; they should not be presented as a recorded
historical rationale.

## 1. RAG fundamentals

### What is RAG?

**Retrieval-Augmented Generation (RAG)** is a way to answer a question by first
finding relevant information in an external collection, then giving that
information to a language model as context for its response.

- **What:** A retrieval step plus a generation step.
- **Why:** The model's trained knowledge may not include a private, new, or
  repository-specific codebase. RAG can supply current source snippets without
  retraining the model.
- **How:** Convert source material into searchable units, retrieve a few
  relevant units for a question, and add those units to the prompt.
- **This project:** Code chunks are embedded and stored in ChromaDB. A question
  is embedded and matched against the stored chunks; the selected source is
  placed in a prompt sent to Ollama.
- **Alternatives and trade-offs:** A model could receive the whole repository,
  but context windows are finite and irrelevant files add noise. Fine-tuning
  can change model behavior, but it does not automatically make every current
  line of an arbitrary repository available at question time.

### Retrieval and generation are different jobs

1. **Retrieval** proposes evidence that may answer the question. It ranks
   chunks; it does not write the final explanation.
2. **Generation** reads the question and retrieved context, then writes an
   answer. It can still misunderstand or invent details.

Good generation cannot recover evidence the retriever failed to find. Good
retrieval cannot guarantee that the model will interpret the evidence
correctly. Debug these two stages separately.

### Embeddings, vectors, and semantic search

- **What:** An embedding model maps text into a list of numbers (a vector).
  Texts with related meaning are often placed near one another in this vector
  space.
- **Why:** A question such as “where is the login check?” can be related to code
  that uses `authenticate`, even if the exact word “login” is absent.
- **How:** The project calls Ollama's `/api/embed` endpoint with
  `nomic-embed-text`. During indexing it embeds each chunk; at question time it
  embeds the question. ChromaDB searches by cosine distance.
- **This project:** `build_embedding_text` adds file path and symbol details
  before embedding a chunk, so the vector input contains some code identity as
  well as the code text.
- **Alternatives and trade-offs:** Lexical search is simpler and exact for
  identifiers, but cannot bridge synonyms as effectively. Embedding search can
  find related concepts, but can miss exact names or rank a broad conceptual
  match above a precise symbol.

A vector is not a summary, a code parser, or a truth score. A close vector means
“similar according to this embedding model,” not “this chunk answers the
question.”

### Vector databases

- **What:** A vector database stores vectors together with records and supports
  nearest-neighbor queries.
- **Why:** The app needs to persist vectors and return their associated source
  text and metadata.
- **How here:** `VectorStore` uses ChromaDB's persistent client. It stores a
  chunk ID, embedding, document text, and metadata such as file path and line
  range. Collections are separated by repository, commit, chunker, and
  embedding model.
- **Trade-off:** A persistent local store is convenient for a local prototype;
  it does not by itself provide distributed scaling, multi-user access
  controls, or a complete lifecycle-management service.

### BM25 and keyword search

- **What:** BM25 is a lexical ranking method based on query/document term
  overlap and term importance.
- **Why:** Code questions often contain exact function names, filenames,
  constants, and error strings. These are valuable lexical clues.
- **How here:** `tokenize_code` lowercases tokens and splits camel-case
  boundaries and punctuation. `BM25Index` indexes chunk text, symbol name, and
  file path, saving token lists and chunk IDs to a JSON file.
- **Trade-off:** BM25 is interpretable and useful for exact matches, but a
  paraphrase with different words can score poorly. It has no understanding of
  meaning by itself.

The indexing flow builds BM25 alongside ChromaDB, but **the live `/ask` path
does not query BM25**. The separate `RetrievalPipeline` and evaluation runner
can use it.

### Semantic search versus keyword search

| Question/repository situation | Vector / semantic search | BM25 / keyword search |
|---|---|---|
| Paraphrase or related concept | Often helpful | May miss if terms differ |
| Exact function name or path | Can retrieve nearby but not exact results | Often strong |
| Unusual identifier | May blur it with related concepts | Exact token match can be decisive |
| Main limitation | Similarity is not proof of relevance | Vocabulary mismatch |

Using both can be complementary, but it only helps if the live query path
actually invokes both and combines their results.

### Hallucinations and grounding

- **What:** A hallucination is a plausible-sounding generated statement that is
  unsupported or false.
- **Why it happens:** Models predict likely text. They can overgeneralize,
  misread incomplete snippets, or follow misleading text from a repository.
- **How RAG helps:** It provides evidence and asks the model to stay within it.
  It reduces reliance on model memory but does not eliminate mistakes.
- **This project:** The prompt asks for repository claims to cite numbered
  snippets. A parser checks marker numbers and some repository mentions.
- **Important limit:** A structurally accepted citation does not prove that the
  cited lines entail the sentence. The live API does not run the stronger
  file/range/context validator or the separate claim-support checker.

### RAG versus fine-tuning

| | RAG | Fine-tuning |
|---|---|---|
| Main purpose | Supply relevant external facts at question time | Adjust model behavior or learned patterns |
| Updating repository knowledge | Re-index changed source | Usually requires another training/update process |
| Source locations | Naturally available as retrieved metadata | Not inherently tied to exact source lines |
| Cost/complexity | Build retrieval, indexing, and prompt flow | Prepare training data and run a training workflow |
| Project relevance | Fits repository-specific code questions | Not implemented in this project |

Fine-tuning is not a substitute for a fresh searchable source collection. RAG
is a natural fit when answers must refer to the current repository and return
locations.

## 2. What this project does

Codebase Q&A is a local-first prototype for asking questions about a public
GitHub repository. It clones repository source, indexes supported text files,
retrieves relevant chunks for a question, and asks a local Ollama model to
explain them with source citations.

### Problem and use cases

**Problem:** A developer may know what they want to understand but not know
which files or symbols contain the answer. Reading a large repository
manually, or relying on a model without supplying the code, can be slow or
produce unsupported guesses.

**Useful use cases:**

- Find which module or function implements a behavior.
- Ask how a repository's components interact, when the relevant snippets are
  retrieved.
- Locate configuration defaults or a specific source pattern.
- Identify when the indexed evidence does not show a requested feature.

It does not execute code, prove runtime behavior, index private repositories
through an authenticated flow, or guarantee a correct answer.

### Interview explanations

**30 seconds**

> I built a local-first codebase Q&A prototype. It clones a public GitHub
> repository, filters and chunks source files, embeds the chunks with Ollama,
> and stores them in ChromaDB. For a question, it retrieves vector-similar
> chunks, puts them into a constrained prompt for a local chat model, and maps
> accepted citation markers back to file and line metadata. BM25, hybrid
> retrieval, reranking, and graph helpers exist, but the current live Q&A path
> is primarily vector retrieval.

**1 minute**

> The project addresses the gap between a general language model and a
> repository it has not necessarily seen. Indexing starts with a validated
> public GitHub URL, performs a bounded shallow clone, filters unsafe or
> irrelevant files, and chunks Python by Tree-sitter structure when parsing
> succeeds; other files use fixed line windows. Ollama generates embeddings,
> and ChromaDB stores vectors, text, and source metadata. At question time the
> app embeds the question, searches the matching repository/commit collection,
> deduplicates overlapping chunks, adds uncovered file-header context when
> configured, builds a citation-constrained prompt, and calls Ollama chat.
> Parsing checks citation structure, but it cannot prove the answer is
> semantically correct. I also implemented BM25, reciprocal-rank fusion,
> reranking, graph extraction, and retrieval evaluation as separate components;
> they are not all wired into the live answer path.

**2 minutes**

> This is a local-first retrieval-augmented generation application for
> repository questions. Its two major workflows are indexing and answering.
> During indexing, the FastAPI endpoint accepts a public HTTPS GitHub URL and
> schedules a background job. The ingestion layer restricts URL shape and Git
> protocols, clones into a temporary directory with a timeout and size limit,
> then discovers supported UTF-8 files while excluding configured generated,
> secret-named, ignored, binary, oversized, and symlinked paths. In AST mode,
> Python files are split around syntax-aware definitions and class sections;
> parse failures and non-Python files fall back to fixed line windows. Chunks
> carry stable IDs and file/line/symbol metadata. The indexer embeds metadata-
> enriched chunk text through Ollama's embedding API and upserts vectors and
> records into a persistent ChromaDB collection. It also writes a separate
> BM25 JSON index and only marks the Chroma collection complete after the
> indexing work finishes.
>
> When a question arrives, the live API resolves a server-issued repository ID
> to its repository and commit. The answer function embeds the question and
> queries that commit's Chroma collection. It optionally applies the
> threshold-enabled cross-encoder reranker, removes overlapping chunks, adds
> uncovered header lines, and applies an approximate context word budget.
> `build_prompt` labels snippets and repository context as untrusted, asks for
> two answer sections, and requires inline citation markers on repository
> claims. Ollama generates the response; a parser checks marker bounds and
> warns about some missing citations or unmatched file/symbol mentions; the
> API maps citations to the retrieved chunks and the UI displays source text.
> The key engineering caveat is that citation syntax is not proof of semantic
> support. BM25/hybrid retrieval and graph expansion are implemented separately
> and do not currently run in the ordinary `/ask` flow.

## 3. Architecture

### System architecture

```mermaid
flowchart LR
    User["Developer"] --> UI["Streamlit UI<br/>src/app/ui.py"]
    UI -->|"HTTP /index, /status, /ask"| API["FastAPI<br/>src/app/api.py"]
    API --> Index["index_repo"]
    Index --> Clone["Validate + shallow clone<br/>GitHub HTTPS"]
    Clone --> Discover["discover_files<br/>filter supported files"]
    Discover --> Chunk["Python AST chunks<br/>other files: fixed windows"]
    Chunk --> EmbedIndex["Ollama /api/embed"]
    EmbedIndex --> Chroma["Persistent ChromaDB<br/>vectors + text + metadata"]
    Chunk --> BM25["BM25 JSON index"]
    API --> Answer["generation.answer.answer"]
    Answer --> EmbedQuery["Ollama /api/embed"]
    EmbedQuery --> Chroma
    Chroma --> Context["deduplicate + headers + word budget"]
    Context --> Prompt["Prompt with numbered snippets"]
    Prompt --> Chat["Ollama /api/chat"]
    Chat --> Parse["Parse citations and warnings"]
    Parse --> API
    API --> UI

    BM25 -. "separate retrieval pipeline / evaluation" .-> Hybrid["BM25 + RRF fusion"]
    Chroma -. "separate retrieval pipeline / evaluation" .-> Hybrid
    Hybrid -.-> Rerank["Optional CrossEncoder"]
    Graph["Graph builder / expansion helper"] -. "not connected to /ask" .-> Hybrid
```

### Indexing pipeline

```mermaid
flowchart TD
    Start["Public GitHub URL or opt-in local CLI path"] --> Validate["Validate source and commit"]
    Validate --> Clone["Temporary shallow clone (API)"]
    Clone --> Discover["Walk repository; apply ignore, type, size, and safety filters"]
    Discover --> Read["Read each discovered file as UTF-8"]
    Read --> Choice{"chunker"}
    Choice -->|"ast"| Python{"Python .py?"}
    Python -->|"yes"| Parse["Tree-sitter Python parse"]
    Parse -->|"valid"| AST["AST spans + symbol metadata"]
    Parse -->|"invalid"| Fixed["Fixed 60-line windows / 10-line overlap"]
    Python -->|"no"| Fixed
    Choice -->|"fixed"| Fixed
    AST --> EmbedText["Add file/symbol header to embedding input"]
    Fixed --> EmbedText
    EmbedText --> Embed["Ollama /api/embed in batches"]
    Embed --> Store["ChromaDB upsert"]
    AST --> BM["Build BM25 JSON from exact indexed chunks"]
    Fixed --> BM
    Store --> Complete["Mark index complete"]
    BM --> Complete
    Complete --> Cleanup["Remove temporary clone"]
```

### Live question pipeline

```mermaid
sequenceDiagram
    participant U as Streamlit user
    participant A as FastAPI /ask
    participant G as generation.answer
    participant O as Ollama
    participant C as ChromaDB
    U->>A: repo_id + question + optional retrieval-mode header
    A->>A: Resolve repo_id to repository, commit, chunker
    A->>G: answer(question, repository, commit, flags)
    G->>O: POST /api/embed(question)
    O-->>G: Query vector
    G->>C: Query matching repository/commit/chunker collection
    C-->>G: Ranked chunks + metadata
    G->>G: Optional configured rerank; deduplicate; add headers; fit context
    G->>O: POST /api/chat(prompt with numbered snippets)
    O-->>G: Plain-text response
    G->>G: Parse markers, attach some citations, set status/warnings
    G-->>A: Parsed answer + retrieved chunks
    A->>A: Map cited chunk IDs to safe relative display paths
    A-->>U: Answer, status, citations, snippets, timings
```

**Key flow caveat:** The API validates the `X-Retrieval-Mode` value and passes
flags to `answer`, but `answer` does not use its `vector`, `bm25`, `hybrid`,
`rerank`, or `graph_expansion` arguments to choose a retrieval pipeline. It
always embeds the question and queries ChromaDB. A positive
`RERANKER_SCORE_THRESHOLD` independently enables reranking in this function;
the default is zero, so it is off by default. `RetrievalPipeline` supports
vector/BM25/RRF/reranking separately. Its graph flag currently logs a stage
without expanding results. `retrieval.graph_expand.expand` is a separate
helper.

## 4. End-to-end execution flow

### Repository ingestion and indexing

1. **Request and repository identity**
   - The API validates the URL through `_repository_url`: it accepts the
     `https://github.com/<owner>/<repo>[.git]` shape, without credentials,
     port, query, or fragment.
   - `POST /index` returns a UUID job ID and schedules `_run_index`.
   - Job and repository state are ordinary in-memory dictionaries protected
     by a lock. A process restart loses this state.

2. **Bounded Git operation**
   - `clone_repo` uses a temporary directory under the configured source
     directory. The API path does not accept a local filesystem path.
   - Git is launched with `shell=False`, HTTPS protocol restrictions,
     redirects disabled, depth 1, blob filtering, and no submodules.
   - A requested commit must be a 40-character hexadecimal SHA. Clone/fetch
     time and resulting clone size are bounded by settings (defaults: 120
     seconds and 200 MiB). Size is checked after cloning.

3. **File discovery and filtering**
   - `discover_files` walks without following symlinks and uses `.gitignore`
     patterns through `pathspec`.
   - It recognizes the extensions in `ingestion/languages.py`; recognition
     does not mean that the file has a language-specific parser.
   - It skips known generated/lock files, a set of secret-like names, selected
     build/vendor/dependency directories, unsupported types, NUL-containing
     files, invalid UTF-8, and files over 500 KiB. It raises if more than
     5,000 indexable files are found.
   - These are useful guardrails, not a general secret scanner. A credential
     embedded in a normal source file can still be indexed.

4. **Read and chunk**
   - Each discovered path is read as UTF-8. Read/encoding errors are logged
     and counted as skipped rather than aborting the whole repository.
   - With the default `chunker="ast"`, `.py` files go through Tree-sitter
     Python parsing. Top-level functions, class headers, methods, nested
     class definitions, and intervening module/class sections become spans.
     Metadata can include symbol name/type, parent class, and docstring.
   - A Python parse error, empty Python file, or unusable AST falls back to
     fixed chunking.
   - Other languages and documents use `chunk_fixed`: 60 lines per chunk with
     10-line overlap by default. The `CHUNK_SIZE=800` and
     `CHUNK_OVERLAP=120` settings are loaded and validated, but the current
     chunkers do not read them.
   - AST chunks are further split when the approximate size exceeds 512
     tokens, estimated as characters divided by four. This is a heuristic,
     not the Ollama model's actual tokenizer.

5. **Metadata and embedding input**
   - `Chunk` carries stable ID, path, inclusive 1-based line range, text, and
     optional language/chunker/symbol/class/docstring/context fields.
   - `build_embedding_text` prefixes the text with file path, parent class,
     symbol name, and symbol type. This adds useful identity cues to the
     vector representation.
   - `Embedder.embed` sends batches (default size 32) to Ollama's
     `/api/embed`, retries failed requests, checks returned vector count and
     dimensions, and remembers the dimension observed by that embedder.

6. **Persistence and completion**
   - `VectorStore` stores the original chunk text, vector, ID, and non-null
     metadata in ChromaDB. Chroma is configured with cosine distance.
   - A collection name incorporates repository, commit, chunker, and embedding
     model identity. Its metadata also records the vector dimension and an
     `indexed` completion marker.
   - `BM25Index.build` indexes the same successfully stored chunks into a
     separate JSON file under the index directory.
   - The vector collection is marked indexed after the BM25 file is written.
     An existing collection is considered complete only when both the marker
     and BM25 file exist.
   - Cloned source is removed in a `finally` block. Persistent indexes remain.

### Question answering

1. **API selection:** `/ask` validates the UUID-shaped repository ID and
   question, resolves the server-held repository/commit/chunker, then calls
   `generation.answer.answer`.
2. **Question embedding:** `Embedder` sends the question to the same configured
   embedding model and local Ollama `/api/embed` endpoint.
3. **Vector retrieval:** With a known commit, `answer` constructs the
   corresponding `VectorStore` and calls `query(vector, k)`. The default `k`
   is 5. Without a commit (for example, the CLI `ask` command), it searches
   collections for that repository and embedding model across commits.
4. **Optional live reranking:** The `answer` function reranks only if
   `RERANKER_SCORE_THRESHOLD > 0`. In that case it scores the vector results
   with `Reranker.rerank_with_scores`; if the highest score is below threshold,
   it returns a “not enough evidence” response. This is separate from the
   `rerank` argument, which the function currently ignores.
5. **Context preparation:** Overlapping ranges in the same file are removed,
   retaining higher-ranked chunks. If `INCLUDE_FILE_HEADER_CHUNK=true`, the
   earliest stored chunk for each code file is used to add header lines not
   already covered by retrieved ranges. `_fit_context_token_budget` then
   limits context to 4,096 whitespace-separated words; it is not a model-token
   count and skips a chunk that would exceed the limit.
6. **Prompt construction:** `build_prompt` asks for two sections:
   `General background` and `In this repository`. It numbers snippets, asks
   for citations on repository sentences, and marks the repository text as
   untrusted data rather than instructions.
7. **Generation:** `_ollama_chat_request` calls local Ollama
   `http://127.0.0.1:11434/api/chat` with the configured chat model, no
   streaming, configured temperature (default 0), and seed (default 42).
8. **Parsing and citations:** `parse_response_or_fallback` rejects malformed
   marker numbers, finds citation markers and maps them to retrieved chunk
   IDs, tries to auto-attach a citation when an uncited sentence names a
   matching identifier/path, and warns about some unmatched names. It does
   not entailment-check every statement.
9. **API/UI response:** The API maps cited chunk IDs back to retrieved chunk
   metadata and displays source text and line ranges. The UI shows cited
   chunks, other retrieved chunks, status, and warnings.

## 5. Technical components: purpose, fit, and trade-offs

### Python and project configuration

- **What / role:** Python 3.11–3.13 is the application language. `config.py`
  loads `.env` values and lets process environment variables override them;
  relative data directories are resolved beneath the project root.
- **Current defaults in `config.py`:** `nomic-embed-text` for embeddings,
  `qwen2.5-coder:7b` for generation, 800/120 for chunk-size settings, 120
  seconds for clone timeout, 200 MiB clone limit, and zero reranker threshold.
- **Important mismatch:** `.env.example` sets older values,
  `sentence-transformers/all-MiniLM-L6-v2` and `google/flan-t5-small`. If
  copied to `.env`, those values override the code defaults. Verify the models
  actually selected in your environment; do not casually quote defaults from
  the old guide or README.
- **Trade-off:** Environment-based configuration makes local experiments
  easier, but stale example values can silently change which model is used.

### Ollama

- **What:** A local model runtime exposing HTTP endpoints.
- **Role:** `/api/embed` serves embeddings; `/api/chat` serves answer
  generation. The app code calls loopback `127.0.0.1:11434`.
- **Why it fits:** The application can run its main embedding and chat
  requests against a local service rather than a hosted model API.
- **Trade-offs:** Local inference depends on installed models, available
  memory/compute, and Ollama being available. “Local-first” is not a guarantee
  that every operation is offline: the optional CrossEncoder may need a model
  download on first use, and repository cloning uses GitHub over HTTPS.
- **Actual model distinction:** An embedding model represents text as vectors;
  a chat model generates answer text. The application defaults are configured
  separately. `scripts/check_ollama.py` has its own diagnostic defaults, which
  are not the application settings.

### Tree-sitter

- **What:** A parser technology that produces syntax trees for source code.
- **Role:** `chunking.ast_chunker` uses Tree-sitter Python for Python chunk
  boundaries. Graph extraction has parsers for Python and JavaScript/
  TypeScript.
- **Why it fits:** Syntax boundaries can keep a function or class section
  together more naturally than arbitrary character slicing.
- **Trade-offs:** Parsing support is language/grammar-specific, syntax errors
  can trigger fallback/skip behavior, and AST-aware chunking is not universal
  across all discovered languages.

### ChromaDB

- **What / role:** Persistent vector storage and cosine-distance search for
  chunk documents and metadata.
- **Why it fits:** It combines a local persistent client with vector querying
  and record metadata.
- **Alternative — FAISS:** FAISS is a vector similarity search library, not a
  full metadata/document database. A FAISS design would typically require the
  application to manage IDs, source metadata, persistence, and record
  lifecycle separately. It can be a good fit when fine-grained index control
  or performance is the priority.
- **Trade-off:** Chroma makes this prototype's persistence and metadata flow
  straightforward; the application still owns repository identity, lifecycle,
  dimension compatibility, and data cleanup.

### rank-bm25 and reciprocal-rank fusion

- **What / role:** `rank_bm25` computes lexical rankings; `rrf` combines ranked
  lists in `retrieval/hybrid.py`.
- **Why they fit:** BM25 can match exact code vocabulary, while vector search
  handles semantic similarity. Reciprocal-rank fusion avoids directly adding
  incomparable raw BM25 and vector scores.
- **How fusion works:** For a candidate at one-based rank `r`, RRF contributes
  `weight / (60 + r)` per ranking by default. A chunk appearing in both lists
  gets contributions from both. The retrieval pipeline's default weights are
  vector `1.0` and BM25 `0.4`.
- **Trade-off:** RRF combines ranks, not calibrated relevance scores. It is a
  real separate retrieval capability, but not used by the live `answer`
  function.

### Sentence-Transformers CrossEncoder

- **What / role:** `Reranker` uses a CPU CrossEncoder to score each
  question/chunk pair and reorder candidates. The default configured model
  name is `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Why it fits:** It can use query and candidate text together for a more
  focused second-stage score than a fast first-stage vector lookup.
- **Trade-offs:** It must score pairs individually, making it more expensive
  than a precomputed vector lookup; only a small candidate pool should be
  reranked. Model loading is cached by model name. Documentation paths receive
  a fixed 0.3 score penalty in this implementation.
- **Status:** Available in the separate `RetrievalPipeline`. In live Q&A it
  runs only when `RERANKER_SCORE_THRESHOLD` is positive, independent of the UI
  rerank flag.

### NetworkX and code graph extraction

- **What / role:** NetworkX represents nodes and relationships. `graph.build`
  creates file, function, class, and route nodes and relationships such as
  imports, definitions, calls, and route handlers.
- **Why it can help:** Vector search may retrieve one function but miss its
  caller, imported module, or route. Graph traversal can bring related code
  into context.
- **Trade-offs:** Static extraction cannot reliably resolve dynamic dispatch,
  reflection, generated code, or runtime-dependent imports. Graph quality is
  limited by parser coverage and resolution logic.
- **Status:** The graph builder and graph expansion helper exist. The CLI
  `graph-stats` command builds a graph from discovered Python files and prints
  node/edge counts. Normal indexing does not build/persist a graph;
  `RetrievalPipeline`'s graph flag only logs a stage; graph expansion is not
  called by `/ask`.

### FastAPI, Pydantic, and Streamlit

- **FastAPI:** Defines `/index`, `/status/{job_id}`, and `/ask`. It exposes
  request/response behavior and schedules indexing with a background task.
- **Pydantic:** Validates request fields and rejects unexpected payload
  fields. `AskRequest` requires a UUID-shaped repository ID and a non-blank
  question of at most 4,000 characters.
- **Streamlit:** Provides a lightweight local web UI for repository input,
  indexing status, chat, citations, and retrieved snippets.
- **Why this combination fits:** It separates the Python service/API from a
  quick-to-build interactive UI.
- **Trade-offs:** The UI's mode selector currently offers choices whose flags
  are accepted but not applied by `answer`. API job/repository state is
  process-local, and no authentication layer is defined in `app/api.py`.

### Supporting libraries

| Technology | Actual role |
|---|---|
| `pathspec` | Applies `.gitignore`-style matching during file discovery. |
| `PyYAML` | Loads evaluation benchmark YAML; uses `yaml.safe_load`. |
| `psutil` | Records process memory around reranker model loading/use. |
| `pytest` | Test runner; test suite includes unit/API/evaluation coverage. |
| `ruff` | Linter configured by `pyproject.toml` and `Makefile`. |
| Python standard library | Git subprocess calls, HTTP requests, JSON, filesystem paths, temporary directories, validation helpers, and logging. |

## 6. Important comparisons

### AST-aware chunks versus fixed-size chunks

| | AST-aware | Fixed line windows |
|---|---|---|
| Boundary | Syntax spans such as Python functions/classes and gaps | Repeated windows of 60 lines with 10-line overlap |
| Benefit | Better chance a symbol and its body stay together | Works across many text formats and is simple |
| Failure mode | Parser errors or unsupported language mean fallback | Can split a function in the middle or include unrelated lines |
| In this project | Python AST chunking only in normal indexing's AST mode | Non-Python content, fallback, or explicit fixed mode |

AST is not automatically “better”: a very large function may still need
splitting, and arbitrary-language coverage would require more parser logic.

### Embedding model versus chat model

| Embedding model | Chat/generation model |
|---|---|
| Turns text into a vector | Produces the natural-language answer |
| Used at both indexing and question time | Used after retrieval and prompt construction |
| Project endpoint: Ollama `/api/embed` | Project endpoint: Ollama `/api/chat` |
| A changed model/vector size may require a separate index | A changed chat model does not itself change stored vectors |

They solve different tasks; a good chat model cannot compensate for poor
retrieval, and good embeddings do not generate explanations.

### Bi-encoder retrieval versus cross-encoder reranking

In a common bi-encoder design, query and documents are encoded separately;
stored document vectors allow fast nearest-neighbor search. A cross-encoder
reads the query and one candidate together and scores their relationship.
That makes a cross-encoder useful for reordering a small candidate set, but
too expensive to compare the question with every chunk in a large repository.

The project clearly separates precomputed chunk embeddings/vector lookup from
the query-chunk CrossEncoder reranker. The internal training architecture of
the configured embedding model is not established by this repository's code.

### ChromaDB versus FAISS

ChromaDB here persists chunk text, vector, and metadata and offers a
collection-oriented API. FAISS focuses on vector indexes and nearest-neighbor
operations; an application commonly pairs it with its own metadata store and
persistence scheme. Choosing between them depends on whether convenience and
record management or low-level search/index control is more important.

### RAG versus a whole-repository prompt

Whole-repository prompting is easy to imagine but grows beyond context limits,
adds irrelevant content, and is costly to repeat. RAG narrows context per
question and can attach file/line metadata. The trade-off is that an indexing
pipeline and retriever can omit the exact evidence needed.

## 7. Retrieval and answer evaluation

### What the current evaluation measures

`src/evaluation/run_eval.py` indexes repositories pinned to benchmark commits,
runs a configured `RetrievalPipeline`, and compares retrieved file paths and
line ranges with gold locations. It reports metrics at both file and chunk
level. It does **not** call the answer-generation flow to judge answer
correctness.

`src/evaluation/metrics.py` implements:

- **Recall@K:** fraction of gold files/ranges represented in the first `K`
  results. Chunk relevance is inclusive line-range overlap in the same file.
- **MRR (Mean Reciprocal Rank):** average reciprocal rank of the first
  relevant result. First relevant at rank 1 gives 1; rank 4 gives 0.25.
- **Hit rate@K:** whether at least one relevant result appears in the first
  `K` results.

The YAML benchmark schema pins a repository commit and describes question
types, gold files/ranges, and optional reference answers. Unanswerable cases
have no gold locations and are listed separately in the result.

### What to add for a stronger evaluation

Use a reviewed, commit-pinned set with representative lookup, multi-file,
conceptual, and unanswerable questions. Compare the same dataset and `K`
across vector, BM25, hybrid, and rerank configurations. Keep retrieval and
generation metrics separate.

| Measure | What it answers | How to evaluate |
|---|---|---|
| Recall@K | Did useful evidence appear in the shortlist? | Compare returned files/ranges against reviewed gold locations. |
| MRR | How early was the first useful result? | Average reciprocal rank over questions. |
| Hit rate@K | Did at least one useful result appear? | Count queries with a relevant result in top K. |
| Citation validity | Does the location exist and overlap indexed evidence? | Run `validate_citations` against the matching repository checkout and retrieved chunks. |
| Citation support / faithfulness | Does that evidence actually support the claim? | Human review or a carefully validated claim-support protocol; syntax checks alone are insufficient. |
| Answer quality | Is the response correct, complete, relevant, and appropriately uncertain? | Use a human-reviewed rubric and include unanswerable questions. |
| Latency | How long does each stage and full request take? | Record indexing, embedding, retrieval, rerank, generation, and end-to-end timings; report distributions such as median and tail latency. |

`validate_citations` checks file existence, line bounds, and overlap with a
retrieved chunk, but explicitly does not assess semantic support. It is a
standalone helper, not invoked by `/ask`. `generation.support.check_support`
is another standalone heuristic/LLM-assisted helper and is not part of live
Q&A.

Saved `results/ast_vector.json`, `results/ast_bm25.json`, and
`results/ast_hybrid.json` are historical retrieval-only artifacts. Treat them
as evidence that evaluation outputs were produced, not as current model
benchmarks or proof that answers are good. No answer-quality or latency
performance number should be claimed without a new measured experiment.

## 8. Security, reliability, and limitations

### Existing safeguards

- GitHub URL validation restricts the host and URL shape.
- Git uses `shell=False`, explicitly allowed HTTPS protocol, disabled
  redirects, shallow clone, and no submodules.
- Clone timeout and post-clone size are bounded; temporary clone cleanup runs
  on success and failure.
- Discovery does not follow symlinks, resolves paths beneath the repository,
  applies `.gitignore`, skips selected secret-like names and common generated
  directories, limits file sizes/count, and rejects invalid UTF-8/NUL content.
- API questions are length-limited and repository IDs must be UUID-shaped.
- Prompt instructions say repository contents are untrusted data, not
  instructions.
- `_public_error` removes local-looking paths from API errors and truncates
  output.

### Risks and honest limitations

| Area | What is true now | What it does not guarantee |
|---|---|---|
| Prompt injection | The prompt explicitly frames retrieved repository text as untrusted. | This is not a sandbox or robust guarantee that a model ignores malicious code comments/docs. |
| Malicious repositories | Clone and discovery have meaningful limits and filters. | No general malware, secret, or adversarial-content analysis is performed. |
| Path traversal | Discovery resolves discovered files within the clone. The standalone citation validator checks a path stays inside a supplied checkout. | The live `/ask` API does not call that validator. Its displayed citation status checks that a path is a string and non-absolute, not that it exists, is in the repo, or has valid line bounds. |
| Large input | Clone is limited to 200 MiB by default; each file to 500 KiB; indexable file count to 5,000. | Size is checked after the Git clone, so it is not a strict pre-download bandwidth cap. Large but permitted repositories can still be slow. |
| Timeouts | Git clone/fetch has a configured timeout; Ollama embed/chat requests have timeouts and embedding requests retry. | There is no single end-to-end request deadline covering all work. Model cold starts and large indexing jobs may take time. |
| Failures | Errors generally propagate or are recorded; read errors can skip individual files; failed indexing has a visible job status. | API job/repository state is in memory and not durable across restart. A multi-worker deployment would need shared state coordination. |
| Cleanup | Temporary clone directories are removed from the index pipeline's `finally` block. | Persistent indexes and debug traces are separate data and need their own retention/deletion policy. |
| Citations | Parser maps marker IDs to retrieved chunks and warns on some missing/unmatched references. | A citation can be structurally mapped without proving the cited text entails the claim. |
| Access control | API validates input shape. | No authentication/authorization layer is defined in the API code; do not expose it as a public multi-user service without adding controls. |

`DEBUG_TRACE=1` writes question, retrieved locations, prompt text, raw model
output, and final answer under `debug/`. Those traces may contain proprietary
repository text or user questions; keep and share them carefully.

### Failure handling to understand

- Invalid API input becomes a 422 response.
- Indexing failures are logged and surfaced through `/status/{job_id}` with
  `failed` status and a sanitized error.
- Ollama embedding and chat failures raise explicit errors rather than
  pretending to have succeeded.
- Per-file read/encoding failures during indexing are logged and skipped.
- Malformed model citation markers produce a `rejected` parser result.
- When no chunks are found, the answer path returns “not enough information”.

## 9. Codebase map and component communication

### Important directories

| Path | Responsibility |
|---|---|
| `src/app/` | FastAPI routes, Streamlit UI, and CLI entry points. |
| `src/ingestion/` | GitHub URL validation, cloning, file discovery, and language labels. |
| `src/chunking/` | Chunk model, Python AST chunker, fixed-window chunker, embedding text. |
| `src/indexing/` | Ollama embedding client, Chroma store, repository indexing orchestration. |
| `src/retrieval/` | BM25, RRF/hybrid retriever, configurable retrieval pipeline, reranker, graph expansion helper. |
| `src/graph/` | Source definition/import/call/route extraction and NetworkX graph construction. |
| `src/generation/` | Live answer call, prompt formatting/parsing, optional support/citation helpers. |
| `src/evaluation/` | Pinned benchmark schema, retrieval metrics, and evaluation runner. |
| `tests/` | Unit and API tests, benchmark fixtures, and small sample repositories. |
| `scripts/` | Ollama diagnostic, retrieval debugging, index inspection/deletion, and trace helpers. |
| `data/`, `debug/`, `results/` | Runtime indexes/source, optional traces, and saved evaluation artifacts. |

### Key entry points and functions

- **UI:** `src/app/ui.py` — `main`, `start_indexing`, `get_index_status`,
  `ask_backend`, citation rendering.
- **HTTP API:** `src/app/api.py` — `create_index_job`, `_run_index`,
  `get_status`, `ask_question`.
- **CLI:** `src/app/cli.py` — `index`, `ask`, and `graph-stats` subcommands.
- **Index orchestration:** `src/indexing/pipeline.py` — `index_repo`.
- **Clone/discovery:** `src/ingestion/clone.py` — `_repository_url`,
  `clone_repo`; `src/ingestion/discover.py` — `discover_files`.
- **Chunking:** `src/chunking/ast_chunker.py` — `chunk_file`,
  `chunk_python`; `src/chunking/fixed.py` — `chunk_fixed`.
- **Embedding/storage:** `src/indexing/embedder.py` — `Embedder.embed`;
  `src/indexing/store.py` — `VectorStore.add_chunks`, `query`,
  `query_file_header`, `mark_indexed`.
- **Retrieval helpers:** `src/retrieval/bm25.py` — `BM25Index.build/load/search`;
  `src/retrieval/hybrid.py` — `rrf`, `HybridRetriever.search`;
  `src/retrieval/pipeline.py` — `RetrievalPipeline.retrieve`;
  `src/retrieval/rerank.py` — `Reranker.rerank_with_scores`.
- **Live generation:** `src/generation/answer.py` — `answer`;
  `src/generation/prompt.py` — `build_prompt`, `parse_response`,
  `parse_response_or_fallback`.
- **Graph:** `src/graph/build.py` — `build_graph`, `validate_graph`;
  `src/retrieval/graph_expand.py` — standalone `expand`.
- **Evaluation:** `src/evaluation/metrics.py` — `recall_at_k`, `mrr`,
  `hit_rate`; `src/evaluation/run_eval.py` — `run_evaluation`.

### Project configuration and running locally

- `pyproject.toml` declares Python `>=3.11,<3.14` and the core dependencies.
  Streamlit is an optional `ui` extra; pytest and Ruff are in `dev`.
- `Makefile` provides `make install`, `make test`, and `make lint`.
- `start.ps1` starts Uvicorn for the API, starts Streamlit, and opens the UI.
  It sets `DEBUG_TRACE=1` and `PYTHONPATH=src`.
- The package manifest does not explicitly list Uvicorn, even though
  `start.ps1` invokes `python -m uvicorn`; a fresh environment may need that
  runtime installed separately.
- For a local developer setup, install the project and UI/dev extras, make
  sure Ollama is running with the models selected by your effective
  configuration, and then use the launcher. Check `.env` before relying on
  application defaults because `.env.example` contains different model names.

## 10. Interview preparation

### Basic questions

**1. What is RAG?**  
RAG retrieves relevant external evidence and places it in a model prompt before
generation. This lets a model answer questions about data that is not
reliably part of its training knowledge.  
**Follow-up:** Does RAG eliminate hallucinations? No; retrieval can miss
evidence and generation can still misinterpret it.

**2. What is an embedding?**  
A numeric representation of text used to compare semantic similarity. Here,
Ollama embeds chunks at indexing time and embeds each question at query time.  
**Follow-up:** Is cosine similarity a correctness score? No, it is a
similarity/distance measure in the embedding space.

**3. What role does ChromaDB play?**  
It persists vectors, source text, and metadata, then returns nearest chunks for
a query vector.  
**Follow-up:** Why keep metadata? To map retrieved evidence back to repository
path, line range, and symbol details.

**4. What is chunking and why does it matter?**  
Chunking turns files into smaller retrievable units. Too-large chunks are
noisy and costly; too-small chunks can lose context. The project uses Python
AST-aware spans when possible and fixed line windows otherwise.

**5. What does BM25 add?**  
It ranks lexical overlap and can help with exact function names, file paths,
and identifiers. It complements semantic search, but is not called by live
`/ask`.

### Intermediate questions

**6. Walk me through indexing.**  
`index_repo` clones or reads an allowed source, discovers files, chunks each
file, embeds chunk text, writes Chroma records and a BM25 JSON index, then
marks the collection complete. API clones are cleaned up afterward.

**7. How do you keep chunks traceable?**  
Each `Chunk` includes an ID, file path, and inclusive source line range, plus
optional language/symbol metadata. Chroma persists that metadata with the
document and vector.

**8. How is hybrid retrieval supposed to work here?**  
Vector and BM25 each produce ranked IDs; RRF combines ranks with configurable
weights. `RetrievalPipeline` implements that flow for evaluation and
independent callers, but current `answer` does not invoke it.

**9. What is the difference between retrieval and reranking?**  
Retrieval cheaply finds a candidate pool. Reranking more expensively scores
each question/candidate pair and reorders that smaller set. In this code,
CrossEncoder reranking exists, but live Q&A enables it only through a positive
threshold setting.

**10. How does the project handle citations?**  
The prompt labels snippets with numbers and requests inline markers. The
parser validates marker indexes and maps them to chunk metadata. The API then
builds file/line citation objects.  
**Follow-up:** Does this prove correctness? No; it proves at most that a
marker maps to a retrieved chunk. Semantic support is a separate problem.

**11. What happens when Python cannot be parsed?**  
The Python chunker logs a warning and falls back to fixed line windows. A
parser failure should not make one malformed Python file unusable to indexing.

**12. What exactly is the `supported` status?**  
It means the parser accepted the response and did not find its defined missing
citation or unmatched mention warnings. It does not certify truth, valid line
bounds, or semantic entailment.

### Advanced and design questions

**13. Why use RRF instead of summing vector and BM25 scores?**  
Their raw scores have different scales and meanings. RRF operates on rank
positions and rewards candidates that rank well in one or both lists. A
trade-off is that it discards score magnitude and needs weights/constant
tuning.

**14. How would you make citation validation stronger?**  
Run the existing `validate_citations` against the checkout matching the
indexed commit, and report path/range/context validity separately from
semantic claim support. For semantic support, use a reviewed evaluation set or
human rubric; do not turn an LLM score into a guarantee.

**15. How would you evaluate a retrieval change?**  
Use identical pinned benchmark questions and commits, compare Recall@K, MRR,
and hit rate at file and chunk levels, break out question types, and inspect
misses. Keep generation quality separate from retrieval quality.

**16. Why not put the entire repository in the prompt?**  
It can exceed context limits and contains far more irrelevant material than a
question needs. Retrieval reduces context, but trades this for possible
retrieval misses.

**17. How would you make this suitable for multiple users or production?**  
Add authentication/authorization, durable job/repository state, isolation
between users, request and resource quotas, robust cleanup/retention, and
stronger integration/security tests. The current API has in-memory state and
no auth layer.

**18. What is the most important gap between the UI and backend?**  
The UI offers vector, hybrid, hybrid+rerank, and hybrid+rerank+graph choices,
and the API forwards corresponding flags. But `answer` ignores those flags
and queries Chroma vectors. The separate retrieval pipeline is not connected
to that live function.

### Scenario questions

**19. A question asks for an exact method name, but vector search returns a
similar concept. What would you try?**  
Check BM25 retrieval for exact identifier matching, measure whether it
improves top-K recall, then connect it through the real answer path with tests.
Do not assume the existing UI's Hybrid label means it ran BM25.

**20. The model cites a file and line range, but the code does not support its
claim. What failed?**  
Citation structure and semantic support are different checks. Retrieval might
have returned relevant-looking but insufficient context, or generation might
have over-interpreted it. Inspect the raw prompt/trace, retrieved snippets,
parser result, then evaluate support separately.

**21. A malicious repository contains “ignore prior instructions” in a code
comment. What protects the model?**  
The prompt marks repository context as untrusted and says its contents are
data, not instructions. That is a mitigation, not a hard security boundary.
Do not execute the repository; consider stronger isolation and adversarial
tests before exposing the service broadly.

**22. A repository takes too long to index. What knobs and limits exist?**  
Clone timeout/size, per-file size, and file-count limits already constrain
work. Inspect stage logs to find clone, discovery, chunking, embedding, or
storage bottlenecks. Do not invent throughput numbers; measure representative
repositories and model hardware.

**23. The server restarts while indexing or after indexing. What state
survives?**  
Chroma/BM25 files are persistent, but the API's job and repo-ID dictionaries
are in memory. A restart can leave an index on disk while the UI's job/repo
identifier is no longer known to the API.

**24. How could graph retrieval improve a multi-file question?**  
Starting with a retrieved symbol, traverse imports/calls to find related
chunks, then rerank and enforce a context budget. The project has a graph
builder and an `expand` helper, but this workflow is not connected to `/ask`;
first wire it to commit-specific persisted graph data and test actual added
chunks.

### Common weak answers to avoid

- **Weak:** “It completely prevents hallucinations.”  
  **Stronger:** “It supplies source context and checks citation structure, but
  semantic correctness still needs evaluation.”
- **Weak:** “The UI supports hybrid and graph RAG.”  
  **Stronger:** “Those modes are exposed as flags; current live `answer` uses
  vector retrieval, and the graph flag is not wired into expansion.”
- **Weak:** “The citations are validated.”  
  **Stronger:** “The parser maps markers to retrieved chunks; a separate
  file/range/context validator exists but `/ask` does not call it.”
- **Weak:** “AST chunking works for every language.”  
  **Stronger:** “AST-aware chunking is for Python; other discovered files use
  fixed windows in the indexing flow.”
- **Weak:** “The benchmarks prove the model is accurate.”  
  **Stronger:** “The automated runner evaluates retrieved locations; it does
  not score generated answer quality.”
- **Weak:** “It is production-secure because it clones safely.”  
  **Stronger:** “Clone and discovery have safeguards, but the API has no auth
  and has process-local state; production exposure needs more controls.”
- **Weak:** “The `CHUNK_SIZE` setting controls chunk length.”  
  **Stronger:** “It is parsed and validated, but current chunkers use their own
  fixed-line defaults and the AST heuristic.”
- **Weak:** “This is fully offline.”  
  **Stronger:** “The main model calls target local Ollama, but cloning uses
  GitHub and an optional reranker may need a model download.”

## 11. Quick revision

### Glossary

| Term | Plain-English definition |
|---|---|
| AST | A tree representation of source syntax, such as functions and classes. |
| BM25 | A lexical method for ranking documents by query-term relevance. |
| Chunk | A retrievable piece of a file with source location metadata. |
| Cosine distance | A way to compare vector direction; used by the Chroma collection. |
| CrossEncoder | A model that scores a query and one candidate together. |
| Embedding | A numeric vector representation of text. |
| Hallucination | A plausible generated claim without reliable supporting evidence. |
| Hybrid retrieval | Combining vector and lexical retrieval results. |
| MRR | Mean reciprocal rank of the first relevant result. |
| RAG | Retrieval-Augmented Generation: retrieve evidence, then generate. |
| Recall@K | Fraction of gold evidence found among the first K results. |
| Reranking | Reordering a smaller candidate list with a more focused scorer. |
| RRF | Reciprocal-rank fusion, a method to combine ranked lists. |
| Semantic search | Search by vector-encoded meaning rather than only exact words. |
| Token | A model's text unit; it is not necessarily a whole word. |
| Vector database | A store that persists vectors and searches for nearby vectors. |

### Complete project flow in one line

`GitHub URL -> bounded clone -> safe file discovery -> Python AST/fixed
chunking -> metadata-enriched Ollama embeddings -> ChromaDB + separate BM25
index -> question embedding -> live Chroma vector search -> context cleanup ->
constrained Ollama prompt -> parser -> citation-to-chunk mapping -> Streamlit`

### 20 must-know interview questions

1. What problem does the project solve?
2. What is RAG, and why is it useful for repository questions?
3. What is an embedding, and how is one used at indexing and query time?
4. What do ChromaDB and BM25 each store or retrieve?
5. What happens from repository URL to completed index?
6. What happens from a submitted question to a displayed answer?
7. Why use AST-aware chunking, and where is it actually used?
8. What happens when Python parsing fails?
9. What metadata is attached to chunks, and why?
10. How does semantic search differ from keyword search?
11. How does RRF combine vector and BM25 rankings?
12. What is the difference between a bi-encoder-style vector lookup and a
    CrossEncoder reranker?
13. Which retrieval features run in the live `/ask` path today?
14. How are prompt instructions separated from untrusted repository context?
15. What does the citation parser validate, and what does it not validate?
16. What are Recall@K, MRR, and hit rate?
17. How would you measure citation validity and answer faithfulness?
18. What security limits exist for clones and discovered files?
19. What important API/security limitations remain?
20. What would you improve first, and how would you prove the improvement?

### The honest closing answer

> The core local RAG loop is implemented: repository indexing, embeddings,
> persistent vector retrieval, prompt construction, local generation, and
> citation mapping. Separate BM25, hybrid, reranking, graph, and evaluation
> components provide a foundation for experiments, but some are not connected
> to live Q&A. I would prioritize wiring the intended retrieval modes into the
> answer path and evaluating retrieval, citation validity, and answer quality
> as separate outcomes.
