# Codebase Q&A: owner study guide

This guide is written from the checked-in code, tests, configuration, scripts,
and saved evaluation files. “NOT VERIFIED” means the repository does not prove
the claim. Alternatives below are implementations absent from this code; whether
they were consciously considered is **NOT VERIFIED**.

## 1. What this project is

Codebase Q&A is a local-first tool for indexing a GitHub repository and asking
questions about its source. Its intended user is a developer who wants relevant
code snippets and file/line references without sending prompts to a hosted
language-model API. The application calls a local Ollama server; whether every
deployment keeps all data local is **NOT VERIFIED**.

**Five-line summary**

1. Accept a GitHub URL, clone the repository temporarily, and select supported text files.
2. Split files into chunks and attach source locations and symbol details.
3. Embed chunks with Ollama and store them in local ChromaDB; also build a BM25 index.
4. Embed a question, retrieve chunks, construct a constrained prompt, and call Ollama chat.
5. Parse the answer and expose source locations; separate evaluation and graph tools are also present.

**What it does not do in the checked-in implementation**

- It does not execute indexed code or prove what code does at runtime.
- The live `generation.answer.answer` path does not use BM25, hybrid retrieval, the `rerank` argument, or graph expansion. API/UI modes currently only pass flags through.
- `indexing.pipeline.index_repo` does not build or save a graph. `retrieval.graph_expand.expand` is a standalone helper.
- The answer path does not run `generation.validate.validate_citations` or `generation.support.check_support`.
- Evaluation measures retrieval locations, not answer correctness, citation support, or model quality.
- The API code has no authentication mechanism. How it is exposed in any deployment is **NOT VERIFIED**.
- The code cannot resolve every dynamic call or support every language with syntax-aware chunking. Details are below.
- Whether each omission was deliberate is **NOT VERIFIED**.

## 2. The big picture

An **embedding** is a list of numbers representing text. Similar texts may have
nearby vectors. **Retrieval** means searching the indexed chunks for text that
may help answer a question.

### Indexing

```mermaid
flowchart TD
    URL["GitHub URL"] --> ENTRY["app.cli.main or app.api._run_index"]
    ENTRY --> INDEX["indexing.pipeline.index_repo"]
    INDEX --> CLONE["ingestion.clone.clone_repo"]
    CLONE --> DISCOVER["ingestion.discover.discover_files"]
    DISCOVER --> CHUNK{"chunker"}
    CHUNK -->|ast| AST["chunking.ast_chunker.chunk_file / chunk_python / chunk_javascript"]
    CHUNK -->|fixed| FIXED["chunking.fixed.chunk_fixed"]
    AST --> TEXT["chunking.context.build_embedding_text"]
    FIXED --> TEXT
    TEXT --> EMBED["indexing.embedder.Embedder.embed"]
    EMBED --> OLLAMA["_ollama_request -> Ollama /api/embed"]
    OLLAMA --> STORE["indexing.store.VectorStore.add_chunks -> ChromaDB"]
    AST --> BM25["retrieval.bm25.BM25Index.build -> JSON"]
    FIXED --> BM25
    STORE --> MARK["VectorStore.mark_indexed (only after BM25 JSON is written)"]
    BM25 --> MARK
    MARK --> CLEAN["index_repo cleans temporary clone"]

    subgraph GraphIsSeparate["Separate graph operation"]
        STATS["app.cli.main graph-stats"] --> PY["discover_files; keep .py paths"]
        PY --> BUILD["graph.build.build_graph"]
        BUILD --> GRAPH["NetworkX files, definitions, imports, calls, routes"]
    end
    INDEX -. "does not call build_graph" .-> NO_GRAPH["No graph built during indexing"]
```

### Answering

```mermaid
flowchart TD
    QUESTION["Question + repository ID"] --> ENTRY["app.cli.main or app.api.ask_question"]
    ENTRY --> ANSWER["generation.answer.answer"]
    ANSWER --> EMBED["Embedder.embed -> Ollama /api/embed"]
    EMBED --> QUERY["VectorStore.query or query_repository"]
    QUERY --> EMPTY{"Any chunks?"}
    EMPTY -->|no| NOINFO["Return not enough information"]
    EMPTY -->|yes| THRESHOLD{"RERANKER_SCORE_THRESHOLD > 0?"}
    THRESHOLD -->|yes| RERANK["Reranker.rerank_with_scores"]
    THRESHOLD -->|no| DEDUPE["deduplicate_overlapping_chunks"]
    RERANK --> DEDUPE
    DEDUPE --> PROMPT["generation.prompt.build_prompt / format_context"]
    PROMPT --> CHAT["_ollama_chat_request -> Ollama /api/chat"]
    CHAT --> PARSE["parse_response_or_fallback -> parse_response"]
    PARSE --> RETURN["Return answer text + retrieved chunks"]
    RETURN --> API["API creates citation entries from returned chunks"]
    API --> UI["Streamlit displays answer and citation snippets"]

    FLAGS["X-Retrieval-Mode flags"] -. "accepted and forwarded; answer currently ignores them" .-> ANSWER
    RETRIEVAL["RetrievalPipeline: vector / BM25 / RRF / optional rerank"] -. "used by evaluation, not answer()" .-> NOTLIVE["Separate retrieval path"]
    GRAPH["graph_expand.expand"] -. "standalone; not called by either path" .-> NOTLIVE
    VALIDATOR["validate_citations"] -. "standalone; not called by API" .-> API
```

**Why does this matter?** The UI offers several retrieval modes, but a visible
choice is not proof that the answer path uses that mode. The code path and its
current gaps are described in the component sections below.

## 3. Components, in pipeline order

### Repository cloning and validation

#### What it is (2 lines)

- It accepts a GitHub URL and checks its shape before Git runs.
- It creates a bounded temporary checkout for the indexing pipeline.

#### Why we use it here

`indexing.pipeline.index_repo` needs local files to discover and read. Limiting
the URL, Git protocols, time, size, and destination helps make that input more
predictable.

#### How it works in this project

`ingestion.clone._repository_url` requires HTTPS, `github.com`, exactly an
owner/repository path, no URL credentials, port, query, or fragment, and
restricted owner/repository characters. `clone_repo` validates an optional
40-character hexadecimal commit, makes a fresh directory under `SOURCE_DIR`,
uses `git` with `shell=False`, permits HTTPS only, disables redirects, shallow
clones without submodules, checks the clone size, and returns the resolved
commit. `_run_git` applies the configured timeout. `index_repo` removes the
temporary checkout in `finally`. `discover_files` then excludes ignored,
unsupported, oversized, binary, generated, secret-named, and symlink files.

#### Alternatives we did not use and the trade-off

A remote Git hosting API or a persistent full clone is not used here. Those
could avoid a fresh Git clone, but would add a different API/data flow or keep
more local files. Whether those approaches were evaluated is **NOT VERIFIED**.

#### What can go wrong

Bad URL/commit input, unavailable repositories, Git errors, timeouts, disabled
redirects, or a clone larger than `CLONE_MAX_SIZE_BYTES` stop the clone. The
clone tests cover URL rejection and cleanup after failure or size overflow.
Discovery silently skips several unsafe/unreadable file categories by design;
its tests cover ignore rules, file limits, binary content, and symlinks.

#### How I would explain it in an interview (3 sentences)

The API accepts a validated GitHub URL, while the CLI can also opt into a local
path. `clone_repo` creates a temporary checkout under the configured source
directory and applies time and size limits. I would not claim it supports every
Git host or authenticates private repositories.

> **Explain it simply:** It is like borrowing a book into a temporary, size-limited folder before cataloguing it. In our sample authentication fixture, the CLI can index `tests/fixtures/sample_repo`; the GitHub API endpoint accepts a URL instead of that local path.

### Code chunking: AST-aware and line-based

#### What it is (2 lines)

- A chunk is a searchable section of a file with a start and end line.
- AST means “abstract syntax tree”: a parser’s structured view of code elements.

#### Why we use it here

Search works on manageable sections, and syntax-aware boundaries can keep a
Python function or class together instead of cutting it at an arbitrary line.

#### How it works in this project

In AST mode, `chunking.ast_chunker.chunk_file` routes `.py` files to
`chunk_python`, which uses Tree-sitter Python, and JavaScript/TypeScript files
to `chunk_javascript`, which reuses the graph parser's JavaScript, TypeScript,
and TSX grammars. The AST chunkers retain top-level definitions and fill gaps
with module/class-body chunks; JavaScript and TypeScript functions and methods
are split using the configured `CHUNK_MAX_LINES` and `CHUNK_MAX_TOKENS` limits.
Parser failures fall back to `chunk_fixed`. Other extensions use fixed windows
even in AST mode. `chunking.fixed.chunk_fixed` uses 60-line windows with 10
overlapping lines by default. Fixed mode uses `chunk_fixed` for every file.

#### Alternatives we did not use and the trade-off

Pure fixed windows are not used for valid Python, JavaScript, or TypeScript in
AST mode, though they are available in fixed mode and as a fallback. Fixed
windows are simpler and work without parsing, but can divide a definition; AST
chunking preserves structure but depends on parser support and can fall back.

#### What can go wrong

Syntax errors trigger fixed chunking, which may lose symbol boundaries. AST
splitting is an approximate character-to-token calculation, not a model
tokenizer. `CHUNK_SIZE=800` and `CHUNK_OVERLAP=120` exist in configuration but
the chunkers do not read them. Tests cover syntax fallback, source-line
coverage, overlapping fixed windows, and splitting large symbols.

#### How I would explain it in an interview (3 sentences)

I have two chunking modes: Tree-sitter-based structure for Python,
JavaScript and TypeScript, and overlapping line windows for other files or
explicit fixed mode. AST chunking keeps definitions together when it can and
falls back to windows when parsing fails.

> **Explain it simply:** It is like dividing a book by chapters when chapter marks are available, and by page ranges otherwise. In `tests/fixtures/sample_repo/login.py`, AST mode can preserve the `login` function as a unit.

### Chunk metadata

#### What it is (2 lines)

- Metadata is information about a chunk, such as its path and line range.
- It lets search results point back to source instead of returning anonymous text.

#### Why we use it here

The answer prompt needs file/line locations, and retrieval, reranking, graph
links, and UI citations all use chunk identity or metadata.

#### How it works in this project

`chunking.models.Chunk` stores `id`, `file_path`, `start_line`, `end_line`,
`text`, and optional language, chunker, symbol, parent-class, docstring, and
context fields. `build_embedding_text` adds file, parent class, symbol name,
and symbol type before the text for embedding; `VectorStore._metadata` stores
non-`None` chunk fields as Chroma metadata. Chunk IDs encode a path and line
range (`ast:...` or `fixed:...`). BM25 also indexes chunk text, symbol name,
and path.

#### Alternatives we did not use and the trade-off

Storing only the text without source metadata is not used. It would be simpler,
but would lose stable file/line information for citations and graph matching.
Whether alternative metadata schemas were considered is **NOT VERIFIED**.

#### What can go wrong

Missing or wrongly typed metadata raises errors in prompt/rerank conversion.
If source lines change after indexing, stored line ranges may no longer match
the checkout used for validation. Chroma drops `None` metadata fields; callers
must tolerate absent optional fields.

#### How I would explain it in an interview (3 sentences)

Each chunk carries the source location and optional symbol details alongside
its text. `build_embedding_text` uses selected metadata to improve the text
sent to the embedder, while `VectorStore` persists chunk metadata for later
retrieval. For the sample repository, a `login.py` chunk can retain the exact
line range used in the answer context.

> **Explain it simply:** Metadata is a library card attached to a paragraph. A chunk from `login.py` remembers its line range, so the UI can show where the paragraph came from.

### Embeddings: `nomic-embed-text`

#### What it is (2 lines)

- An embedding is a numeric representation of text used for similarity search.
- `nomic-embed-text` is the current default Ollama embedding model name in `config.py`.

#### Why we use it here

It lets the vector index compare a question with code chunks even when the
question and code do not use exactly the same words.

#### How it works in this project

`indexing.embedder.Embedder.embed` sends batches to Ollama’s `/api/embed` at
`http://127.0.0.1:11434`, with a batch size of 32, two retries after the first
attempt, and a 30-second request timeout by default. `_parse_vectors` checks
the number and type of vectors; `_validate_dimension` checks that all vectors
in a batch and later batches have the same dimension. `index_repo` embeds
`build_embedding_text(chunk)`. `generation.answer.answer` embeds the question.

#### Alternatives we did not use and the trade-off

A hosted embedding API or a lexical-only approach is not used by the current
vector path. Hosted APIs may require a network service and sending source text
off-machine; lexical-only search cannot use vector similarity. BM25 is present
as a separate retrieval option. The reason for selecting this exact model is
**NOT VERIFIED**.

#### What can go wrong

Ollama may be unavailable, the model may be missing, a request may time out,
or a response may have the wrong number/dimension of vectors. `test_embedder.py`
tests batching, retries, and dimensions with fakes, not the installed model’s
quality. Whether `nomic-embed-text` is installed on a given machine is
**NOT VERIFIED**.

#### How I would explain it in an interview (3 sentences)

I convert each chunk and each question into vectors with the configured local
Ollama embedding model. ChromaDB compares vectors, and the embedder checks
dimensions so incompatible vectors fail rather than being mixed. The project
does not contain a measured comparison of `nomic-embed-text` against another
embedding model.

> **Explain it simply:** It is like placing sentences on a map where similar meanings land near each other. The `login` chunk and a question about authentication can be compared even if their exact wording differs.

### ChromaDB vector storage

#### What it is (2 lines)

- ChromaDB is a local vector database that stores text, vectors, and metadata.
- A vector database searches numeric text representations by similarity.

#### Why we use it here

It persists embedded chunks locally and provides the nearest chunks for a
question vector.

#### How it works in this project

`indexing.store.VectorStore` uses `chromadb.PersistentClient`. A collection
identity includes repository, commit, chunker, and embedding model; collection
metadata records those values and cosine distance. `add_chunks` upserts IDs,
documents, vectors, and metadata. `query` searches one commit collection;
`query_repository` combines results across commits matching the repo and
embedding model. `is_indexed` and `mark_indexed` support repeat-index
avoidance/completion tracking.

#### Alternatives we did not use and the trade-off

A remote vector service or a relational database with a vector extension is
not used here. A remote service can centralize storage but adds deployment
and network requirements; a relational store can combine metadata and vectors
but needs a different setup. Whether these alternatives were evaluated is
**NOT VERIFIED**.

#### What can go wrong

Empty or inconsistent vector dimensions are rejected, and query dimensions
must match the collection. A missing or empty collection returns no results.
`test_store.py` covers upserts, empty queries, dimension mismatch, and commit
isolation; it does not test a real Ollama-to-Chroma end-to-end run.

#### How I would explain it in an interview (3 sentences)

ChromaDB is the persistent semantic-search store in this project. The
collection key separates repository commits, chunking modes, and embedding
models so incompatible indexes do not silently mix. A question vector is
compared with stored chunk vectors, and the result includes text and source
metadata.

> **Explain it simply:** It is a searchable bookshelf whose cards include both a topic coordinate and a page number. A `login.py` chunk is stored with its vector and line range, not just as an unlabelled string.

### BM25 lexical retrieval

#### What it is (2 lines)

- BM25 is a ranking method that scores documents by matching query terms.
- “Lexical” means it matches words and identifiers rather than semantic vectors.

#### Why we use it here

Code questions often contain exact function names, filenames, and identifiers;
BM25 provides a term-matching path alongside vector search.

#### How it works in this project

`retrieval.bm25.tokenize_code` splits camel-case boundaries and non-alphanumeric
separators, then lowercases tokens. `BM25Index.build` indexes chunk text,
symbol name, and file path with `rank_bm25.BM25Okapi`, saving token lists and
chunk IDs to a repository/commit/chunker-specific JSON file.
`BM25Index.load` validates the saved metadata and reconstructs the scorer;
`search` ranks candidates.

#### Alternatives we did not use and the trade-off

Exact substring search is not used as the BM25 implementation. It is simpler,
but does not rank by term frequency and document statistics. BM25 is not a
semantic substitute for embeddings; the project uses both in its separate
hybrid pipeline. The reason for this exact tokenizer is **NOT VERIFIED**.

#### What can go wrong

An absent/corrupt BM25 file or mismatched repo/commit/chunker metadata raises
an error. A query with different wording may have no useful lexical match.
The tests cover camel-to-snake token matching, persistence, and an empty index.

#### How I would explain it in an interview (3 sentences)

BM25 ranks chunks by overlap with the query’s tokens. This implementation
splits identifiers such as `verifyToken` into searchable lowercase terms and
also indexes paths and symbol names. It is useful for exact code vocabulary,
but it is not the retrieval method used by `generation.answer.answer` today.

> **Explain it simply:** It is like searching an index by the words printed on a page. A query for `create_token` can match the function name and file path in `tests/fixtures/sample_repo/token.py`.

### Hybrid retrieval

#### What it is (2 lines)

- Hybrid retrieval combines vector results with BM25 results.
- RRF means reciprocal-rank fusion: it combines result positions, not raw scores.

#### Why we use it here

Vector similarity and exact identifier matching can return different useful
chunks, so a combined ranking can use both signals.

#### How it works in this project

`retrieval.hybrid.HybridRetriever.search` asks both indexes for 30 candidates
and calls `rrf`. `retrieval.pipeline.RetrievalPipeline.retrieve` also supports
vector, BM25, weighted hybrid fusion, and an optional reranker. The default RRF
constant is 60, with vector and BM25 weights of 1.0 and 0.4 respectively;
duplicate IDs within one ranking count once. The pipeline limits the fused
candidate pool using `RERANK_POOL` (default 40). `run_eval` uses this pipeline.
The API forwards hybrid flags, but `generation.answer.answer` ignores them and
continues with vector-only retrieval.

#### Alternatives we did not use and the trade-off

The live answer path does not use weighted hybrid retrieval; the pipeline's
weighted RRF uses list ranks rather than a weighted blend of raw vector and
BM25 scores, which avoids directly comparing two differently scaled scores.
A vector-only mode is implemented and is the current answer-path behavior.
Whether another fusion method was compared is **NOT VERIFIED**.

#### What can go wrong

Hybrid setup requires both indexes and, for BM25-only results, a chunk loader.
Missing or invalid chunk IDs/metadata can fail conversion. The tests verify
RRF ordering and 30-candidate calls, but not a production benchmark gain.

#### How I would explain it in an interview (3 sentences)

Hybrid search asks the vector index and BM25 for candidates, then combines their
ranks with RRF. RRF rewards candidates that appear high in more than one list
without adding their raw scores together. It exists in the evaluation
retrieval path, but it is not yet connected to the answer function.

> **Explain it simply:** It is like asking both a meaning-based librarian and a keyword librarian, then combining their shortlist positions. For a question about token creation, vector search can find authentication context while BM25 can match `create_token`.

### Cross-encoder reranker

#### What it is (2 lines)

- A reranker reorders a shortlist after initial retrieval.
- A cross-encoder reads the question and one candidate chunk together to score the pair.

#### Why we use it here

It can provide a second relevance ordering after vector or hybrid retrieval
has reduced the number of chunks to consider.

#### How it works in this project

`retrieval.rerank.Reranker.rerank_with_scores` pairs the query with
`build_embedding_text(chunk)` and calls `sentence_transformers.CrossEncoder`
on CPU. `_load_model` caches one model per name. `RetrievalPipeline.retrieve`
uses the reranker when its `rerank` flag is true. Separately,
`generation.answer.answer` reranks only when
`RERANKER_SCORE_THRESHOLD > 0`; its `rerank` argument is not used. The current
threshold is zero. `test_rerank.py` uses a fake cross-encoder.

#### Alternatives we did not use and the trade-off

The application does not currently rerank every answer’s candidates.
Reranking can improve ordering but adds model load, CPU, and memory cost.
Choosing the threshold or model from measured quality/latency is **NOT VERIFIED**.

#### What can go wrong

The dependency/model may be unavailable, loading can fail, CPU inference can
be slow, and malformed score counts raise an error. Empty candidate lists
avoid loading the model. There is no checked-in measured latency or relevance
comparison for the real cross-encoder.

#### How I would explain it in an interview (3 sentences)

The cross-encoder scores a query together with each candidate chunk and returns
a new ordering. I use it as an optional second-stage ranker in the retrieval
pipeline. The live answer path only invokes its threshold-based branch when
the configured threshold is positive, which it is not by default.

> **Explain it simply:** It is like asking a reviewer to read each question-and-snippet pair before deciding which snippet goes first. For `How is a token made?`, it could compare candidate chunks from `login.py` and `token.py` together with the question.

### NetworkX graph expansion

#### What it is (2 lines)

- A graph is a set of named nodes connected by typed edges.
- Graph expansion finds chunks connected to an initially retrieved chunk.

#### Why we use it here

Code relationships such as imports and calls can connect a definition to
related source that a text-only shortlist missed.

#### How it works in this project

`graph.build.build_graph` builds a `networkx.DiGraph` with file, class,
function, and route nodes and `defines`, `imports`, `calls`, and `handled_by`
edges. `graph.extract` handles Python and JavaScript/TypeScript definitions
and imports; call and route extraction is Python-specific.
`retrieval.graph_expand.expand` traverses call/import edges from seed chunks.
However, `index_repo` never builds or persists this graph, and neither
`RetrievalPipeline.retrieve` nor `generation.answer.answer` calls `expand`.
The pipeline’s `graph_expansion` branch currently only logs the stage.

#### Alternatives we did not use and the trade-off

The live answer path uses no graph-based expansion. Text-only retrieval is
simpler and is what the answer function currently runs; graph-based expansion
needs a graph built from the same repository snapshot and reliable links.
Whether the owner intended graph mode to be production-ready is **NOT VERIFIED**.

#### What can go wrong

Static call analysis cannot prove runtime rebinding, inheritance dispatch,
decorator effects, callback targets, or `getattr` targets. Such calls can be
unresolved or ambiguous. Graph expansion also needs chunk objects for graph
chunk IDs. Tests cover graph construction and some static resolutions, but
there is no `test_graph_expand.py`.

#### How I would explain it in an interview (3 sentences)

The graph represents files and code relationships, and it is built with
NetworkX. A separate `expand` helper can follow call and import edges to add
related chunks. I would describe that as a prototype capability, not a live
answer feature, because the current index and retrieval paths do not call it.

> **Explain it simply:** It is like a transit map connecting places that are related. In the sample fixture, `login.py` imports `create_token` from `token.py`, but the current answer flow does not use that edge to expand search.

### Token-budget filtering

#### What it is (2 lines)

- A token budget is a cap on how much text is kept for later model context.
- In this code, the budget helper counts whitespace-separated words, not model tokens.

#### Why we use it here

`retrieval.graph_expand.expand` needs a way to limit expanded candidate text
before a later prompt might consume it.

#### How it works in this project

`expand` defaults to `token_budget=4096`, graph depth 1, and at most 10 added
chunks. It reranks candidates, then `_token_count` uses `len(chunk.text.split())`
and skips a chunk when it would exceed the budget. The output is also capped at
seed count plus `max_added`. This helper is not called by the live answer path,
and `build_prompt` has no token-budget filtering stage.

#### Alternatives we did not use and the trade-off

A model-specific tokenizer is not used for this cap. It would estimate model
context size more accurately, but would add a tokenizer dependency and model
coupling. Whether the whitespace approximation was measured is **NOT VERIFIED**.

#### What can go wrong

Whitespace words do not equal tokens, so the actual prompt size can differ.
Chunks—including seed chunks—can be skipped if they exceed the cap; the code
does not guarantee every seed survives. The current tests do not directly test
this helper.

#### How I would explain it in an interview (3 sentences)

The graph helper limits the total text it returns after reranking candidates.
It counts whitespace-separated pieces, which is only a rough proxy for an
LLM’s tokenizer. This budget is not currently applied to normal Q&A.

> **Explain it simply:** It is like packing a limited-size bag, but measuring each item by word count rather than its true volume. If a `login.py` chunk is too large for the remaining allowance, `expand` can skip it.

### Prompt building

#### What it is (2 lines)

- A prompt is the instruction and context sent to a language model.
- This prompt labels chunks and asks for a constrained JSON answer with citations.

#### Why we use it here

The prompt tells the model which text is repository evidence and how to format
claims and source references.

#### How it works in this project

`generation.prompt.deduplicate_overlapping_chunks` keeps the higher-ranked
chunk when line ranges overlap in the same file. `format_context` numbers the
remaining chunks from 1 and includes file and line ranges. `build_prompt`
separates “General background” from “In this repository”, asks for inline
markers and a JSON object, and says repository text is untrusted data rather
than instructions. `parse_response_or_fallback` then checks the JSON shape
and cited chunk locations. It keeps repository sentences without a marker,
marks the response `partially_supported`, and includes each sentence in
`warnings`; missing markers in “General background” do not trigger warnings.

#### Alternatives we did not use and the trade-off

A free-form answer with no citation structure is not the requested prompt
format. It would be easier for a model to produce, but harder for code to
check against retrieved chunks. The prompt does not guarantee truthful
responses; whether other prompt styles were compared is **NOT VERIFIED**.

#### What can go wrong

The model may return malformed JSON or cite an unretrieved chunk, in which
case the parser returns a validation-failure message. Missing repository
markers instead produce `partially_supported` with sentence-level warnings.
The instruction that retrieved content is untrusted is a prompt measure, not
a proof against prompt injection. `test_prompt.py` exercises malformed JSON,
citations, markers, and overlap handling.

#### How I would explain it in an interview (3 sentences)

I format retrieved chunks with stable numbers and source locations, then ask
the model to return JSON and cite repository claims. The parser checks those
citations against the supplied chunks and checks inline markers. This checks
format and location, not whether a claim is semantically true.

> **Explain it simply:** It is like giving a student a question, numbered excerpts, and a rule to cite each repository claim. For a question about the sample login, chunk `[1]` might identify the exact `login.py` lines to cite.

### Ollama and local LLMs: 3B and 7B

#### What it is (2 lines)

- Ollama is the local HTTP service the code uses to run models.
- `qwen2.5-coder:3b` is the app’s current chat default; `qwen2.5-coder:7b` is the diagnostic script default.

#### Why we use it here

The checked-in answer and embedding clients call a local endpoint instead of
using a hosted model API.

#### How it works in this project

`generation.answer._ollama_chat_request` sends a non-streaming request to
`/api/chat` with `config.py`’s `GENERATION_MODEL` and a 180-second timeout.
`indexing.embedder._ollama_request` calls `/api/embed`. The current config
default is `qwen2.5-coder:3b`; `scripts/check_ollama.py` defaults to
`qwen2.5-coder:7b` and `nomic-embed-text:latest`, lists `/api/tags`, tests one
chat and embedding request, and reports available resource measurements.
It warns about low total RAM for its default 7B model. The diagnostic does not
set the application’s generation model.

#### Alternatives we did not use and the trade-off

A hosted LLM API is not used by `answer`; using one could avoid managing a
local model but would change the network/data flow. The code offers no
measured 3B-versus-7B quality or speed comparison. Why these model sizes were
selected is **NOT VERIFIED**.

#### What can go wrong

Ollama may be stopped, a model may be absent, the request may time out, or the
model may return empty or malformed output. Invalid answer JSON becomes
`not enough information`. The local diagnostic script has not been run as
part of this task, so installed models and resource suitability are
**NOT VERIFIED**.

#### How I would explain it in an interview (3 sentences)

The app sends embeddings and answer prompts to a local Ollama server. Its
configured chat model is Qwen Coder 3B, while the separate health-check
script defaults to 7B and can suggest 3B below its RAM warning threshold.
I cannot claim a quality or latency advantage for either size because the
repository has no such comparison.

> **Explain it simply:** Ollama is like a local appliance that accepts a request and returns text or vectors. The app asks the configured 3B model to answer a question about the sample login; the diagnostic can separately probe a 7B model.

### Citation extraction and validation

#### What it is (2 lines)

- A citation points to a source file and line range used as evidence.
- The project has prompt-level checks and a separate file/context validator.

#### Why we use it here

Source locations let a user inspect retrieved context instead of treating the
answer as self-proving.

#### How it works in this project

The prompt requests citation objects whose numeric IDs correspond to the
numbered chunks. `generation.prompt.parse_response` checks that each ID,
file, start, and end match a retrieved chunk and that repository claims have
valid inline markers. `answer` discards the returned citation objects and
returns only answer text plus chunks. `app.api.ask_question` then creates a
citation for every returned chunk; its status only distinguishes a safe
relative file path from `<unknown>`. `generation.validate.validate_citations`
can separately check file existence, line bounds, path containment, and
overlap with retrieved context, but no live answer/API caller invokes it.
`generation.support.check_support` is a separate imperfect support estimate,
also not invoked by Q&A.

#### Alternatives we did not use and the trade-off

The live API does not return only the model’s validated citations, and it does
not run the filesystem validator. Exposing those parsed citations and running
the validator against the matching checkout would give a stricter location
check, but requires preserving the parsed data and providing the right
repository snapshot. Whether this separation is intentional is **NOT VERIFIED**.

#### What can go wrong

The model can cite the wrong claim even if the file/range exists. The API’s
`valid` label does not mean the path exists or the cited text supports the
answer. The standalone validator explicitly does not assess semantic support
and requires a checkout matching the indexed repository and commit. Tests
cover malformed references, traversal, bounds, and context overlap.

#### How I would explain it in an interview (3 sentences)

The parser checks model citation IDs and locations against the retrieved
chunks. A separate validator can check that a file and range exist in the
matching repository checkout. The API currently builds citation rows from all
returned chunks, so I would not call its `valid` status semantic or complete
citation validation.

> **Explain it simply:** It is like checking that a footnote points to a page that exists, then separately asking whether that page proves the sentence. In our sample repo, the citation can identify `token.py` lines, but this path does not automatically prove the claim about token generation.

### FastAPI backend

#### What it is (2 lines)

- FastAPI provides the HTTP API between the UI and backend functions.
- Indexing runs as a background task; asking is a repository-scoped request.

#### Why we use it here

The UI can start indexing, poll status, and ask questions without directly
calling the Python indexing and generation functions.

#### How it works in this project

`src/app/api.py` defines `POST /index`, `GET /status/{job_id}`, and
`POST /ask`. Pydantic models reject extra fields, validate GitHub URLs and
server-issued UUIDs, and limit questions to 4,000 characters. `create_index_job`
uses FastAPI `BackgroundTasks`; `_jobs`, `_repositories`, and a lock are
process-memory state. `_run_index` calls `index_repo` with AST chunking.
`ask_question` calls `answer`, forwards retrieval flags, and returns answer,
chunks, and timing data.

#### Alternatives we did not use and the trade-off

A command-line-only interface is also present, but not the UI’s network
boundary. A persistent job database or task queue is not used; memory state is
simple, but disappears on process restart and is not shared across workers.
Whether persistence was considered is **NOT VERIFIED**.

#### What can go wrong

Restarting the process loses job/repository IDs. An unknown ID returns 404;
indexing failure is recorded as a failed job; answer failures become an HTTP
error. No authentication is implemented in this module. The API tests use
FastAPI’s `TestClient` and mocks; they do not prove Ollama integration or
deployment security.

#### How I would explain it in an interview (3 sentences)

FastAPI exposes an index-job lifecycle and a question endpoint. The job and
repository lookup tables are currently in memory, and the API forwards mode
flags to the answer function. I would describe this as a local prototype API,
not a multi-worker durable job service.

> **Explain it simply:** It is a front desk that accepts an indexing request, hands it to a worker, and gives the user a ticket to check. The ticket maps to a repository ID used when asking about `tests/fixtures/sample_repo`.

### Streamlit UI

#### What it is (2 lines)

- Streamlit renders the browser interface in Python.
- It calls the FastAPI endpoints for indexing, status, questions, and citations.

#### Why we use it here

It offers a simple way to try the workflow without building a separate
JavaScript frontend.

#### How it works in this project

`src/app/ui.py` uses `_request`, `start_indexing`, `get_index_status`, and
`ask_backend`. It polls every second, up to 30 minutes, and stores the
repository ID and conversation in Streamlit session state. The radio exposes
vector, hybrid, rerank, and graph labels and sends `X-Retrieval-Mode`. Citation
rendering joins API citations to retrieved chunks by ID and shows source text.

#### Alternatives we did not use and the trade-off

A separately built frontend is not present in the checked-in UI. It could
offer more control over interactions, but would add a second frontend stack.
Whether a different UI was evaluated is **NOT VERIFIED**.

#### What can go wrong

The API may be unreachable, return invalid JSON, fail the index job, or exceed
the polling timeout. The UI displays errors for those cases. Its mode selector
does not make the answer path use BM25/reranking/graph because `answer`
ignores those flags. There is no dedicated UI test module in `tests/`.

#### How I would explain it in an interview (3 sentences)

The Streamlit page lets a user index a GitHub URL and then chat about that
repository. It polls the backend for indexing and renders source snippets
from the returned chunks. The mode selector is a UI affordance, but mode
execution is unfinished in the answer path.

> **Explain it simply:** It is a control panel with an index button, a status display, and a question box. A user can select “Hybrid” while asking about the sample login, but today that selection is only forwarded as a header.

### Evaluation scripts

#### What it is (2 lines)

- The evaluation code checks where retrieval ranks benchmark answers.
- It does not run or score generated answers.

#### Why we use it here

Pinned questions and gold file/line locations provide a repeatable way to
compare retrieval configurations.

#### How it works in this project

`src/evaluation/benchmark_schema.py` loads YAML and validates question types,
40-character commits, gold files, and line ranges. `src/evaluation/run_eval.py`
registers vector, BM25, hybrid, rerank, and graph-labelled configurations;
indexes each repo/commit; runs `RetrievalPipeline.retrieve`; then calls
`recall_at_k`, `mrr`, and `hit_rate` from `metrics.py`. It writes a JSON file
under `results/` and prints a table. It loads benchmarks with
`validate_repositories=False`, and it never calls `generation.answer.answer`.
`scripts/generate_benchmark.py` writes five sample-repository items.

Existing artifacts are dated 2026-10-27 and use top-k 5. `results/ast_vector.json`
records overall file recall, MRR, and hit rate of `0.16666666666666666` each,
with all chunk metrics at `0.0`. `results/ast_bm25.json` and
`results/ast_hybrid.json` record `0.0` for all overall file and chunk metrics.
These are saved retrieval measurements, not results from a run performed for
this guide. They do not measure answer quality. The artifact metadata records
`google/flan-t5-small`, while current `config.py` defaults to
`qwen2.5-coder:3b`; in any case the evaluation runner does not call the
generation model. No saved result files for rerank or graph configurations
were present. Whether those configurations were run elsewhere is **NOT VERIFIED**.

#### Alternatives we did not use and the trade-off

The current evaluator does not compare generated answers with reference
answers, and does not report latency or resource measurements. Those would
cover different quality and operating-cost questions, but need additional
evaluation logic and defined criteria. Whether they were planned is
**NOT VERIFIED**.

#### What can go wrong

Small or stale benchmark data can produce misleading comparisons. The runner
does not validate repository evidence because it passes
`validate_repositories=False`; `_get_chunk_dict_by_id` catches every exception
and returns `None`, which can hide loader errors as missing candidates. Its
graph configuration cannot measure graph expansion while that stage only
logs. Existing benchmark results cover six answerable items and two
unanswerable items, which is a small sample.

#### How I would explain it in an interview (3 sentences)

The evaluator pins benchmark questions to repository commits and compares
retrieved files and line ranges with gold locations. It reports recall,
reciprocal rank, and hit rate at file and chunk levels. The saved results show
historical retrieval numbers only; they do not establish answer correctness
or current-model performance.

> **Explain it simply:** It is like a quiz where the answer key names the right file and lines. For the sample fixture, a question about login points to `login.py`; the evaluator checks whether that file/range appears in the shortlist.

## 4. Design decisions

The implementation shows what is selected, but generally does not record why
the owner selected it. Any rationale below is tied to observable behavior;
conscious comparison with alternatives is **NOT VERIFIED**.

| Decision | Options | What we chose | Why | Evidence in the code or tests (or "no measurement yet") |
|---|---|---|---|---|
| Repository input | GitHub URL, local path, other Git hosts | HTTPS GitHub URL in API; opt-in local path in CLI | Limits accepted URL shape; local paths support fixtures/dev | `ingestion/clone.py`, `app/api.py`, `app/cli.py`, `test_clone.py`, `test_api.py` |
| Chunk boundaries | Syntax-aware, fixed lines | AST for Python, JavaScript and TypeScript in AST mode; fixed windows otherwise/fallback | Preserves supported language structure when parsing succeeds | `chunking/ast_chunker.py`, `chunking/fixed.py`, `test_chunking.py` |
| Vector persistence | Local, hosted, relational vector store | Persistent local ChromaDB | Stores vectors and source metadata on disk | `indexing/store.py`, `test_store.py` |
| Lexical matching | Exact match, BM25, none | BM25 index alongside Chroma | Supports identifiers and file/path terms | `retrieval/bm25.py`, `test_bm25.py` |
| Rank fusion | Vector-only, weighted scores, rank fusion | RRF in the separate hybrid pipeline | Adds vector and BM25 rankings without combining raw scores | `retrieval/hybrid.py`, `test_hybrid.py`; no measured improvement in saved results |
| Reranking | No second stage, cross-encoder | CPU cross-encoder when configured | Scores query/chunk pairs after retrieval | `retrieval/rerank.py`, `test_rerank.py`; no real-model benchmark |
| Related-code context | No graph, graph expansion | Graph builder/helper exists but is not wired into indexing or answering | **NOT VERIFIED**; current call path does not use it | `graph/build.py`, `retrieval/graph_expand.py`, `retrieval/pipeline.py` |
| Answer evidence | Free text, structured citations | JSON answer plus chunk citations requested and parsed | Enables structural/location checks | `generation/prompt.py`, `test_prompt.py`; semantic correctness is not measured |
| Evaluation | File/chunk location metrics, answer-quality scoring | Recall@k, MRR, hit rate at file and chunk levels | Directly compares retrieval with gold locations | `evaluation/metrics.py`, `results/*.json`; historical results only |

## 5. Key settings in `config.py`

Values below are the defaults written in code, not a guarantee about another
machine’s environment. `load_settings` gives process environment values
precedence over `.env`; relative directories resolve under `PROJECT_ROOT`.

| Setting | Default | What it controls / important caveat |
|---|---:|---|
| `PROJECT_ROOT` | Derived from `config.py` | Base for relative directory values. |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama embedding model name. |
| `GENERATION_MODEL` | `qwen2.5-coder:3b` | Ollama chat model used by `answer` and `check_support`. |
| `CHUNK_SIZE` | `800` | Parsed and validated, but current chunkers do not read it. |
| `CHUNK_OVERLAP` | `120` | Must be less than `CHUNK_SIZE`, but current chunkers do not read it; fixed chunker defaults to 10 lines. |
| `DATA_DIR` | `data` | Base local data directory. |
| `SOURCE_DIR` | `data/source` | Trusted base for temporary repository clones. |
| `INDEX_DIR` | `data/index` | Chroma and BM25 persistence directory. |
| `EVALUATION_DIR` | `data/evaluation` | Defined setting; `run_eval.py` currently writes to `results/` by default instead. |
| `CLONE_TIMEOUT_SECONDS` | `120` | Git clone/fetch timeout in seconds. |
| `CLONE_MAX_SIZE_BYTES` | `209715200` (200 MiB) | Maximum accepted repository clone size. |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model name. |
| `RERANKER_SCORE_THRESHOLD` | `0.0` | A positive value enables threshold-based reranking in `answer`; zero disables it. |

**Configuration mismatch:** `.env.example` still sets
`sentence-transformers/all-MiniLM-L6-v2` and `google/flan-t5-small`, which
override current code defaults if copied directly to `.env`. It also omits
`RERANKER_MODEL`. `tests/test_config.py` expects the old model values.

## 6. Testing

`Makefile` defines `make test` as `python -m pytest` and `make lint` as
`python -m ruff check .`. `README.md` recommends installing the development
extra with `make install`; that target runs
`python -m pip install -e ".[dev]"`. On Windows PowerShell, if the package is
not installed in the active interpreter, the source path can be set for a
test run with:

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q
```

In this inspection, plain `python -m pytest -q` failed collection because the
active interpreter could not import packages such as `generation`, `app`, and
`chunking`. With `PYTHONPATH=src`, the suite ran **109 passed, 2 failed, and
1 warning**:

- `tests/test_config.py::test_defaults_are_local_and_project_relative` expects the old embedding and generation defaults.
- `tests/test_run_eval.py::test_run_evaluation_indexes_once_and_saves_aggregates` supplies a benchmark-loader lambda that does not accept the `validate_repositories` keyword now passed by `run_evaluation`.

The tests cover cloning validation, discovery, chunking, embedding request
handling with fakes, Chroma storage, BM25, RRF, prompt parsing, citation
validation, graph extraction/building, API request behavior, support fallback,
and evaluation aggregation. Most model tests use fake clients/models; this
does not test installed Ollama models.

**Not covered or only partially covered**

- No full end-to-end run from GitHub URL through real Ollama embedding, Chroma, answer generation, and UI.
- No tests for `retrieval.graph_expand.expand` or token-budget behavior.
- No dedicated Streamlit UI tests.
- API tests verify retrieval flags are forwarded to a fake `answer`, not that each mode executes.
- No answer-quality, semantic citation-support, performance, memory, or broad-language benchmark.
- The two current failures mean the checked-out suite does not pass as run above.

## 7. Known weaknesses and honest limitations

| Weakness | What the code shows | Improvement to consider |
|---|---|---|
| Small-model answer quality | App defaults to Qwen Coder 3B; no answer-quality benchmark is run. `parse_response_or_fallback` can turn malformed output into “not enough information.” | Evaluate answer quality on reviewed questions and measure refusal/fallback rates before making quality claims. |
| Retrieval modes are unfinished in Q&A | API/UI send flags, but `answer` ignores them. `RetrievalPipeline` has vector/BM25/hybrid/rerank paths separately. | Connect one tested retrieval pipeline to `answer`, then verify each UI mode end to end. |
| Graph mode is unfinished | `index_repo` does not build a graph; pipeline graph flag only logs; expansion has no tests. | Persist a graph for the exact repo/commit, connect expansion, and test that returned chunks are graph-related and within budget. |
| Static call analysis is incomplete | `graph.calls` explicitly cannot resolve dynamic/runtime behavior and reports unknown/ambiguous targets. | Add language/runtime-aware analysis only if needed; keep unresolved edges explicit. |
| Citation status is weaker than its name | API marks a safe relative path “valid”; it does not call `validate_citations` or semantic support checking. | Return model-accepted citations and run file/range/context validation against the indexed commit; expose separate semantic support as an estimate. |
| Token cap is approximate and disconnected | `expand` counts whitespace words, not model tokens, and is not called by answer. | Use the target model tokenizer and enforce the budget in the actual context-building path. |
| Configuration drifts | `.env.example` and `test_config.py` expect models different from `config.py`; chunk-size fields are unused. | Align defaults/tests and wire settings into chunkers, or remove unsupported settings. |
| API state is process-local | `_jobs` and `_repositories` are dictionaries in `app/api.py`. | Persist job/repo state if restart recovery or multiple workers are required. |
| No authentication layer in API | No auth dependency or middleware is defined in `app/api.py`. | Add auth and deployment controls before exposing the API beyond a trusted local environment. |
| Evaluation sample is small and old | Saved artifacts have six answerable cases, were timestamped 2026-10-27, and show low/zero retrieval metrics. | Expand reviewed pinned benchmarks, rerun current configurations, and report uncertainty and failures. |
| Evaluation hides some lookup failures | `_get_chunk_dict_by_id` catches broad exceptions and returns `None`; benchmark loading disables repository-evidence validation in `run_eval`. | Preserve diagnostic errors and validate benchmark evidence in the evaluation run. |

**Small-model quality and over-refusal:** These are risks, not measured
findings. The code does fall back to “not enough information” for malformed
answer JSON, but there is no measured refusal rate or 3B/7B answer comparison.

### README statements that conflict with the code

- `README.md` says models must be installed separately by “whichever local inference implementation is added later.” The current `Embedder` and `answer` already call Ollama’s local HTTP API.
- The README’s statement that tests are for configuration and “future components” is stale: the checked-in `tests/` suite covers implemented indexing, retrieval, graph, API, prompt, and citation code.
- The README says the default diagnostic embedding model is `nomic-embed-text`; `scripts/check_ollama.py` actually sets `nomic-embed-text:latest`. This may be an Ollama tag alias, but that equivalence is **NOT VERIFIED**.
- The README says the default diagnostic chat model is Qwen Coder 7B; that matches `scripts/check_ollama.py`, but it is not the application default. `config.py` sets Qwen Coder 3B for the app.
- The README’s model defaults align with neither `.env.example` nor the current `tests/test_config.py`: the example/test expect Sentence-Transformers MiniLM and Google FLAN-T5, while `config.py` uses Nomic and Qwen.

Other related drift: `config.py` defines `EVALUATION_DIR`, but
`run_eval.py` defaults its output to `results/`.

## 8. Resume-safe claims

Use the qualified wording below; each point is verifiable in the named file.

- “Implemented bounded GitHub cloning with URL validation, temporary directories, timeout, and size checks.” — `src/ingestion/clone.py`
- “Added Python AST-aware chunking with fixed-line fallback and source-line metadata.” — `src/chunking/ast_chunker.py`, `src/chunking/fixed.py`
- “Built a local Ollama embedding client and persistent ChromaDB chunk store with vector-dimension checks.” — `src/indexing/embedder.py`, `src/indexing/store.py`
- “Added a code-aware BM25 index and reciprocal-rank fusion retrieval components.” — `src/retrieval/bm25.py`, `src/retrieval/hybrid.py`
- “Implemented a configurable retrieval pipeline with optional CPU cross-encoder reranking for evaluation.” — `src/retrieval/pipeline.py`, `src/retrieval/rerank.py`
- “Built a NetworkX graph extractor for definitions/imports and Python call/route relationships.” — `src/graph/build.py`, `src/graph/extract.py`, `src/graph/calls.py`, `src/graph/routes.py`
- “Added a citation-constrained prompt parser and a separate source-range validator.” — `src/generation/prompt.py`, `src/generation/validate.py`
- “Created a FastAPI backend and Streamlit UI for repository indexing and Q&A.” — `src/app/api.py`, `src/app/ui.py`

### Do NOT claim yet

- “Hybrid, reranking, and graph modes work end to end in the UI.” The answer function ignores those flags.
- “Graph expansion improves answers.” It is not wired into indexing/answering and has no direct tests or saved graph evaluation.
- “Citations are hallucination-free or semantically verified.” The API labels safe relative paths valid; semantic support is not part of live Q&A.
- “The 3B or 7B model is accurate, faster, or better.” No such comparison is present.
- “The project understands any codebase or every language.” Parsing, graph extraction, and static resolution have bounded support.
- “The full test suite passes.” This run had two failures after setting `PYTHONPATH=src`.
- “The benchmark proves answer quality.” `run_eval.py` evaluates retrieval locations, not generated answers.
- “Production-ready, secure multi-user service.” API auth and durable job state are absent from the checked-in backend.

## 9. Twenty-five interview questions and concise answers

1. **What problem does the project solve?**
   It indexes repository chunks and retrieves code context for developer questions. It is a code-search/Q&A prototype, not a runtime code analyzer.

2. **Walk me through indexing.**
   `index_repo` clones or reads a repository, calls `discover_files`, chunks and embeds files, stores chunks in ChromaDB, and builds BM25 JSON. It marks the collection complete only after both storage steps finish; an index is accepted only when its collection marker and BM25 file both exist. Incomplete collections are replaced on the next indexing attempt.

3. **Why AST chunking?**
   `chunk_python` and `chunk_javascript` use Tree-sitter boundaries for Python, JavaScript and TypeScript definitions. Parse failures fall back to fixed chunks, so syntax structure is not always retained.

4. **How is fixed chunking configured?**
   `chunk_fixed` defaults to 60 lines with 10 lines of overlap. `CHUNK_SIZE` and `CHUNK_OVERLAP` in `config.py` are not currently passed into it.

5. **What metadata does a chunk carry?**
   `Chunk` stores its ID, file, line range, text, and optional language/symbol/context fields. Chroma persists non-`None` fields for later display and conversion.

6. **What does the embedding model do?**
   `nomic-embed-text` converts chunk and question text to vectors through Ollama. Vector dimensions are checked; model quality is **NOT VERIFIED**.

7. **What is ChromaDB’s role?**
   `VectorStore` persists vectors and source metadata and runs nearest-vector queries. Collections are separated by repository, commit, chunker, and embedding model.

8. **Why keep BM25 as well?**
   `BM25Index` can match terms such as function names and paths. It is implemented, but the live `answer` function does not call it.

9. **How does hybrid search combine results?**
   `rrf` combines vector and BM25 ranks using reciprocal-rank scores, with default constant 60. It is used in the retrieval pipeline/evaluation path, not live Q&A.

10. **What does the reranker add?**
    `Reranker` uses a CPU cross-encoder to score each question/chunk pair. The real model’s quality and latency are **NOT VERIFIED**; tests use a fake.

11. **What is in the NetworkX graph?**
    `build_graph` creates file, class, function, and route nodes, with definitions, imports, calls, and handler edges. The checked-in index pipeline does not build it.

12. **Does graph expansion affect answers today?**
    No. `expand` exists in `retrieval.graph_expand`, but neither `answer` nor `RetrievalPipeline` calls it; the pipeline flag only logs.

13. **How does the token budget work?**
    The standalone `expand` helper defaults to 4096 whitespace-separated words and may skip chunks that exceed the cap. It is not an actual model-token count and is not used in live answer generation.

14. **How does the prompt constrain answers?**
    `build_prompt` numbers source chunks, labels repository context untrusted, asks for JSON, and requires inline citation markers for repository claims.

15. **Are citations fully validated?**
    `parse_response` checks model citation IDs and locations against retrieved chunks. `validate_citations` separately checks file/range/context but is not called by the API; semantic support is not guaranteed.

16. **Which local models are used?**
    The application config defaults to `nomic-embed-text` and `qwen2.5-coder:3b`. The diagnostic script defaults to Qwen 7B and Nomic `:latest`; whether they are installed is **NOT VERIFIED**.

17. **Why use a 3B model instead of 7B?**
    The current app config says 3B, while the diagnostic script defaults to 7B and warns about low RAM. The owner’s selection rationale and model comparison are **NOT VERIFIED**.

18. **How does the API handle indexing jobs?**
    `POST /index` returns a UUID and schedules `_run_index`; `GET /status/{job_id}` reads in-memory state, including an error message for failed jobs. Restart recovery is not implemented. `python scripts/delete_index.py --repo psf/requests` lists and, after confirmation, deletes all local vector and BM25 indexes for that repository.

19. **What does the Streamlit UI do?**
    It starts indexing, polls status, sends questions, and renders returned chunks. Its retrieval-mode radio currently forwards flags that `answer` ignores.

20. **What do the evaluation metrics mean?**
    Recall@k measures gold-location coverage in the first k results; MRR measures the first relevant rank; hit rate checks whether any relevant result appears in the first k.

21. **What do the saved results show?**
    The 2026-10-27 AST-vector artifact reports overall file metrics of 1/6 and chunk metrics of zero; AST-BM25 and AST-hybrid artifacts report zeros. These are historical retrieval-only results.

22. **Do those results prove the model answers well?**
    No. `run_eval` calls `RetrievalPipeline.retrieve` and location metrics, not `generation.answer`; answer quality is **NOT VERIFIED** by those artifacts.

23. **What security checks are implemented?**
    Clone URLs are constrained to HTTPS GitHub shapes, Git runs without a shell and with HTTPS-only settings, clone size/time are bounded, discovery filters several secret file names, and citation paths are checked by a standalone helper.

24. **What happened when you ran the tests?**
    Plain pytest could not import `src` packages in the active environment. With `PYTHONPATH=src`, 109 passed and two failed: stale config expectations and a benchmark-loader mock signature mismatch.

25. **What would you improve first?**
    I would connect the tested retrieval pipeline to `answer`, then add end-to-end tests for each mode and ensure API citations use parsed citations plus actual path/range validation. The owner’s priority is **NOT VERIFIED**.

## 10. One-page glossary and five minutes before an interview

### Glossary

| Term | Plain-English meaning |
|---|---|
| AST | A parser’s structured tree of code elements such as functions and classes. |
| BM25 | A method for ranking text by how well its words match the query. |
| Chunk | A piece of a file with content and a source line range. |
| Cross-encoder | A model that scores a query and one candidate text together. |
| Embedding | A list of numbers representing text for similarity comparison. |
| Hybrid retrieval | Combining vector and lexical search results. |
| LLM | A large language model that generates text from a prompt. |
| Metadata | Descriptive fields attached to a chunk, such as path and line range. |
| MRR | Mean reciprocal rank: average reciprocal position of the first relevant result. |
| RRF | Reciprocal-rank fusion: a way to combine ranked lists. |
| Token | A piece of text a language model processes; not always a whole word. |
| Vector database | A store that searches numeric text representations by similarity. |

### Five minutes before an interview

- **Core flow:** `index_repo` → discover → chunk → embed → ChromaDB + BM25; question → vector retrieval → prompt → Ollama chat → parser.
- **Say the model names precisely:** app defaults are `nomic-embed-text` and `qwen2.5-coder:3b`; the diagnostic defaults to `qwen2.5-coder:7b`.
- **Be honest about mode support:** BM25/hybrid/rerank are in the evaluation pipeline; live `answer` remains vector-only. Graph expansion is not wired in.
- **Be precise about citations:** parsed locations are checked against retrieved chunks; API status is weaker; file/context and semantic validation are not called in the live path.
- **Know the current test state:** run `make test` after installing `.[dev]`; this environment’s source-path run had 109 passes and 2 failures.
- **Know the measured results:** only three saved retrieval artifacts exist; their overall scores are low/zero and dated 2026-10-27. No answer-quality result is measured.
- **Security facts:** clone URL restrictions, `shell=False`, HTTPS-only Git, timeout/size limits, and discovery filters. Do not claim API authentication.
- **First improvement:** connect `RetrievalPipeline` and graph/citation validation to the actual answer path, then evaluate on a larger reviewed benchmark.

## Files and evidence inspected

This guide was checked against `src/`, `tests/`, `config.py`, `pyproject.toml`,
`README.md`, `start.ps1`, `Makefile`, `.env.example`, both scripts in
`scripts/`, the benchmark YAML files, `results/ast_vector.json`,
`results/ast_bm25.json`, `results/ast_hybrid.json`, and
`docs/PROJECT_MAP.md`. Generated bytecode caches and unrelated data/model
artifacts were not read. No code was changed.
