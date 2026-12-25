
from pathlib import Path
from config import load_settings
from indexing.embedder import Embedder
from indexing.store import VectorStore
from indexing.pipeline import _repo_name, _local_commit

settings = load_settings()
db_dir = getattr(settings, "db_dir", Path("data/chroma_db"))

source_path = Path("DevRoom").resolve()
repo = _repo_name("DevRoom")
commit = _local_commit(source_path, None)

print(f"[DEBUG] Target Repo: {repo}")
print(f"[DEBUG] Target Commit: {commit}")

store = VectorStore(
    persist_dir=db_dir,
    repo=repo,
    commit=commit,
    chunker="ast",
    embedding_model="nomic-embed-text"
)

print(f"[DEBUG] Resolved Collection Count: {store.count()}")

embedder = Embedder(settings=settings)
query = "How is the authentication or what is used for authentication?"

if hasattr(embedder, "embed_documents"):
    query_vec = embedder.embed_documents([query])[0]
else:
    query_vec = embedder.embed([query])[0]

results = store.query(vector=query_vec, k=3)

print("\nQuery:", query)
print("=" * 60)
for i, match in enumerate(results, 1):
    meta = match.get("metadata", {})
    file_path = meta.get("file_path", "N/A")
    start_line = meta.get("start_line", "?")
    end_line = meta.get("end_line", "?")
    dist = match.get("distance", 0.0)
    snippet = match.get("document", "")[:200].replace("\n", " ")
    print(f"[{i}] {file_path} (Lines {start_line}-{end_line})")
    print(f"    Distance: {dist:.4f}")
    print(f"    Snippet: {snippet}...\n")

