import json, glob, os

files = sorted(glob.glob("debug/*.json"), key=os.path.getmtime)
path = files[-1]
print("FILE:", path)
data = json.load(open(path, encoding="utf-8"))

print("\n== PARTS OF THE TRACE (name, type, size) ==")
for k, v in data.items():
    print(f"{k}: {type(v).__name__}, {len(json.dumps(v, ensure_ascii=False))} chars")

print("\n== WHERE DO THESE WORDS APPEAR? ==")
needles = ["y-websocket", "WebsocketProvider", "Yjs"]
hits = []
def find(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items():
            find(v, f"{p}.{k}")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            find(v, f"{p}[{i}]")
    elif isinstance(d, str):
        for n in needles:
            if n in d:
                hits.append(f"'{n}' found in {p}")
find(data)
print("\n".join(hits[:25]) if hits else "NOT FOUND ANYWHERE")

print("\n== SHORT PARTS (answer / output) ==")
for k, v in data.items():
    if any(w in k.lower() for w in ("raw", "final", "answer", "output")):
        print("---", k)
        print(str(v)[:800])