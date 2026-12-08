import json, glob, os
p = sorted(glob.glob("debug/*.json"), key=os.path.getmtime)[-1]
d = json.load(open(p, encoding="utf-8"))
for k in ("retrieval_mode", "validation", "citation_validation", "support_check", "final_answer"):
    print(k, "=", json.dumps(d[k], ensure_ascii=False))
    