import glob,json,collections
from evaluation.coverage import audit
from evaluation.retrieval import load_dataset
_,L=load_dataset(split="development"); order=[q["id"] for q in L["queries"]]
g=collections.defaultdict(list)
for f in sorted(glob.glob("parts/*/shard.json")): g[f.split("/")[1].rsplit("--",1)[0]].append(json.load(open(f)))
for m,parts in g.items():
    rows={q["id"]:q for p in parts for q in p["queries"]}
    if set(rows)!=set(order): print("RESULT",m,"INCOMPLETE",len(rows)); continue
    r={**parts[0],"queries":[rows[i] for i in order]}; c=audit(r)
    print("RESULT",json.dumps({"model":m,"complete_exact":c["complete_with_exact_sources"],"of":c["answerable"],"complete":c["complete"],"incomplete_answers":len(c["incomplete_answers"]),"false":[q["id"] for q in r["queries"] if not q["relevant_ids"] and q["status"]=="answered"],"negatives":sum(not q["relevant_ids"] for q in r["queries"]),"unverified":sum(q["status"]=="unverified" for q in r["queries"]),"status":dict(collections.Counter(q["status"] for q in r["queries"] if q["relevant_ids"])),"machine_seconds":sum(p["seconds"] for p in parts)}))
