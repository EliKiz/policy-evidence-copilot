import json,sys,time
from evaluation import answers as A
from evaluation.retrieval import load_dataset, original_ids
from policy_copilot.model_answers import PolicyQA
i,n=int(sys.argv[1]),int(sys.argv[2])
corpus,labels=load_dataset(split="development")
labels={**labels,"queries":[q for q in labels["queries"] if q["id"] in "q109 q111 q113 q126 q128 q129 q130".split()]}
qa=PolicyQA(corpus["passages"])
t=time.time()
r=A.evaluate_answers(labels,qa,original_ids(corpus))
r["seconds"]=round(time.time()-t)
json.dump(r,open("shard.json","w"))
print("SHARD",len(r["queries"]),r["seconds"],"s false",r["false_answers"],"unverified",r["unverified_outputs"])

print("SPREAD",json.dumps([[q["id"],q["answer"]] for q in r["queries"] if q["status"]=="answered"]))
