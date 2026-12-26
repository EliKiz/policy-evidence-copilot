import json,sys,time
from evaluation import answers as A
from evaluation.retrieval import load_dataset, original_ids
from policy_copilot.model_answers import PolicyQA
i,n=int(sys.argv[1]),int(sys.argv[2])
corpus,labels=load_dataset(split="development")
labels={**labels,"queries":labels["queries"][i::n]}
qa=PolicyQA(corpus["passages"])
t=time.time()
r=A.evaluate_answers(labels,qa,original_ids(corpus))
r["seconds"]=round(time.time()-t)
json.dump(r,open("shard.json","w"))
print("SHARD",len(r["queries"]),r["seconds"],"s false",r["false_answers"],"unverified",r["unverified_outputs"])
