import json,sys,time
from evaluation import answers as A
from evaluation.retrieval import load_dataset, original_ids
from policy_copilot.model_answers import PolicyQA
i,n=int(sys.argv[1]),int(sys.argv[2])
corpus,labels=load_dataset(split="development")
labels={**labels,"queries":labels["queries"][i::n]}
from policy_copilot import model_answers as M
orig=M.ServerModel.complete
seen=[]
def show(self,a,b,c):
    t=orig(self,a,b,c)
    if len(seen)<12: print('RAW',M.STEPS.get(a),json.dumps(t)[:200])
    seen.append(1); return t
M.ServerModel.complete=show
qa=PolicyQA(corpus["passages"])
t=time.time()
r=A.evaluate_answers(labels,qa,original_ids(corpus))
r["seconds"]=round(time.time()-t)
json.dump(r,open("shard.json","w"))
print("SHARD",len(r["queries"]),r["seconds"],"s false",r["false_answers"],"unverified",r["unverified_outputs"])
