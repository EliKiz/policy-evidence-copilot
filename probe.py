import json
from policy_copilot import model_answers as M
from evaluation.retrieval import load_dataset
orig=M.ServerModel.complete
def show(self,i,d,l):
    t=orig(self,i,d,l); print("RAW",M.STEPS.get(i),l,json.dumps(t)); return t
M.ServerModel.complete=show
corpus,labels=load_dataset(split="development")
qa=M.PolicyQA(corpus["passages"])
for q in labels["queries"][::9]:
    r=qa.answer(q["question"]); print("RES",q["id"],r["status"],r.get("reason"))
