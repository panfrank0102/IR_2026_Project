import json, sys, math, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,'.')
from scripts.train_reranker import FEATURES, add_derived, query_normalize
from ir2026 import read_jsonl

def load(path):
    D=json.loads(Path(path).read_text(encoding='utf-8'))
    for item in D: add_derived(item['features'])
    return D

def score_rows(rows, coef, bias):
    X=query_normalize(rows,FEATURES); return X@coef+bias

def train(D, l2, lr, epochs, seed=0, noise=0.0):
    f=len(FEATURES); coef=np.zeros(f); bias=0.0
    batches=[]
    for item in D:
        rows=item['features']
        X=query_normalize(rows,FEATURES)
        pos=np.array([r['y_gold'] for r in rows],dtype=float)
        if pos.sum()==0: continue
        target=pos/pos.sum()
        batches.append((X,target))
    m=np.zeros(f);v=np.zeros(f);mb=0.;vb=0.;b1=0.9;b2=0.999;eps=1e-8
    for it in range(1,epochs+1):
        gw=np.zeros(f); gb=0.0; loss=0.0
        for X,target in batches:
            s=X@coef+bias
            s=s-s.max()
            e=np.exp(s); p=e/e.sum()
            loss += -math.log(max(1e-12,float((p*target).sum())))
            err=p-target
            gw += X.T@err
            gb += err.sum()
        gw=gw/len(batches)+l2*coef; gb=gb/len(batches)
        m=b1*m+(1-b1)*gw; v=b2*v+(1-b2)*(gw*gw)
        mb=b1*mb+(1-b1)*gb; vb=b2*vb+(1-b2)*(gb*gb)
        mh=m/(1-b1**it); vh=v/(1-b2**it); mbh=mb/(1-b1**it); vbh=vb/(1-b2**it)
        coef -= lr*mh/(np.sqrt(vh)+eps)
        bias -= lr*mbh/(np.sqrt(vbh)+eps)
        if it%200==0: print('it',it,'loss',round(loss/len(batches),4))
    return coef,bias

def ev(D, coef, bias, labels):
    hit=hit1=hit5=0; ev=0; n=len(D)
    for item in D:
        s=score_rows(item['features'],coef,bias); idx=np.argsort(-s)[:10]
        ids=[item['features'][i]['id'] for i in idx]
        g=set(labels[item['id']]['gold_doc_ids']); e=set(labels[item['id']]['evidence_doc_ids'])
        hit+=bool(set(ids)&g);hit1+=bool(set(ids[:1])&g);hit5+=bool(set(ids[:5])&g);ev+=len(set(ids)&e)/len(e)
    return hit/n,hit5/n,ev/n

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--l2',type=float,default=0.001); p.add_argument('--epochs',type=int,default=1000); p.add_argument('--lr',type=float,default=0.05); p.add_argument('--save',default=None)
    a=p.parse_args()
    tr=load('output/features_v2_train.json'); dv=load('output/features_v2_dev.json')
    tl={x['id']:x for x in read_jsonl('datas/train_labels.jsonl')}; dl={x['id']:x for x in read_jsonl('datas/dev_labels.jsonl')}
    coef,bias=train(tr,a.l2,a.lr,a.epochs)
    print('TRAIN',ev(tr,coef,bias,tl)); print('DEV',ev(dv,coef,bias,dl)); print('bias',bias)
    print('coef',dict(zip(FEATURES,[round(float(x),3) for x in coef])))
    if a.save: Path(a.save).write_text(json.dumps({'features':FEATURES,'coef':coef.tolist(),'bias':bias,'l2':a.l2,'epochs':a.epochs},indent=2),encoding='utf-8')
