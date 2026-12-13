"""Official tabm, rtdl_revisiting_models and tabicl modules, CPU only."""
import os
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from .bench_models import SEED

CKPT = "tabicl-classifier-v2-20260212.ckpt"


def build(name,d):
    torch.manual_seed(SEED)
    if name=="TabM":
        from tabm import TabM
        net = TabM.make(n_num_features=d,d_out=1,k=8,n_blocks=2,d_block=64,dropout=.1)
        opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    else:
        from rtdl_revisiting_models import FTTransformer
        net = FTTransformer(n_cont_features=d,cat_cardinalities=[],d_out=1,n_blocks=2,
                            d_block=32,attention_n_heads=4,attention_dropout=.2,ffn_d_hidden=None,
                            ffn_d_hidden_multiplier=1.5,ffn_dropout=.1,residual_dropout=0.)
        opt = torch.optim.AdamW(net.make_parameter_groups(),lr=.0005,weight_decay=.00001)
    return net,opt


class TableNet:
    def __init__(self,net,scaler):
        self.net = net.eval()
        self.scaler = scaler

    @torch.no_grad()
    def predict_proba(self,X):
        z = torch.as_tensor(self.scaler.transform(X),dtype=torch.float32)
        p = torch.cat([self.net(b,None).reshape(len(b),-1).sigmoid().mean(1)
                       for b in z.split(256)]).numpy().astype(float)
        return np.c_[1-p,p]


def train_neural(name,X,y,window):
    torch.set_num_threads(1)
    if name=="TabICLv2":
        from tabicl import TabICLClassifier
        path = Path(os.environ["HF_HOME"])/CKPT
        model = TabICLClassifier(model_path=str(path),checkpoint_version=CKPT,
                                 n_estimators=8,batch_size=4,device="cpu",n_jobs=1,
                                 random_state=SEED,allow_auto_download=True)
        return model.fit(X,y),None

    def train(idx,valid,limit):
        net,opt = build(name,X.shape[1])
        scaler = StandardScaler().fit(X[idx])
        x = torch.as_tensor(scaler.transform(X[idx]),dtype=torch.float32)
        labels = torch.as_tensor(y[idx,None],dtype=torch.float32)
        if valid is not None:
            v = torch.as_tensor(scaler.transform(X[valid]),dtype=torch.float32)
            t = torch.as_tensor(y[valid],dtype=torch.float32)
        best,chosen = np.inf,0
        for epoch in range(1,limit+1):
            net.train()
            for row in torch.randperm(len(x)).split(128):
                opt.zero_grad(set_to_none=True)
                scores = net(x[row],None).reshape(len(row),-1)
                loss = binary_cross_entropy_with_logits(scores,labels[row].expand_as(scores))
                loss.backward()
                opt.step()
            if valid is not None:
                net.eval()
                with torch.no_grad():
                    p = net(v,None).reshape(len(v),-1).sigmoid().mean(1)
                    loss = torch.nn.functional.binary_cross_entropy(p,t).item()
                if loss < best-1e-4:
                    best,chosen = loss,epoch
                if epoch-chosen>=5:
                    break
        return TableNet(net,scaler),chosen

    a,b = window
    chosen=15
    if np.unique(y[a]).size==2 and b.any():
        _,chosen=train(a,b,35)
    estimator,_=train(np.ones(len(y),bool),None,chosen)
    return estimator,chosen
