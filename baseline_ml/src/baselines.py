"""Train with validation-only checkpoint selection. Evaluate saved models separately."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT/"shared/split_manifest_70_15_15.csv"
METRICS = ROOT/"results/metrics"
NAMES = ["custom_cnn","resnet50","efficientnet_v2_s"]
LABELS = list(json.loads((ROOT/"shared/class_mapping.json").read_text()).values())
torch.set_num_threads(6)

def network(name, pretrained):
    if name == "custom_cnn":
        layers = []
        channels = 3
        for width in (16,32,64):
            layers.extend([nn.Conv2d(channels,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),nn.MaxPool2d(2)])
            channels = width
        return nn.Sequential(*layers,nn.AdaptiveAvgPool2d((2,2)),nn.Flatten()),256
    if name == "resnet50":
        net=models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        net.fc=nn.Identity()
        return net,2048
    net=models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None)
    net.classifier=nn.Identity()
    return net,1280

def load_images(split,size):
    manifest=pd.read_csv(MANIFEST)
    rows=manifest[manifest.split==split]
    transform=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),
                                  transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    images=[]
    for row in rows.itertuples():
        path=ROOT/"data/raw"/row.path
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row.sha256:
            raise ValueError(f"Changed image: {path}")
        with Image.open(path) as im:
            images.append(transform(ImageOps.exif_transpose(im).convert("RGB")))
    return torch.stack(images),torch.tensor(rows.class_id.to_numpy()),rows

@torch.inference_mode()
def forward_batches(model,inputs):
    model.eval()
    return torch.cat([model(batch) for batch in inputs.split(32)])

def scores(y,p):
    precision,recall,f1,_=precision_recall_fscore_support(y,p,average="macro",zero_division=0)
    return dict(accuracy=accuracy_score(y,p),precision_macro=precision,recall_macro=recall,f1_macro=f1)

def train(name):
    torch.manual_seed(42)
    transfer=name!="custom_cnn"
    size=160 if transfer else 80
    x,y,_=load_images("train",size)
    v,vy,_=load_images("validation",size)
    backbone,width=network(name,transfer)
    head=nn.Linear(width,5)
    model=nn.Sequential(backbone,head)
    if transfer:
        x=forward_batches(backbone,x).clone()
        v=forward_batches(backbone,v).clone()
    learner=head if transfer else model
    optimizer=torch.optim.AdamW(learner.parameters(),lr=.001)
    loss_fn=nn.CrossEntropyLoss()
    history=[]
    best=-1
    for epoch in range(1,(40 if transfer else 16)+1):
        learner.train()
        total=0.
        for idx in torch.randperm(len(y)).split(32):
            batch=x[idx]
            if not transfer and torch.rand(())<.5:
                batch=batch.flip([-1])
            optimizer.zero_grad()
            loss=loss_fn(learner(batch),y[idx])
            loss.backward()
            optimizer.step()
            total+=loss.item()*len(idx)
        logits=forward_batches(learner,v)
        metrics=scores(vy,logits.argmax(1))
        history.append(dict(epoch=epoch,train_loss=total/len(y),val_loss=loss_fn(logits,vy).item(),**metrics))
        if metrics["f1_macro"]>best:
            best=metrics["f1_macro"]
            torch.save(dict(model=name,weights=model.state_dict(),epoch=epoch,size=size,labels=LABELS,
                            manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest()),ROOT/"models"/(name+".pt"))
    pd.DataFrame(history).to_csv(METRICS/(name+"_history.csv"),index=False)
    print(name,"best validation macro F1",round(best,4),flush=True)

def evaluate(name):
    saved=torch.load(ROOT/"models"/(name+".pt"),map_location="cpu",weights_only=True)
    assert saved["manifest_sha256"]==hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    backbone,width=network(name,False)
    model=nn.Sequential(backbone,nn.Linear(width,5))
    model.load_state_dict(saved["weights"])
    x,y,rows=load_images("test",saved["size"])
    start=time.perf_counter()
    prob=forward_batches(model,x).softmax(1)
    elapsed=time.perf_counter()-start
    pred=prob.argmax(1)
    predictions=rows[["image_id","class_id","class_name"]].copy()
    predictions["predicted_id"]=pred.numpy()
    for i,label in enumerate(LABELS):
        predictions[label]=prob[:,i].numpy()
    predictions.to_csv(METRICS/(name+"_predictions.csv"),index=False)
    pd.DataFrame(confusion_matrix(y,pred),index=LABELS,columns=LABELS).to_csv(METRICS/(name+"_confusion.csv"))
    pd.DataFrame(classification_report(y,pred,target_names=LABELS,output_dict=True,zero_division=0)).T.to_csv(METRICS/(name+"_classes.csv"))
    return dict(model=name,epoch=saved["epoch"],images=len(y),correct=int((pred==y).sum()),**scores(y,pred),
                batch_cpu_ms_per_image=1000*elapsed/len(y))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","evaluate"])
    parser.add_argument("model",nargs="?",choices=NAMES)
    args=parser.parse_args()
    if args.action=="train":
        for name in ([args.model] if args.model else NAMES):
            train(name)
    else:
        result=pd.DataFrame([evaluate(name) for name in NAMES])
        result.to_csv(METRICS/"comparison.csv",index=False)
        print(result.to_string(index=False))
