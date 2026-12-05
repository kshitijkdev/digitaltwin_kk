"""Fine-tune the final Swin-T block and export shared-test predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import torch
from torch import nn
from torchvision import models, transforms
from PIL import ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_ml/src"))
from baselines import MANIFEST, LABELS, load_images, scores

SIZE = 160
CHECKPOINT = ROOT / "models/swin_t.pt"
RESULTS = ROOT / "results"
def make_model(pretrained=False):
    model = models.swin_t(weights=models.Swin_T_Weights.DEFAULT if pretrained else None)
    model.head = nn.Linear(model.head.in_features, len(LABELS))
    return model

def fingerprint():
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()

def train():
    torch.manual_seed(42)
    model = make_model(True)
    # Cache the output immediately before the final transformer block.
    prefix = nn.Sequential(*list(model.features.children())[:-1], model.features[-1][0]).eval()
    tail = nn.Sequential(model.features[-1][1], model.norm, model.permute,
                         model.avgpool, model.flatten, model.head)
    def features(split):
        images, labels, _ = load_images(split, SIZE)
        with torch.no_grad():
            return torch.cat([prefix(batch) for batch in images.split(16)]), labels
    x,y = features("train")
    v,vy = features("validation")
    optimizer = torch.optim.AdamW([
        {"params":model.features[-1][1].parameters(),"lr":3e-5},
        {"params":model.norm.parameters(),"lr":3e-5},
        {"params":model.head.parameters(),"lr":5e-4}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=12)
    history=[]
    best=-1
    for epoch in range(1,13):
        tail.train()
        for idx in torch.randperm(len(y)).split(32):
            optimizer.zero_grad()
            nn.functional.cross_entropy(tail(x[idx]),y[idx]).backward()
            optimizer.step()
        scheduler.step()
        tail.eval()
        with torch.no_grad():
            pred=torch.cat([tail(batch) for batch in v.split(32)]).argmax(1)
        metrics=scores(vy,pred)
        history.append(dict(epoch=epoch,**metrics))
        if metrics["f1_macro"]>best:
            best=metrics["f1_macro"]
            torch.save(dict(weights=model.state_dict(),epoch=epoch,labels=LABELS,
                            size=SIZE,manifest=fingerprint()),CHECKPOINT)
        print(epoch,round(metrics["f1_macro"],4),flush=True)
    pd.DataFrame(history).to_csv(RESULTS/"validation.csv",index=False)

def load_classifier():
    saved=torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    model=make_model()
    model.load_state_dict(saved["weights"])
    return model.eval(),saved

@torch.inference_mode()
def predict_stage(image):
    model,saved=load_classifier()
    transform=transforms.Compose([transforms.Resize((SIZE,SIZE)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    rgb=ImageOps.exif_transpose(image).convert("RGB")
    prob=model(transform(rgb).unsqueeze(0)).softmax(1)[0]
    idx=int(prob.argmax())
    return dict(stage_id=idx,stage_name=saved["labels"][idx],confidence=float(prob[idx]))

@torch.inference_mode()
def evaluate():
    from compare_shared_test import compare
    model,saved=load_classifier()
    assert saved["manifest"]==fingerprint()
    x,y,rows=load_images("test",SIZE)
    pred=torch.cat([model(batch) for batch in x.split(16)]).argmax(1)
    output=rows[["image_id","class_id"]].copy()
    output["predicted_id"]=pred.numpy()
    path=RESULTS/"test_predictions.csv"
    output.to_csv(path,index=False)
    table=compare(path,"swin_t")
    table.to_csv(RESULTS/"team_comparison.csv",index=False)
    print(table.to_string(index=False))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","evaluate"])
    if parser.parse_args().action=="train":
        train()
    else:
        evaluate()
