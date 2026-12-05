from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
def prepare():
    data = pd.read_csv(ROOT/"shared/split_manifest.csv",keep_default_na=False)
    eligible = data[data.split.isin(["train","validation","test"])]
    rng = np.random.default_rng(42)
    for _, stage in eligible.groupby("stage"):
        groups = stage.groupby("group").size()
        target = np.array([.70,.15,.15])*len(stage)
        remaining = target.copy()
        for group,size in groups.iloc[rng.permutation(len(groups))].sort_values(ascending=False,kind="stable").items():
            fold = np.argmax(remaining)
            data.loc[stage.index[stage.group==group],"split"] = ["train","validation","test"][fold]
            remaining[fold] -= size
    active=data[data.split.isin(["train","validation","test"])]
    assert active.groupby("group").split.nunique().max()==1 and active.pixel_hash.is_unique
    data.to_csv(ROOT/"shared/split_manifest_70_15_15.csv",index=False)
    print(pd.crosstab(active.class_name,active.split))
if __name__=="__main__":
    prepare()

