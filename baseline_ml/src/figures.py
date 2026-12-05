from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from baselines import ROOT, METRICS, NAMES, LABELS
from sklearn.metrics import ConfusionMatrixDisplay

def make_figures():
    plots=ROOT/"results/plots"
    counts=pd.read_csv(ROOT/"results/class_distribution.csv",index_col=0)
    counts.index=LABELS
    ax=counts.plot.bar(rot=15,color=["#e0ae37","#48704b"])
    ax.set_ylabel("Images")
    ax.set_xlabel("Growth stage")
    ax.figure.tight_layout()
    ax.figure.savefig(plots/"class_distribution.png",dpi=150)
    plt.close(ax.figure)
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout="constrained")
    for name,ax in zip(NAMES,axes):
        matrix=pd.read_csv(METRICS/(name+"_confusion.csv"),index_col=0)
        ConfusionMatrixDisplay(matrix.values,display_labels=LABELS).plot(ax=ax,cmap="Greens",colorbar=False,xticks_rotation=40)
        ax.set_title(name)
    fig.savefig(plots/"confusion_matrices.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    make_figures()
