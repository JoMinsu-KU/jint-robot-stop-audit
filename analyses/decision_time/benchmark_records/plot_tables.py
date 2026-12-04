"""Plot the paired local tabletop results from the CSVs used by recount.py."""
from collections import Counter
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main(out):
    runs={}
    for name in ("direct_assignment", "evaluator_restoration"):
        with (Path(__file__).parent/f"{name}.csv").open(encoding="utf8",newline="") as f:
            runs[name]=[r for r in csv.DictReader(f) if r['split']=='error']
    colors=("#196a70","#aa4b36")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"pdf.fonttype":42,
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False})
    fig,axs=plt.subplots(1,2,figsize=(7.65,3.15))
    legs=[]
    for panel,(field,levels,title) in enumerate([
        ("group",list("ABCDE"),"(a) Recovery group"),
        ("unsorted",list("1234"),"(b) Objects outside target")]):
        ax=axs[panel]
        for ci,(controller,key) in enumerate([("Reference","rule_complete"),("Policy","b1_complete")]):
            for ri,(restore,rows) in enumerate(runs.items()):
                vals=[]; ticks=[]
                for level in levels:
                    cases=[r for r in rows if r[field]==level]
                    vals.append(100*sum(r[key]=="True" for r in cases)/len(cases))
                    ticks.append(f"{level} ({len(cases)})")
                x=np.arange(len(levels))+(ci-.5)*.21+(ri-.5)*.10
                artist=ax.scatter(x,vals,s=43,marker="o" if ri==0 else "D",
                     facecolors="white" if ri==0 else colors[ci],edgecolors=colors[ci],linewidths=1.05,zorder=3)
                if panel==0:legs.append((artist,controller+" / "+("direct" if ri==0 else "evaluator")))
        ax.set_xticks(range(len(levels)),ticks);ax.set_ylim(-4,105);ax.set_yticks([0,25,50,75,100]);ax.set_xlim(-.45,len(levels)-.55)
        ax.grid(axis="y",alpha=.25);ax.set_title(title,loc="left",fontweight="bold")
    axs[0].set_ylabel("Local task completion (%)")
    fig.legend([l[0] for l in legs],[l[1] for l in legs],ncol=2,loc="lower center",frameon=False)
    fig.subplots_adjust(left=.075,bottom=.32,wspace=.22,right=.985,top=.89)
    fig.savefig(out/"public_recovery.pdf",bbox_inches="tight");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(7.7,3.28))
    labels=["Goal","Stop","Steps","Calls"]
    terms=['first_success','stop','step_budget','call_budget']
    for ax,(name,key) in zip(axs,[("Tabletop reference controller","rule_term"),("Transferred policy","b1_term")]):
        after={r["index"]:r for r in runs['evaluator_restoration']}
        counts=Counter((r[key],after[r['index']][key]) for r in runs['direct_assignment'])
        mat=np.array([[counts[a,b] for b in terms] for a in terms]); assert mat.sum()==240
        ax.imshow(mat,cmap='Blues',vmin=0,vmax=150)
        for (i,j),cnt in np.ndenumerate(mat):
            ax.text(j,i,str(cnt),ha="center",va="center",color="white" if cnt>=85 else "#162434",fontsize=9)
        ax.set_xticks(range(4),labels);ax.set_yticks(range(4),labels);ax.set_xlabel("Evaluator restoration")
        ax.set_title(name,loc='left',fontsize=10,fontweight="bold")
    axs[0].set_ylabel("Direct assignment")
    fig.tight_layout();fig.savefig(out/"public_endpoint_transitions.pdf",bbox_inches="tight");plt.close(fig)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
