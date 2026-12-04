"""Plot observed losses, BPB and provisional QA results, without retraining."""
from pathlib import Path
from shared import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    figdir=HERE/"results/figures"
    figdir.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4),dpi=160)
    for budget,axis in zip(("25M","50M"),axes):
        for size,color in (("S","#2a6fbb"),("L","#c64c42")):
            for seed,style in zip(SEEDS,("-","--",":")):
                run=RUNS/f"{size}_{budget}_seed{seed}"
                log=rows(run/"base/steps.jsonl")
                means=[sum(r["loss"] for r in log[i:i+100])/len(log[i:i+100]) for i in range(0,len(log),100)]
                x=[min(i+100,len(log))*8192/1e6 for i in range(0,len(log),100)]
                axis.plot(x,means,color=color,linestyle=style,alpha=.75,label=f"{size} seed {seed}")
        axis.set_title(f"General pretraining {budget}")
        axis.set_xlabel("Prediction targets (million)")
        axis.set_ylabel("Train CE (up to 100-step mean)")
        axis.grid(alpha=.2);axis.legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/"pretraining_loss.png");plt.close(fig)
    metrics=read(HERE/"results/metrics.json")
    fig,ax=plt.subplots(figsize=(9,4),dpi=160)
    for size,color,offset in (("S","#2a6fbb",-.18),("L","#c64c42",.18)):
        for i,seed in enumerate(SEEDS):
            v=[metrics[f"{size}_{b}_seed{seed}"]["support"]["correct"]/120*100 for b in ("25M","50M")]
            ax.plot([j+offset for j in range(2)],v,marker=("o","s","^")[i],linestyle=("-","--",":")[i],color=color,alpha=.75,label=f"{size} seed {seed}")
    ax.set_xticks([0,1],["25M","50M"]);ax.set_ylabel("Complete correctness (%)")
    ax.set_title("New research questions, AI provisional review")
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(figdir/"qa_budget_size.png");plt.close(fig)
    costs=read(HERE/"results/costs.json")
    fig,axes=plt.subplots(1,3,figsize=(12,4),dpi=160)
    for topic,ax in zip(("general","ai","embodied"),axes):
        for size,color,offset in (("S","#2a6fbb",-.13),("L","#c64c42",.13)):
            vals=[np.mean([costs[f"{size}_{b}_seed{s}"]["base"]["lm"]["summary"][topic]["bpb"] for s in SEEDS]) for b in ("25M","50M")]
            ax.plot([0+offset,1+offset],vals,color=color,marker="o",label=size)
        ax.set_xticks([0,1],["25M","50M"]);ax.set_title(topic);ax.set_ylabel("Base test bits/byte")
        ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(figdir/"base_lm.png");plt.close(fig)

if __name__=="__main__":
    main()
