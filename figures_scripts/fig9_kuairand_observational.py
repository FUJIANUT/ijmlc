"""Figure 9: Natural-variable observational case study on KuaiRand-Pure."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prism.plotting import LABELS, PALETTE, add_panel_label, configure_nature_style


def draw(out_dirs: list[Path]) -> None:
    configure_nature_style()
    in_dir = ROOT / "results" / "07_kuairand_observational"
    daily = pd.read_csv(in_dir / "daily_policy_mix.csv").sort_values("date")
    res20 = pd.read_csv(in_dir / "observational_results.csv")
    res20 = res20[res20["min_n"] == 20]

    fig=plt.figure(figsize=(7.08,3.34))
    grid=fig.add_gridspec(1,4,width_ratios=(1.2,.94,1.02,1.02),wspace=.13)
    ax=fig.add_subplot(grid[0])
    days=[f"{str(d)[4:6]}/{str(d)[6:8]}" for d in daily["date"]]
    x=np.arange(len(days))
    ax.axvspan(-.45,5.45,color="#0072B2",alpha=.09,lw=0)
    ax.axvspan(10.55,13.45,color="#008466",alpha=.10,lw=0)
    ax.plot(x,daily["personalized_share"],"o-",ms=3.4,lw=1.55,color="#B94C00",label="Personalized share")
    ax.plot(x,daily["ctr"],"s--",ms=3.4,lw=1.45,color="#0072B2",label="Click rate")
    ax.text(2.5,.51,"Source",ha="center",color="#006FA6",fontsize=8.3)
    ax.text(12,.51,"Target",ha="center",color="#007665",fontsize=8.3)
    ax.set_ylim(.08,.55)
    ax.set_xlim(-.55,16.5)
    ticks=[0,5,10,16]
    ax.set_xticks(ticks,labels=[days[i] for i in ticks])
    ax.set_ylabel("Fraction of impressions")
    ax.set_xlabel("Date in 2022")
    ax.set_title("Daily exposure and clicks",pad=7)
    ax.legend(frameon=False,fontsize=8.3,loc="upper right",bbox_to_anchor=(1.04,.89),handlelength=1.3)
    ax.grid(axis="y")
    add_panel_label(ax,"a",x=-.25)
    order=["Use-Mixed","Action-Augmented","Drop-Mixed","Drop+L","IW-Ridge","CORAL-Ridge",
           "EnvNorm-Ridge","CORAL-All","IW-All","Source-PRISM","PRISM-linear","PRISM+L"]
    for idx,(design,ttl,let) in enumerate([("temporal_shift","Temporal split","b"),
                                          ("exposure_regime_split","Exposure split","c")]):
        ax=fig.add_subplot(grid[2+idx])
        tab=res20[res20["design"]==design].set_index("method")
        ax.axvline(tab.loc["Use-Mixed","target_mse"]*100,ls="--",lw=1,color="#B94C00")
        for y,m in enumerate(order):
            row=tab.loc[m]
            lo,val,hi=[row[c]*100 for c in ("ci_lo","target_mse","ci_hi")]
            col=PALETTE[m] if m in ("Use-Mixed","PRISM-linear","PRISM+L","Source-PRISM") else "#4F6778"
            mk={"PRISM-linear":"o","PRISM+L":"P","Source-PRISM":"^","Use-Mixed":"s"}.get(m,"D")
            ax.errorbar(val,y,xerr=[[val-lo],[hi-val]],fmt=mk,ms=4.4,capsize=2.2,color=col,lw=1.2)
        ax.set_yticks(range(len(order)),labels=[LABELS[m] for m in order] if idx==0 else [])
        ax.tick_params(axis="y",length=0,pad=5)
        ax.set_ylim(len(order)-.4,-.6)
        ax.set_xlim(.63,1.78)
        ax.set_xticks([.8,1.2,1.6])
        ax.set_xlabel(r"MSE ($\times 10^{-2}$)")
        ax.set_title(ttl,pad=7)
        ax.grid(axis="both")
        add_panel_label(ax,let,x=-.09,y=1.066)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"kuairand_observational.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
