import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
out=Path(__file__).resolve().parent
fig=plt.figure(figsize=(10,4.85),facecolor="white")
ink="#132f42"; gray="#43596b"; teal="#006d68"; amber="#a4480b"
def txt(x,y,t,size=10,c=ink,w="normal",**kw):
    fig.text(x,y,t,fontsize=size,color=c,fontweight=w,va="center",**kw)
txt(.02,.934,"Calibration raises precision and reduces recall",18,w="bold")
txt(.02,.858,"AVerImaTeC development set   /   152 claims   /   5 training seeds   /   Expected-F1 selection",10.5,gray)
for x,c,m,t in [(.03,amber,'o','Uncalibrated   ·   9.93 items per claim'),(.525,teal,'s','Calibrated   ·   3.20 items per claim')]:
    fig.add_artist(Line2D([x],[.768],linestyle="none",marker=m,ms=8,color=c,transform=fig.transFigure))
    txt(x+.017,.768,t,11,c,"bold")
for i, (label,vals) in enumerate([('Precision',[(3.06,11.98),(4.71,8.08)]),('Recall',[(16.14,12.14),(17.03,9.05)]),('F1',[(4.97,10.29),(3.81,3.48)])]):
    x=.208+i*.265
    ax=fig.add_axes([x,.295,.233,.295])
    ax.set(xlim=(-.8,20.8),ylim=(-.55,1.55),xticks=[0,10,20],xticklabels=['0','10','20%'],yticks=[])
    ax.tick_params(axis='x',labelsize=9,colors=gray,length=0,pad=5)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True); ax.grid(axis='x',color="#dce3e7",lw=.8)
    txt(x+.1165,.658,label,12,w="bold",ha="center")
    for j,(u,c) in enumerate(vals):
        y=1-j
        ax.plot([u,c],[y+.115,y-.115],color='#9eafb9',lw=1.5,zorder=2)
        for val,color,mark,sign in [(u,amber,'o',1),(c,teal,'s',-1)]:
            yy=y+sign*.115
            ax.plot(val,yy,marker=mark,ms=7,color=color,mec="white",mew=.6,zorder=4)
            ax.annotate(f'{val:.2f}',(val,yy),xytext=(0,sign*10),textcoords='offset points',color=color,fontsize=10,ha='center',va='center',weight="bold")
txt(.02,.513,"Exact source",11,w="bold")
txt(.02,.373,"Semantic match",11,w="bold")
txt(.02,.332,"Gemma-3-27B",9.5,gray)
fig.add_artist(Line2D([.02,.971],[.207,.207],color="#bac9d1",lw=.8,transform=fig.transFigure))
txt(.02,.149,"Exact-source F1 rose by 5.32 percentage points (adjusted interval +2.21 to +8.85).",10.5,w="bold")
txt(.02,.093,"Semantic F1 is descriptive. The selected sets contained only text and differed in size, so the comparison",9.7,gray)
txt(.02,.05,"cannot isolate the effect of calibration at a fixed evidence budget. All scores are percentages.",9.7,gray)
fig.savefig(out/'selection.png',dpi=160)
fig.savefig(out/'selection.svg')
