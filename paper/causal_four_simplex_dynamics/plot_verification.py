"""Render PDF figures and a LaTeX table from the numeric verification ledger."""
import itertools
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Wedge

ROOT = Path(__file__).resolve().parent
(ROOT / "figures").mkdir(parents=True, exist_ok=True)
p = json.loads((ROOT/"data"/"hinge_dynamics.json").read_text())
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"stix",
                     "font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"ps.fonttype":42})
blue, green, red, ochre = "#2365a2","#279177","#aa3d43","#b87a20"

fig, axes = plt.subplots(1,2,figsize=(8,3.35),layout="constrained")
ax=axes[0]
n=4
angles=np.linspace(0,360-42,n+1)
for i,(a,b) in enumerate(itertools.pairwise(angles)):
    ax.add_patch(Wedge((0,0),1,a,b,facecolor=[blue,green][i%2],alpha=.18,
                       edgecolor="#345064",linewidth=1.2))
    ang=np.deg2rad((a+b)/2)
    ax.text(.64*np.cos(ang),.64*np.sin(ang),rf"$\sigma_{i}$",ha="center",va="center")
for i,a in enumerate(angles):
    v=np.array([np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))])
    ax.plot([0,v[0]],[0,v[1]],color="#345064",lw=1)
    s=r"$a_0$" if i==0 else (r"$a'_0$" if i==n else rf"$a_{i}$")
    ax.text(*(1.13*v),s,ha="center",va="center")
ax.add_patch(Arc((0,0),1.64,1.64,theta1=angles[-1],theta2=360,color=red,lw=2))
mid=np.deg2rad(339)
ax.text(.95*np.cos(mid),.95*np.sin(mid),r"$\epsilon$",color=red,ha="center")
ax.scatter([0],[0],s=25,c="#182835",zorder=3)
ax.text(-.11,-.17,r"$h$",ha="right",va="top")
ax.set_title("(a) Developed normal plane",loc="left",fontweight="bold")
ax.set_aspect("equal")
ax.set_xlim(-1.36,1.43)
ax.set_ylim(-1.18,1.25)
ax.axis("off")
ax=axes[1]
pts=np.array([[.95,0],[0,.95],[-.95,0],[0,-.95]])
for i in range(4):
    j=(i+1)%4
    clr=red if i==3 else "#526d7e"
    ax.add_patch(FancyArrowPatch(pts[i],pts[j],arrowstyle="-|>",mutation_scale=11,
                                 color=clr,lw=1.8,shrinkA=17,shrinkB=17))
    m=(pts[i]+pts[j])/2
    offset=.13*m/np.linalg.norm(m)
    ax.text(*(m+offset),r"$U(\epsilon)$" if i==3 else r"$\mathbf{1}$",color=clr,
            ha="center",va="center")
for i,pt in enumerate(pts):
    ax.add_patch(Circle(pt,.17,facecolor="#ebf3f6",edgecolor=blue,lw=1.5,zorder=4))
    ax.text(*pt,rf"$\sigma_{i}$",ha="center",va="center",zorder=5)
ax.text(0,0,"dual cycle",ha="center",va="center",color="#526d7e")
ax.set_title("(b) Matter transport",loc="left",fontweight="bold")
ax.set_aspect("equal")
ax.set_xlim(-1.35,1.35)
ax.set_ylim(-1.27,1.27)
ax.axis("off")
fig.savefig(ROOT/"figures"/"star_geometry.pdf",bbox_inches="tight")
plt.close(fig)

fig,axs=plt.subplots(2,2,figsize=(8.7,6.6),layout="constrained")
ax=axs[0,0]
for i,k in enumerate((-1,0,1)):
    vals=[next(a["coupled"]["deficit"] for a in p["comparisons"]
               if a["n"]==n and a["kappa"]==k and a["reference"]==0) for n in (3,4,5)]
    ax.bar(np.arange(3)+(i-1)*.23,vals,.22,label=[r"Lorentzian",r"Carroll",r"Euclidean"][i],
           color=[blue,green,ochre][i])
ax.set_xticks(np.arange(3),["3","4","5"])
ax.set_xlabel("Ring sites")
ax.set_ylabel(r"Deficit $\epsilon_*$")
ax.set_title("(a) Coupled curvature",loc="left",fontweight="bold")
ax.legend(frameon=False,fontsize=8,loc="upper left")
ax=axs[0,1]
ticks_b=np.array([],dtype=float)
for sign,mark,clr in [(-1,"o",blue),(1,"s",ochre)]:
    sc=next(a for a in p["scans"] if a["n"]==3 and a["sign"]==sign)
    c=np.array([x["speed"] for x in sc["controlled"]])
    ticks_b=np.union1d(ticks_b,c)
    for j,key in enumerate(["deficit_residual","rim_edge_residual"]):
        ax.loglog(c,[x[key] for x in sc["controlled"]],marker=mark,ms=4,
                  ls=["-","--"][j],color=clr,label=(r"$|\Delta\epsilon|$" if j==0 else r"$\|\Delta s\|$")+
                  (" (L)" if sign<0 else " (E)"))
ax.loglog(ticks_b,.29/ticks_b**2,":",color="#555555",label=r"$c^{-2}$")
ax.set_xticks(ticks_b,[str(int(x)) for x in ticks_b])
ax.set_xlabel(r"Contraction $c$")
ax.set_ylabel("Absolute residual")
ax.set_title("(b) Controlled convergence",loc="left",fontweight="bold")
ax.legend(frameon=False,fontsize=8,ncol=2)
ax=axs[1,0]
ticks_c=np.array([],dtype=float)
for n,clr in [(3,blue),(4,red)]:
    sc=next(a for a in p["scans"] if a["n"]==n and a["sign"]==-1)
    c_ctrl=np.array([x["speed"] for x in sc["controlled"]])
    c_nv=np.array([x["speed"] for x in sc["naive"]])
    ticks_c=np.union1d(ticks_c,np.union1d(c_ctrl,c_nv))
    ax.semilogx(c_ctrl,[x["deficit"] for x in sc["controlled"]],"o-",ms=4,color=clr,label=f"{n}: controlled")
    nv=np.array([np.nan if x["deficit"] is None else x["deficit"] for x in sc["naive"]])
    ax.semilogx(c_nv,nv,"s--",color=clr,ms=4,label=f"{n}: naive")
    fail=[x["speed"] for x in sc["naive"] if x["deficit"] is None]
    if fail:
        ax.scatter(fail,[3.55]*len(fail),marker="x",s=45,color=clr,label="Domain failure")
ax.set_xticks(ticks_c,[str(int(x)) for x in ticks_c])
ax.set_xlabel(r"Contraction $c$")
ax.set_ylabel(r"Deficit $\epsilon_*$")
ax.set_title("(c) Unrescaled departure",loc="left",fontweight="bold")
ax.legend(frameon=False,fontsize=7.6,ncol=1,loc="center right")
ax.set_ylim(-.05,4.05)
ax=axs[1,1]
for n,clr,marker in [(3,green,"o"),(4,red,"s")]:
    a=next(a for a in p["weak_coupling"] if a["kappa"]==0 and a["n"]==n)
    w=np.array([r["alpha"] for r in a["rows"]])
    ax.loglog(w,[r["rim_linear_error"] for r in a["rows"]],marker=marker,ms=4,color=clr,label=f"{n} sites")
ax.loglog(w,2*w*w,":",color="#555555",label=r"$\alpha_M^2$")
ax.set_xlabel(r"Matter weight $\alpha_M$")
ax.set_ylabel("Linear-response rim error")
ax.set_title("(d) Weak-matter response",loc="left",fontweight="bold")
ax.legend(frameon=False,fontsize=8)
for ax in axs.flat:
    ax.grid(alpha=.15,which="major")
fig.savefig(ROOT/"figures"/"hinge_dynamics.pdf",bbox_inches="tight")
plt.close(fig)

table=[r"\begin{table}[htbp]",r"\centering",
       r"\caption{Naive near-flat roots on the Lorentzian side. The predicted",
       r"coefficient is $a_n/\chi_n$; the measured column uses $c=256$.",
       r"The Morse index refers to the rim Hessian, not the focusing operator.}",
       r"\label{tab:local}",r"\begin{tabular}{rrrrrr}",r"\toprule",
       r"$n$ & Predicted & $c\epsilon$ ($c=64$) & $c\epsilon$ ($c=256$) & $\lambda_{\min}$ ($c=256$) & Index\\",r"\midrule"]
for n in (3,4,5):
    a,b=[next(r for r in p["naive_local"] if r["n"]==n and r["speed"]==c) for c in (64,256)]
    hs=b["hessian_eigenvalues"]
    table.append(f"{n} & {b['predicted_slope']:.6f} & {a['measured_slope']:.6f} & {b['measured_slope']:.6f} & {hs[0]:.6f} & {sum(v<0 for v in hs)} \\\\")
table.extend([r"\bottomrule",r"\end{tabular}",r"\end{table}"])
(ROOT/"data"/"local_roots_table.tex").write_text("\n".join(table)+"\n")
