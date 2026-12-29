import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=[json.load(open(f'results/r{i}.json')) for i in range(20)]
g=lambda s,t,k:np.array([r[s][t][k] for r in R])
names=[('mean','Training mean','C'),('idw','IDW','C'),('knn','$k$-NN','C'),('nwkr','Kernel regression (NW)','C'),('krr_coords','Kernel ridge','C'),
('krr_raw','Kernel ridge','F'),('gbdt_raw','Gradient-boosted trees','F'),('ridge:raw','Ridge','F'),('ridge:raw+smooth','Ridge + neighborhood means','F'),
('ridge:gmr','\\gmr{}','E'),('ridge:gmr-untrained','\\quad untrained (random weights)','E'),('ridge:gmr-nograph','\\quad no graph','E'),('ridge:gmr-nosmooth','\\quad no smoothness term','E'),('ridge:gmr-nocoords','\\quad no coordinates','E')]
best={(s,t):min(g(s,t,k).mean() for k,_,_ in names if k in R[0][s][t]) for s in('main','block') for t in('y1','y2')}
hd={'C':'Coordinates only','F':'Features + coordinates','E':'Embeddings + ridge'}; L=[]; cur=None
def cell(s,t,k):
    if k not in R[0][s][t]: return '--'
    v=g(s,t,k); m=f'{v.mean():.3f}'; m=f'\\textbf{{{m}}}' if abs(v.mean()-best[s,t])<1e-9 else m
    return m+f'\\,{{\\scriptsize$\\pm${v.std(ddof=1):.3f}}}'
for k,n,c in names:
    if c!=cur: L.append('\\midrule\n\\multicolumn{5}{l}{\\emph{%s}}\\\\'%hd[c]); cur=c
    L.append(n+' & '+' & '.join(cell(s,t,k) for s in('main','block') for t in('y1','y2'))+'\\\\')
L.append('\\midrule\nNoise floor (oracle) & '+' & '.join(cell(s,t,'oracle') for s in('main','block') for t in('y1','y2'))+'\\\\')
open('table_main.tex','w').write('\n'.join(L))
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Nimbus Roman','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':8,'pdf.fonttype':42})
n=[25,50,100,200,400,1600]; S=['n25','n50','n100','n200','n400','main']
f,ax=plt.subplots(1,2,figsize=(3.5,1.95)); 
for a,t,l in zip(ax,('y1','y2'),('(a) $y_1$','(b) $y_2$')):
    for k,lab,c,m,ls in (('nwkr','Kernel regression (coords)','#8a8a8a','s',':'),('ridge:raw+smooth','Ridge + neighborhood means','#eb6834','^','--'),('ridge:gmr-untrained','GeoModRank, untrained','#1baf7a','D','-.'),('ridge:gmr','GeoModRank','#2a78d6','o','-')):
        a.plot(n,[np.median(g(s,t,k)) for s in S],color=c,marker=m,ms=3.6,lw=1.5,ls=ls,label=lab)
    a.axhline(np.median(g('main',t,'oracle')),color='#333',lw=.8); a.set_xscale('log'); a.set_xticks([25,100,400,1600]); a.set_xticklabels(['25','100','400','1600']); a.minorticks_off()
    a.set_title(l,fontsize=8.5); a.set_xlabel('Labeled regions'); a.spines[['top','right']].set_visible(False); a.grid(axis='y',lw=.4,color='#ddd'); fl=np.median(g('main',t,'oracle')); lo,hi=a.get_ylim(); a.set_ylim(fl-.13*(hi-fl),hi); a.text(25,fl-.02*(hi-fl),'noise floor',ha='left',va='top',fontsize=7)
ax[0].set_ylabel('Median test RMSE'); h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,ncol=2,loc='upper center',frameon=False,fontsize=6.8,handlelength=2.4,columnspacing=1); f.tight_layout(rect=(0,0,1,.87),w_pad=.8); f.savefig('fig_budget.pdf')
