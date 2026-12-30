from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cycler
p=Path(__file__).parent;b=pd.read_csv(p/'summary.csv')
c=b.query("mode=='base' and size==320 and cap==0").sort_values('cores').copy()
c['speedup']=c.fps/c.fps.iloc[0];c['parallel_eff']=c.speedup/c.cores*100
c['fps_per_used_core']=c.fps/(c.cpu_pct/100)
# CPU seconds / frame values are based on process CPU-time counters, not energy.
c['cpu_ms_per_frame']=c.cpu_s_per_frame*1000
c[['cores','fps','wall_ms','cpu_pct','speedup','parallel_eff','fps_per_used_core','cpu_ms_per_frame']].to_csv(p/'core_efficiency.csv',index=False)
palette=['#0072BD','#D95319','#EDB120','#7E2F8E','#77AC30']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.prop_cycle':cycler(color=palette),'axes.grid':True,'grid.alpha':.23,'axes.axisbelow':True,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'figure.facecolor':'white'})
fig,axs=plt.subplots(1,2,figsize=(10,3.6))
ax=axs[0];bars=ax.bar(c.cores.astype(str),c.parallel_eff);ax.bar_label(bars,fmt='%.1f%%',padding=3);ax.set(title='(a) Parallel efficiency',xlabel='Allowed CPU cores',ylabel='Speedup / allowed cores (%)',ylim=(0,115))
ax=axs[1];bars=ax.bar(c.cores.astype(str),c.cpu_ms_per_frame,color=palette[1]);ax.bar_label(bars,fmt='%.1f',padding=3);ax.set(title='(b) CPU time per processed frame',xlabel='Allowed CPU cores',ylabel='Process CPU-ms / frame',ylim=(0,245))
def save(fig,name):
 fig.tight_layout(pad=1.2);fig.savefig(p/'graphs'/f'{name}.png',dpi=210,bbox_inches='tight');fig.savefig(p/'graphs'/f'{name}.svg',bbox_inches='tight');plt.close(fig)
save(fig,'08_efficiency')
def get(size,cores,cap=0,mode='base'):
 return b[(b['size']==size)&(b.cores==cores)&(b.cap==cap)&(b['mode']==mode)].iloc[0]
base=get(320,4);core2=get(320,2);tracking=get(320,4,0,'tracking')
rows=[]
for size in [256,320,416,640]:
 for cores in [2,4]:
  for mode in ['base','tracking']:
   m=b[(b['size']==size)&(b.cores==cores)&(b.cap==0)&(b['mode']==mode)]
   start=get(size,4)
   core_delta=core2.wall_ms-base.wall_ms if cores==2 else 0
   track_delta=tracking.wall_ms-base.wall_ms if mode=='tracking' else 0
   fixed=start.wall_ms+core_delta+track_delta
   mult=start.wall_ms*(core2.wall_ms/base.wall_ms if cores==2 else 1)*(tracking.wall_ms/base.wall_ms if mode=='tracking' else 1)
   rows.append(dict(size=size,cores=cores,mode=mode,status='measured' if len(m) else 'estimated',wall_ms=m.iloc[0].wall_ms if len(m) else fixed,fps=m.iloc[0].fps if len(m) else 1000/fixed,alternative_wall_ms=np.nan if len(m) else mult,alternative_fps=np.nan if len(m) else 1000/mult))
d=pd.DataFrame(rows);d.to_csv(p/'combination_candidates.csv',index=False)
print(c[['cores','fps','wall_ms','parallel_eff','cpu_ms_per_frame','fps_per_used_core']].to_string(index=False))
print(d.round(3).to_string(index=False))
# chart all nine observed only
order=b.sort_values('fps',ascending=True).copy()
labels=[f"{r['mode'][0].upper()} {r['size']}/{r.cores}/{r.cap}" for _,r in order.iterrows()]
fig,ax=plt.subplots(figsize=(10,4.4));bars=ax.barh(labels,order.fps,xerr=order.fps_sd,capsize=3,color=[palette[1] if m=='tracking' else palette[0] for m in order['mode']]);ax.bar_label(bars,fmt='%.2f',padding=5);ax.set(xlabel='FPS (mean of five runs)',title='Nine measured scenarios: mode / input size / allowed cores / FPS cap',xlim=(0,14));save(fig,'09_nine_conditions')
q=d[d['mode']=='tracking'].copy()
fig,ax=plt.subplots(figsize=(10,3.7))
for core,col in [(2,palette[0]),(4,palette[1])]:
 sub=q[q.cores==core];ax.plot(sub['size'],sub.fps,'o--',mfc='white',color=col,label=f'{core} cores: candidate model')
 m=sub[sub.status=='measured'];ax.scatter(m['size'],m.fps,color=col,s=70,marker='s',label=f'{core} cores: measured' if len(m) else None,zorder=5)
ax.set(xlabel='Requested input size',ylabel='FPS',title='Tracking combinations: estimated, not benchmarks',xticks=[256,320,416,640],ylim=(0,14));ax.legend(fontsize=9);save(fig,'10_tracking_candidates')
