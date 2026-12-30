from pathlib import Path
import pandas as pd,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cycler
from matplotlib.ticker import MaxNLocator
import json
p=Path(__file__).parent; out=p/'graphs';out.mkdir(exist_ok=True)
a=pd.read_csv(p/'runs.csv'); b=pd.read_csv(p/'summary.csv'); tr=pd.read_csv(p/'resource_trace.csv')
s=b.query("mode=='base' and cores==4 and cap==0").sort_values('size'); c=b.query("mode=='base' and size==320 and cap==0").sort_values('cores'); c=c[c['mode']=='base']; f=b.query("mode=='base' and size==320 and cores==4").sort_values('cap')
C=['#0072BD','#D95319','#EDB120','#7E2F8E','#77AC30','#4DBEEE','#A2142F']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.prop_cycle':cycler(color=C),'axes.linewidth':.9,'axes.grid':True,'grid.alpha':.23,'grid.color':'#777777','axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white','axes.spines.top':True,'axes.spines.right':True,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'legend.frameon':True,'legend.fancybox':False})
def save(fig,n):
 fig.tight_layout(pad=1.2);fig.savefig(out/(n+'.png'),dpi=210,bbox_inches='tight');fig.savefig(out/(n+'.svg'),bbox_inches='tight');plt.close(fig)
def scatter(ax,q,x='size',y='fps'):
 for k,d in q.groupby(x): ax.scatter(np.full(len(d),k),d[y],s=20,color=C[1],alpha=.75,zorder=4)
def err(ax,x,y,e,lab='Mean +/- SD'):
 ax.errorbar(x,y,yerr=e,fmt='o-',lw=1.7,ms=6,capsize=4,label=lab)
def ann(ax,x,y,fmt='{:.2f}'):
 for xx,yy in zip(x,y):ax.annotate(fmt.format(yy),(xx,yy),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
fig,axs=plt.subplots(1,2,figsize=(10,3.55));ax=axs[0];err(ax,s['size'],s.fps,s.fps_sd);scatter(ax,a.query("mode=='base' and cores==4 and cap==0"));ax.axhline(15,color=C[1],ls='--',label='15 FPS target');ax.axhline(30,color=C[2],ls='--',label='30 FPS target');ann(ax,s['size'],s.fps);ax.set(xlabel='Requested input size',ylabel='End-to-end throughput (FPS)',title='(a) Throughput by size',ylim=(0,33),xticks=s['size']);ax.legend(fontsize=8)
ax=axs[1];err(ax,s['size'],s.inf_ms,s.inf_ms_sd);ax.plot(s['size'],s.wall_ms,'s--',label='Wall time / frame');ax.set(xlabel='Requested input size',ylabel='Time (ms/frame)',title='(b) Inference vs total time',xticks=s['size'],ylim=(0,430));ax.legend(fontsize=8);ann(ax,s['size'],s.wall_ms);save(fig,'01_size')
fig,axs=plt.subplots(1,2,figsize=(10,3.5));ax=axs[0];err(ax,c.cores,c.fps,c.fps_sd);scatter(ax,a.query("mode=='base' and size==320 and cap==0"),'cores');ann(ax,c.cores,c.fps);ax.set(xlabel='Allowed cores (affinity)',ylabel='FPS',xticks=[1,2,4],ylim=(0,10.4),title='(a) Core scaling');ax.legend(fontsize=8)
ax=axs[1];bars=ax.bar(range(3),f.fps,color=C[0],yerr=f.fps_sd,capsize=4);ax.set(xticks=range(3),xticklabels=['Unlimited','15','30'],ylim=(0,10.4),xlabel='FPS cap setting',ylabel='FPS',title='(b) FPS cap');ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=9);save(fig,'02_core_cap')
fig,ax=plt.subplots(figsize=(10,4.2));labels=['256','320','416','640'];bottom=np.zeros(len(s))
for k,l in [('pre_ms','Preprocess'),('inf_ms','AI inference'),('post_ms','Postprocess'),('predict_overhead_ms','Predict overhead'),('mask_ms','Mask rendering')]:
 v=s[k].to_numpy();ax.bar(labels,v,bottom=bottom,label=l);bottom+=v
ax.bar(labels,s.wall_ms-bottom,bottom=bottom,label='Other wall time')
for i,(total,inf) in enumerate(zip(s.wall_ms,s.inf_ms)):ax.text(i,total+8,f'{total:.1f} ms | {100*inf/total:.1f}% infer',ha='center',fontsize=9)
ax.axhline(33.333,ls='--',color='#A2142F',label='30 FPS budget');ax.set(ylabel='Mean time (ms/frame)',xlabel='Requested input size',title='Non-overlapping latency breakdown',ylim=(0,435));ax.legend(ncol=2,fontsize=8,loc='upper left');save(fig,'03_stages')
fig,axs=plt.subplots(1,2,figsize=(10,3.6));ax=axs[0];err(ax,s['size'],s.rss_peak_mib,s.rss_peak_mib_sd);ax.plot(s['size'],s.rss_mean_mib,'s--',label='Mean sampled RSS');ax.set(xticks=s['size'],xlabel='Requested input size',ylabel='RSS (MiB)',title='(a) Process resident memory',ylim=(400,505));ax.legend(fontsize=8);ann(ax,s['size'],s.rss_peak_mib,'{:.0f}')
ax=axs[1];ax.bar(c.cores-.17,c.cpu_pct,.34,label='Process CPU %');ax.bar(c.cores+.17,100*c.cores,.34,label='Affinity capacity %',color=C[2]);ax.set(xticks=[1,2,4],xlabel='Allowed cores',ylabel='CPU % (1 core = 100%)',title='(b) CPU use vs available capacity',ylim=(0,445));ax.legend(fontsize=8);save(fig,'04_memory_cpu')
fig,axs=plt.subplots(1,2,figsize=(10,3.5));ax=axs[0]
for size,q in tr.query("mode=='base'").groupby('size'):ax.plot(q.elapsed_s/60,q.temp_c,label=str(size),lw=1.15)
ax.set(xlabel='Elapsed (min)',ylabel='Temperature (deg C)',title='(a) Temperature traces (repeat 1)');ax.legend(title='Size',fontsize=8)
ax=axs[1]
for size,q in tr.query("mode=='base'").groupby('size'):ax.plot(q.elapsed_s/60,q.rss_mib,label=str(size),lw=1.2)
ax.set(xlabel='Elapsed (min)',ylabel='RSS (MiB)',title='(b) RSS traces (repeat 1)');ax.legend(fontsize=8);save(fig,'05_thermal')
t=b.query("size==320 and cores==4 and cap==0");fig,axs=plt.subplots(1,2,figsize=(10,3.5));ax=axs[0];ax.bar(['Base','Tracking'],t.fps,color=[C[0],C[1]],yerr=t.fps_sd,capsize=4);ann(ax,[0,1],t.fps);ax.set(ylabel='FPS',ylim=(0,10.3),title='(a) Base vs tracking throughput')
ax=axs[1];st=pd.read_csv(p/'tracking_states.csv').groupby('state')['count'].sum().reindex(['DETECTED','TRACKED','COVERED']);bars=ax.bar(st.index,st.values/12535*100,color=C[:3]);ax.bar_label(bars,fmt='%.2f%%',padding=3);ax.set(ylabel='Tracking frames (%)',ylim=(0,85),title='(b) Tracking state distribution');save(fig,'06_tracking')
fit=json.loads((p/'fit.json').read_text());slope=fit['slope_ms_per_megapixel'];inter=fit['intercept_ms'];area=lambda n:n*np.ceil(n*9/16/32)*32/1e6
fig,axs=plt.subplots(1,2,figsize=(10,3.85));ax=axs[0];x=np.linspace(area(256),area(640),100);x2=np.linspace(0,area(256),60);ax.plot(x,slope*x+inter,label='Fit within tested range');ax.plot(x2,slope*x2+inter,'--',label='Extrapolation',color=C[1]);ax.scatter(area(s['size']),s.wall_ms,color='black',zorder=5,label='Measured means');ax.axhline(33.33,color=C[2],ls=':',label='30 FPS budget');ax.set(xlabel='Estimated padded area (Mpixel)',ylabel='Wall time (ms/frame)',title='(a) Area-latency model');ax.legend(fontsize=7.5)
ax=axs[1];lim=pd.read_csv(p/'limits.csv');ax.plot(lim.target_fps,lim.estimated_size,'o--',color=C[1],label='Model candidate');ax.plot(lim.target_fps,lim.measured_size,'s-',label='Measured feasible size');ax.axhspan(0,256,color='gray',alpha=.11,label='Below measured sizes');ax.set(xlabel='Target FPS',ylabel='Requested input size',title='(b) Performance limit (not accuracy)',ylim=(0,510),xticks=[5,10,15,20,25,30]);ax.legend(fontsize=7.6);save(fig,'07_limits')
