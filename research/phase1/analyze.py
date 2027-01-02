import zipfile, json, re, io, math, sys
from pathlib import Path
import pandas as pd, numpy as np
root=Path(__file__).parent
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else root.parent/'upload/DONT_LOOK_ME_45runs.zip')
files={n.replace('\\','/'):n for n in z.namelist()}
read=lambda p: z.read(files[p])
runs=[]; trackstates=[]; temps=[]; framecount=rescount=0
for p in files:
 if not re.search(r'/(base|tracking)_s\d+_c\d+_f\d+_r\d+\.json$',p): continue
 j=json.loads(read(p)); assert j['status']=='complete' and j['returncode']==0
 f=pd.read_csv(io.BytesIO(read(p[:-5]+'.csv'))); r=pd.read_csv(io.BytesIO(read(p[:-5]+'_resources.csv')))
 assert j['rows']==len(f)==2507 and f.frame.nunique()==2507
 assert len(r)>0
 framecount+=len(f);rescount+=len(r)
 d=dict(run=j['name'],mode=j['mode'],size=j['size'],cores=len(j['cores']),cap=j['fps_cap'],repeat=j['repeat'],elapsed_s=j['elapsed_s'],frames=len(f),fps=len(f)/j['elapsed_s'],wall_ms=j['elapsed_s']*1000/len(f),rss_peak_mib=r.rss_bytes.max()/2**20,rss_mean_mib=r.rss_bytes.mean()/2**20,available_min_mib=r.available_bytes.min()/2**20,swap_peak_mib=r.swap_used_bytes.max()/2**20,cpu_pct=r.proc_pct.mean(),cpu_s_per_frame=r.cpu_s.max()/len(f),system_pct=r.system_pct.mean(),threads_max=r.threads.max(),temp_mean=r.temp_c.mean(),temp_max=r.temp_c.max(),temp_min=r.temp_c.min(),initial_temp=j['initial_temp'],final_temp=j['final_temp'],clock_min=r.cpu_mhz.min(),clock_max=r.cpu_mhz.max(),throttle_nonzero=(r.throttled!='0x0').sum(),ctx_invol_per_frame=r.ctx_invol.max()/len(f),ctx_vol_per_frame=r.ctx_vol.max()/len(f),folder=p.split('/')[0])
 if j['mode']=='base':
  assert (f.status=='ok').all()
  for c in ['read_ms','pre_ms','inf_ms','post_ms','predict_ms','mask_ms','out_ms','work_ms','sleep_ms']:
   d[c]=f[c].mean();d[c+'_p95']=f[c].quantile(.95)
  d['predict_overhead_ms']=d['predict_ms']-d['pre_ms']-d['inf_ms']-d['post_ms']
  d['noninf_wall_ms']=d['wall_ms']-d['inf_ms']
  d['detect_frame_pct']=100*(f.n_person>0).mean();d['mask_frac_pct']=100*f.mask_frac.mean()
  d['sleep_nonzero_pct']=100*(f.sleep_ms>0).mean()
 else:
  d['output_delay_ms']=f.output_delay_ms.mean();d['output_delay_p95']=f.output_delay_ms.quantile(.95)
  d['missed_pct']=100*f.inference_missed.mean()
  for s,n in f.state.value_counts().items():trackstates.append(dict(run=j['name'],state=s,count=n))
 runs.append(d)
 # relative time samples for temperature trace
 if j['repeat']==1 and j['cores']==[0,1,2,3] and j['fps_cap']==0:
  for _,v in r.iterrows():temps.append(dict(run=j['name'],mode=j['mode'],size=j['size'],elapsed_s=v.elapsed_s,temp_c=v.temp_c,rss_mib=v.rss_bytes/2**20))
a=pd.DataFrame(runs).sort_values(['mode','size','cores','cap','repeat'])
assert len(a)==45 and a.run.nunique()==45
expected={(m,s,c,f) for m,s,c,f in [('base',256,4,0),('base',320,1,0),('base',320,2,0),('base',320,4,0),('base',320,4,15),('base',320,4,30),('base',416,4,0),('base',640,4,0),('tracking',320,4,0)]}
assert set(a.groupby(['mode','size','cores','cap']).size().index)==expected and (a.groupby(['mode','size','cores','cap']).size()==5).all()
a.to_csv(root/'runs.csv',index=False)
pd.DataFrame(trackstates).to_csv(root/'tracking_states.csv',index=False)
pd.DataFrame(temps).to_csv(root/'resource_trace.csv',index=False)
g=a.groupby(['mode','size','cores','cap'])
b=g.mean(numeric_only=True).reset_index()
for c in ['fps','wall_ms','inf_ms','cpu_pct','rss_peak_mib','temp_max','work_ms','output_delay_ms']:
 b[c+'_sd']=g[c].std().values
b['fps_min']=g.fps.min().values;b['fps_max']=g.fps.max().values;b['fps_ci95']=2.776*b.fps_sd/np.sqrt(5)
b.to_csv(root/'summary.csv',index=False)
s=b[(b['mode']=='base')&(b.cores==4)&(b.cap==0)].copy()
s['area']=s['size']*np.ceil((s['size']*9/16)/32)*32
x=s.area.values/1e6;y=s.wall_ms.values
fit=np.polyfit(x,y,1);r2=1-((y-np.polyval(fit,x))**2).sum()/((y-y.mean())**2).sum()
print('runs',len(a),'framecount',framecount,'resources',rescount,'seconds',a.elapsed_s.sum(),'temp',a.temp_min.min(),a.temp_max.max(),'swap',a.swap_peak_mib.max(),'available_min',a.available_min_mib.min())
cols=['mode','size','cores','cap','fps','fps_sd','fps_min','wall_ms','inf_ms','pre_ms','post_ms','predict_ms','mask_ms','work_ms','sleep_ms','cpu_pct','rss_peak_mib','temp_max','detect_frame_pct','mask_frac_pct','output_delay_p95','missed_pct']
print(b[cols].round(3).to_string(index=False))
print('fit',fit,'R2',r2,'areas',s.area.tolist())
out=[]
for fps in [5,8,10,12,15,20,25,30]:
 budget=1000/fps;area=(budget-fit[1])/fit[0]*1e6
 possible=[i for i in range(32,1025,32) if i*math.ceil(i*9/16/32)*32<=area]
 best=max(possible,default=None)
 actual=s[s.fps_min>=fps]['size'].max()
 out.append(dict(target_fps=fps,budget_ms=budget,area_limit=area,estimated_size=best,measured_size=actual,estimate_in_range=bool(best and 256<=best<=640)))
print(pd.DataFrame(out).to_string(index=False))
pd.DataFrame(out).to_csv(root/'limits.csv',index=False)
(root/'fit.json').write_text(json.dumps(dict(slope_ms_per_megapixel=fit[0],intercept_ms=fit[1],r2=r2)))
print(pd.DataFrame(trackstates).groupby('state')['count'].sum())
