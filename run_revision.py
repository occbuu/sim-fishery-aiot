"""IEEE Access Rev1: paired counterfactuals; no field/power measurements.

Run with bundled scientific Python. Original simulator defaults are preserved.
Revision and submitted outcomes share results/ with distinct filenames.
"""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import sim_02_do_drift_control as p
from sim_06_control_robustness import Supervisor,ResidualDetector,tou_rates,TOU
from schedule import predawn_active
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)

def save(name,value):
    (OUT/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')

def metrics(r):
    return {k:float(r[k]) for k in ('hypoxia_hours','severity_mg_l_h','aer_hours','energy_kwh','switches','loss_usd')}

def mean_ci(x):
    x=np.asarray(x,float);boot=np.random.default_rng(20261210).choice(x,(5000,len(x))).mean(1)
    return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())

def forecast():
    seed=p.SEED+7;coef,info=p.train_clean_ar(seed)
    sc=p.draw_scenario(np.random.default_rng(seed),'none',drift_rate0=0.,p_max=p.P_MAX_NOM)
    sc.update(k_aer_true=p.KAER_NOM,p_max_true=p.P_MAX_NOM,drift_sign=0.)
    r=p.rollout(sc,'local_threshold',1.e9,None);y=r['y'];u=r['u']
    ids=np.arange(12,p.TOTAL_STEPS-p.HORIZON_STEPS);split=int(len(ids)*26/30);ids=ids[split:]
    target=y[ids+p.HORIZON_STEPS];pred=np.array([p._features(y[k],y[k-6],y[k-12],sc['hour_of_day'][k],u[k])@coef for k in ids])
    rows=[]
    for name,a in [('ridge',pred),('persistence',y[ids])]:
        rows.append(dict(model=name,n=len(ids),mae=float(abs(a-target).mean()),rmse=float(np.sqrt(((a-target)**2).mean()))))
    pd.DataFrame(dict(index=ids,target=target,ridge=pred,persistence=y[ids])).to_csv(OUT/'forecast_holdout.csv',index=False)
    save('forecast',dict(training_seed=seed,split='original row-based 26/30 split; 1148 rows, approximately four days',models=rows,coefficients=coef.tolist()))
    # Boundary sensitivity: purge one forecast horizon so training targets
    # strictly precede the first held-out forecast origin. Do not replace the
    # original frozen coefficients used in any submitted controller outcomes.
    all_ids=np.arange(12,p.TOTAL_STEPS-p.HORIZON_STEPS)
    x=np.array([p._features(y[k],y[k-6],y[k-12],sc['hour_of_day'][k],u[k]) for k in all_ids])
    targets=y[all_ids+p.HORIZON_STEPS];n=split-p.HORIZON_STEPS
    penalty=np.eye(7)*p.RIDGE;penalty[0,0]=0
    purged_coef=np.linalg.solve(x[:n].T@x[:n]+penalty,x[:n].T@targets[:n])
    purged_prediction=x[split:]@purged_coef
    save('purged_forecast',dict(n_train=n,n_holdout=len(purged_prediction),purge_rows=p.HORIZON_STEPS,
        mae=float(abs(purged_prediction-targets[split:]).mean()),rmse=float(np.sqrt(((purged_prediction-targets[split:])**2).mean())),
        coefficients=purged_coef.tolist(),scope='Separate sensitivity fit only. Original frozen baseline and all original outcomes unchanged. Purge ensures every training target precedes first holdout forecast origin.'))
    old=json.loads((ROOT/'results/do_drift_control_summary.json').read_text())
    save('switch_accounting',old['positive'])

def replay_hysteresis(y):
    state=0;u=np.zeros(len(y),int)
    for k in range(1,len(y)):
        if y[k]<p.DO_ON:state=1
        elif y[k]>p.DO_OFF:state=0
        u[k]=state
    return u

def attribution():
    coef,_=p.train_clean_ar(p.SEED);rows=[]
    for bank in (12000,13000,14000):
        for trial in range(100):
            seed=20261028+bank+trial
            sc=p.draw_scenario(np.random.default_rng(seed),'positive',k_aer_scale=.7,perturb_gain=False)
            a=p.rollout(sc,'local_threshold',14,coef);b=p.rollout(sc,'proposed',14,coef)
            match=p.rollout(dict(sc,estimator_k_aer=sc['k_aer_true']),'proposed',14,coef)
            raw=replay_hysteresis(b['y']);neg=b['b_hat']<0
            suppression=neg&(b['u']==0)&(raw==1)
            rows.append(dict(bank=bank,trial=trial,seed=seed,hysteresis=a['hypoxia_hours'],gate=b['hypoxia_hours'],matched=match['hypoxia_hours'],
                negative_steps=int(neg[1:].sum()),negative_fraction=float(neg[1:].mean()),suppressed_steps=int(suppression.sum()),suppressed_hours=float(suppression.sum()*p.DT_HOURS),
                suppressed_hypoxia_hours=float((suppression&(b['x']<3)).sum()*p.DT_HOURS),gate_extra=b['hypoxia_hours']>a['hypoxia_hours']))
        pd.DataFrame(rows).to_csv(OUT/'attribution_trials.csv',index=False)
        print('attribution bank',bank,flush=True)
    df=pd.DataFrame(rows);g=df[df.gate_extra]
    save('attribution',dict(n=300,nominal_minus_hysteresis=mean_ci(df.gate-df.hysteresis),matched_minus_hysteresis=mean_ci(df.matched-df.hysteresis),
        removed_by_matching=mean_ci(df.gate-df.matched),extra_hypoxia_draws=len(g),extra_draws_negative=int((g.negative_steps>0).sum()),
        extra_draws_suppression=int((g.suppressed_steps>0).sum()),conditional_mean_negative_fraction=float(g.negative_fraction.mean()),
        conditional_mean_suppression_h=float(g.suppressed_hours.mean()),conditional_mean_suppression_hypoxia_h=float(g.suppressed_hypoxia_hours.mean()),
        note='Raw hysteresis replay uses the gate observation history; it is not a separately evolved pond. Matching uses oracle true transfer only for attribution; lag and demand mismatch remain.'))

class PI:
    """Declared PI duty baseline, causal 30-minute binary time proportioning."""
    def __init__(self):self.integral=0.;self.duty=0.
    def __call__(self,k,y,candidate,b,diag,previous):
        error=4.4-y;trial=self.integral+.08*error*p.DT_HOURS
        unconstrained=.5*error+trial
        if 0<unconstrained<1 or (unconstrained>=1 and error<0) or (unconstrained<=0 and error>0):self.integral=trial
        self.duty=float(np.clip(.5*error+self.integral,0,1))
        return int(((k-1)%6)/6<self.duty)

def secondary():
    coef,_=p.train_clean_ar(20261021)
    train=p.draw_scenario(np.random.default_rng(20261028),'none',drift_rate0=0.)
    tr=p.rollout(train,'local_threshold',7,coef);model=ResidualDetector().fit(tr['y'],train['temp_w'],tr['u'])
    cal=p.draw_scenario(np.random.default_rng(20261029),'none',drift_rate0=0.);cr=p.rollout(cal,'local_threshold',7,coef)
    threshold=float(np.quantile(model.scores(cr['y'],cal['temp_w'],cr['u'])[1],.995))
    rows=[];noise=[];spatial=[];convergence=[];tou=[]
    # Select schedule width on a disjoint calibration bank, not evaluation draws.
    widths=np.arange(4.,6.01,.25);calibration=[]
    for i in range(10):
        sc=p.draw_scenario(np.random.default_rng(20261210+5000+i),'positive',perturb_gain=False)
        alarm=p.rollout(sc,'proposed',14,coef,Supervisor(sc['temp_w'],model,threshold))
        for width in widths:
            sup=Supervisor(sc['temp_w'])
            def scheduled(k,y,c,b,d,prev):return int(sup(k,y,c,b,d,prev) or predawn_active(k,int(round(width/p.DT_HOURS)),p.STEPS_PER_DAY))
            r=p.rollout(sc,'proposed',14,coef,scheduled)
            calibration.append(dict(trial=i,width=width,runtime=r['aer_hours'],alarm_runtime=alarm['aer_hours']))
    cc=pd.DataFrame(calibration);cc.to_csv(OUT/'schedule_calibration.csv',index=False)
    widths_error=cc.groupby('width').apply(lambda g:abs((g.runtime-g.alarm_runtime).mean()),include_groups=False)
    width=float(widths_error.idxmin());print('Frozen scheduled width',width,flush=True)
    for i in range(30):
        sc=p.draw_scenario(np.random.default_rng(20261021+1000+i),'positive',perturb_gain=False)
        for name in ('veto','alarm','scheduled_veto','PI'):
            sup=PI() if name=='PI' else Supervisor(sc['temp_w'],model if name=='alarm' else None,threshold)
            if name=='scheduled_veto':
                base=sup
                def sup(k,y,c,b,d,prev):return int(base(k,y,c,b,d,prev) or predawn_active(k,int(round(width/p.DT_HOURS)),p.STEPS_PER_DAY))
            r=p.rollout(sc,'local_threshold' if name=='PI' else 'proposed',14,coef,sup)
            rows.append(dict(trial=i,policy=name,**metrics(r)))
            if name in ('veto','alarm'):
                rates=tou_rates(sc['t_hours'][:-1]);e=r['u'][:-1]*p.AERATOR_KW*p.DT_HOURS
                tou.append(dict(trial=i,policy=name,kwh=float(e.sum()),cost_vnd=float(e@rates),peak_kwh=float(e[rates==TOU['peak_vnd_kwh']].sum()),peak_cost_vnd=float(e[rates==TOU['peak_vnd_kwh']]@rates[rates==TOU['peak_vnd_kwh']]),flat_vnd=float(e.sum()*2204.0655)))
        for gain in (.7,1.):
            cs=p.draw_scenario(np.random.default_rng(20261021+1000+i),'positive',k_aer_scale=gain,perturb_gain=False)
            for name in ('local_threshold','proposed','PI'):
                ref=None
                for n in (1,2,5,10):
                    r=p.rollout(dict(cs,plant_substeps=n,sensor_substeps=n), 'local_threshold' if name=='PI' else name,14,coef,PI() if name=='PI' else None)
                    if ref is None:ref=r
                    convergence.append(dict(trial=i,gain=gain,policy=name,substeps=n,dt_min=5/n,trajectory_rmse=float(np.sqrt(((r['x']-ref['x'])**2).mean())),**metrics(r)))
        clean=p.draw_scenario(np.random.default_rng(20261210+1000+i),'none',drift_rate0=0.,perturb_gain=False)
        r=p.rollout(clean,'proposed',14,coef)
        noise.append(dict(trial=i,fraction_over_gamma1=float((abs(r['b_hat'][1:])>.36).mean()),any_over=bool((abs(r['b_hat'])>.36).any()),max_abs=float(abs(r['b_hat']).max())))
        cs=p.draw_scenario(np.random.default_rng(20261021+3000+i),'positive',perturb_gain=False);cs['two_layer_exchange']=.2
        for depth in ('surface','bottom'):
            r=p.rollout(dict(cs,probe_depth=depth),'local_threshold',14,coef)
            spatial.append(dict(trial=i,probe=depth,surface_h=r['hypoxia_hours'],bottom_h=r['bottom_hypoxia_hours'],**metrics(r)))
        if (i+1)%5==0:print('secondary',i+1,'/30',flush=True)
    for name,data in [('comparators',rows),('zero_bias',noise),('spatial',spatial),('convergence',convergence),('revision_tou',tou)]:pd.DataFrame(data).to_csv(OUT/(name+'_trials.csv'),index=False)
    save('secondary',dict(schedule_width_h=width,calibration_draws=10,evaluation_draws=30,residual_threshold=threshold,
        comparators=pd.DataFrame(rows).groupby('policy').mean(numeric_only=True).to_dict('index'),zero_bias=pd.DataFrame(noise).mean().to_dict(),
        spatial=pd.DataFrame(spatial).groupby('probe').mean(numeric_only=True).to_dict('index'),
        convergence=pd.DataFrame(convergence).groupby(['gain','policy','substeps']).mean(numeric_only=True).reset_index().to_dict('records'),
        tou=pd.DataFrame(tou).groupby('policy').mean(numeric_only=True).to_dict('index'),
        scope='PI is a declared standard-family comparator, not a reproduction of a published controller. Numerical refinement changes plant and membrane integration; observation/control/noise grid remains five minutes. Schedule calibrated on disjoint draws; report residual runtime mismatch, not exact matching.'))

def field():
    d=pd.read_csv(ROOT/'results/fwi_reference_pairs.csv');out=[]
    for initial in (0,1):
        a=np.where(d.monitor_do<3.6,1,np.where(d.monitor_do>5.2,0,initial))
        b=np.where(d.reference_do<3.6,1,np.where(d.reference_do>5.2,0,initial))
        d['monitor_command_initial_'+str(initial)]=a;d['reference_command_initial_'+str(initial)]=b
        out.append(dict(initial=initial,n=len(d),disagree=int((a!=b).sum()),monitor_only_on=int(((a==1)&(b==0)).sum()),reference_only_on=int(((a==0)&(b==1)).sum())))
    d.to_csv(OUT/'field_decisions.csv',index=False);save('field',out)

if __name__=='__main__':
    start=time.time();forecast();field();attribution();secondary()
    save('run_manifest',dict(elapsed_s=time.time()-start,seed=20261210,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),simulator_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest()))
    print('Revision experiments complete',flush=True)
