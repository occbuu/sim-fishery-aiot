"""Closed-loop robustness, sensor identifiability and time-of-use economics.

Requires results/anomaly_cost_summary.json from sim_05_anomaly_cost.py.
All experiments are numerical; no newly acquired field data.
"""
from pathlib import Path
import csv
import json
import time
import shutil
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from anomaly import DiagnosticMonitor, ManagedAlarm, ResidualDetector

ROOT=Path(__file__).resolve().parent
import sim_02_do_drift_control as pond

OUT=ROOT/'results'
SEED=20261021
TOU=json.loads((ROOT/'config/cost_assumptions.json').read_text())['electricity_tou']


def tou_rates(hours, start_weekday=0, schedule='2026'):
    """Historical scenario schedules. 2026 QD963 hours; rates QD1279/2025.

    Vietnam local timestamps, Monday=0. Excludes VAT. No assumption that every
    farm is eligible for a three-register production contract.
    """
    h=np.asarray(hours)%24
    weekday=(np.floor(np.asarray(hours)/24).astype(int)+start_weekday)%7
    clock=TOU['schedule_'+schedule]
    low=np.zeros(h.shape,dtype=bool); peak=np.zeros(h.shape,dtype=bool)
    for left,right in clock['low_intervals']: low|=(h>=left)&(h<right)
    for left,right in clock['weekday_peak_intervals']: peak|=(h>=left)&(h<right)&(weekday<6)
    return np.where(low,TOU['low_vnd_kwh'],np.where(peak,TOU['peak_vnd_kwh'],TOU['normal_vnd_kwh']))


class Supervisor:
    """Uses causal observed y/temp/previous command, not scenario true K or bias.

    A negative equilibrium correction may not raise the control reading. Raw
    hysteresis is a command floor. Missing/low DO forces aeration; a confirmed
    advisory anomaly in managed mode requests aeration until recovery. This is
    a numerical policy, not hardware-certified control or automatic root cause.
    """
    def __init__(self,temp,model=None,threshold=20.):
        self.temp=temp
        self.model=model
        self.alarm=ManagedAlarm(threshold)
        self.rules=DiagnosticMonitor()
        self.raw_hyst=0
        self.last_y=5.8
        self.notifications=0
        self.guard_steps=0

    def __call__(self,k,y,candidate,b_hat,diag,previous):
        valid=np.isfinite(y)
        if valid:
            if y<pond.DO_ON: self.raw_hyst=1
            elif y>pond.DO_OFF: self.raw_hyst=0
        hard=(not valid) or (valid and y<pond.DO_CRIT)
        if self.model is not None:
            filled=y if valid else self.last_y
            x=np.array([1.,self.last_y,self.temp[k],previous])
            z=float((filled-x@self.model.coef-self.model.center)/self.model.scale)
            active,notice=self.alarm.update(z,False,hard)
            self.notifications+=notice
            self.last_y=filled
        else:
            active=False
        # Veto an upward correction; retain the same scheduled identification pulse.
        safe=(self.raw_hyst or diag) if b_hat<0 else (candidate or self.raw_hyst)
        output=int(bool(safe or hard or active))
        self.guard_steps+=int(output!=candidate)
        return output


def ci_mean(values):
    a=np.asarray(values,float)
    mean=float(a.mean())
    samples=np.random.default_rng(SEED+70).choice(a,(5000,len(a)),replace=True).mean(axis=1)
    return dict(mean=mean,ci95_bootstrap=[float(v) for v in np.quantile(samples,[.025,.975])],n=len(a))


def closed_loop(n=30):
    coef,_=pond.train_clean_ar(SEED)
    train=pond.draw_scenario(np.random.default_rng(SEED+7),'none',drift_rate0=0.)
    trace=pond.rollout(train,'local_threshold',7,coef)
    residual=ResidualDetector().fit(trace['y'],train['temp_w'],trace['u'])
    cal=pond.draw_scenario(np.random.default_rng(SEED+8),'none',drift_rate0=0.)
    caltrace=pond.rollout(cal,'local_threshold',7,coef)
    threshold=float(np.quantile(residual.scores(caltrace['y'],cal['temp_w'],caltrace['u'])[1],.995))
    rows=[]
    energy=[]
    for i in range(n):
        # Paired environmental/noise draws across policies and gain factors.
        for scale in (.7,1.,1.3):
            sc=pond.draw_scenario(np.random.default_rng(SEED+1000+i),'positive',k_aer_scale=scale,perturb_gain=False)
            for name in ('local_threshold','proposed','veto','supervised'):
                supervisor=Supervisor(sc['temp_w'],residual if name=='supervised' else None,threshold) if name in ('veto','supervised') else None
                out=pond.rollout(sc,'proposed' if supervisor else name,14,coef,supervisor)
                rows.append(dict(trial=i,case=f'gain_{scale}',method=name,hypoxia=out['hypoxia_hours'],
                    energy=out['energy_kwh'],switches=out['switches'],guard_steps=supervisor.guard_steps if supervisor else 0))
        # Negative drift included so a protective veto's energy penalty is visible.
        for fault in ('dropout','negative_drift'):
            sc=pond.draw_scenario(np.random.default_rng(SEED+2000+i),'negative' if fault=='negative_drift' else 'positive')
            if fault=='dropout':
                sc['measurement_offset']=np.zeros(pond.TOTAL_STEPS)
                sc['measurement_offset'][3*288+48:3*288+84]=np.nan
            for name in ('proposed','supervised'):
                sup=Supervisor(sc['temp_w'],residual,threshold) if name=='supervised' else None
                out=pond.rollout(sc,'proposed',14,coef,sup)
                rows.append(dict(trial=i,case=fault,method=name,hypoxia=out['hypoxia_hours'],energy=out['energy_kwh'],
                    switches=out['switches'],guard_steps=sup.guard_steps if sup else 0))
        # Independent structural stress scenarios; no adaptive plant calibration.
        for ex in (.2,1.,3.):
            sc=pond.draw_scenario(np.random.default_rng(SEED+3000+i),'positive',perturb_gain=False)
            sc['two_layer_exchange']=ex
            for name in ('local_threshold','supervised'):
                sup=Supervisor(sc['temp_w'],residual,threshold) if name=='supervised' else None
                out=pond.rollout(sc,'proposed' if sup else name,14,coef,sup)
                rows.append(dict(trial=i,case=f'two_layer_{ex}',method=name,hypoxia=out['hypoxia_hours'],energy=out['energy_kwh'],
                    switches=out['switches'],guard_steps=sup.guard_steps if sup else 0,bottom_hypoxia=out['bottom_hypoxia_hours']))
        # Timestamp pricing linked to actual applied commands from original model.
        for mode in ('positive','negative'):
            sc=pond.draw_scenario(np.random.default_rng(SEED+4000+i),mode)
            for profile,policy,clean in [('Starter','local_threshold',7),('Serviceable','proposed',14)]:
                out=pond.rollout(sc,policy,clean,coef)
                # u[k-1] acts during interval ending at t[k], use left edge price.
                t=sc['t_hours'][:-1]
                kwh=out['u'][:-1]*pond.AERATOR_KW*pond.DT_HOURS
                for schedule in ('2025','2026'):
                    rates=tou_rates(t,start_weekday=0,schedule=schedule)
                    energy.append(dict(trial=i,profile=profile,drift=mode,schedule=schedule,
                        kwh_30d=float(sum(kwh)),cost_30d_vnd=float(kwh@rates),
                        offpeak_kwh=float(sum(kwh[rates==TOU['low_vnd_kwh']])),normal_kwh=float(sum(kwh[rates==TOU['normal_vnd_kwh']])),
                        peak_kwh=float(sum(kwh[rates==TOU['peak_vnd_kwh']]))))
        if (i+1)%10==0: print(f'Mechanistic paired draws {i+1}/{n}',flush=True)
    with (OUT/'closed_loop_trials.csv').open('w',newline='') as f:
        fields=['trial','case','method','hypoxia','energy','switches','guard_steps','bottom_hypoxia']
        w=csv.DictWriter(f,fields); w.writeheader(); w.writerows(rows)
    with (OUT/'tou_trials.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,energy[0]); w.writeheader(); w.writerows(energy)
    summary=[]
    paired=[]
    for case in dict.fromkeys(r['case'] for r in rows):
        methods=list(dict.fromkeys(r['method'] for r in rows if r['case']==case))
        for method in methods:
            g=[r for r in rows if r['case']==case and r['method']==method]
            rec=dict(case=case,method=method, hypoxia=ci_mean([r['hypoxia'] for r in g]),energy=ci_mean([r['energy'] for r in g]))
            if 'bottom_hypoxia' in g[0]: rec['bottom_hypoxia']=ci_mean([r['bottom_hypoxia'] for r in g])
            summary.append(rec)
        if 'proposed' in methods and 'supervised' in methods:
            a=[r for r in rows if r['case']==case and r['method']=='proposed']
            b=[r for r in rows if r['case']==case and r['method']=='supervised']
            paired.append(dict(case=case,hypoxia_difference=ci_mean([y['hypoxia']-x['hypoxia'] for x,y in zip(a,b)]),
                               energy_difference=ci_mean([y['energy']-x['energy'] for x,y in zip(a,b)])))
    return dict(n=n,residual_threshold=threshold,summary=summary,paired_supervised_minus_original=paired),energy


def bank_state_for_capacity(rate):
    """Ideal equal-capacity two-bank mapping, not a qualified relay controller.

    One fixed-speed bank represents 0.5 nominal capacity; both represent 1.0.
    Real oxygen transfer need not add linearly; commissioning is still required.
    """
    if rate==0.5:return (True,False)
    if rate==1.0:return (True,True)
    raise ValueError('Only the two declared excitation capacities are represented')


def dual_rate_identification(n=100):
    """Fit two commanded rates without feeding true gain/bias into the estimator.

    S fixed 7.5, R=.44, constant bias=.8, rate .5 then 1, 3 hours each,
    1-minute sample. Fit exact first-order segments while deliberately omitting
    sensor lag. Report degradation under clean/fouled lag, never auto-apply fit.
    """
    dt=1/60; u=np.r_[np.full(180,.5),np.ones(180)]
    # Fixed-speed bank staging gives exactly the same ideal input sequence.
    staged=np.array([sum(bank_state_for_capacity(float(rate)))/2 for rate in u])
    np.testing.assert_array_equal(u,staged)
    def predict(params):
        gain,bias,initial=params
        y=np.empty(len(u)); x=initial
        for j,rate in enumerate(u):
            lam=.045+gain*rate
            equilibrium=7.5-.44/lam
            x=equilibrium+(x-equilibrium)*np.exp(-lam*dt)
            y[j]=x+bias
        return y
    output=[]
    for tau in (0.,.08,.63):
        estimates=[]
        for i in range(n):
            rng=np.random.default_rng(SEED+5000+i)
            gain=float(rng.uniform(.364,.676))
            clean=predict([gain,.8,4.5]); observed=np.empty(len(clean)); lag=4.5+.8
            for j,value in enumerate(clean):
                lag=value if tau==0 else lag+(1-np.exp(-dt/tau))*(value-lag)
                observed[j]=lag
            observed+=rng.normal(0,.03,len(clean))
            fit=least_squares(lambda p: predict(p)-observed,[.52,0,4.5],bounds=([.1,-3,1],[1.2,3,10]))
            estimates.append((fit.x[0]-gain,fit.x[1]-.8))
        errors=np.asarray(estimates)
        output.append(dict(tau_h=tau,n=n,gain_mae_h_inv=float(np.mean(abs(errors[:,0]))),
            bias_mae_mg_l=float(np.mean(abs(errors[:,1])))))
    return output


def economics(energy):
    cfg=json.loads((ROOT/'config/cost_assumptions.json').read_text())
    base=json.loads((OUT/'anomaly_cost_summary.json').read_text())['cost']
    rows=[]
    for p in ('Starter','Serviceable'):
        reference=next(r for r in base if r['profile']==p and r['ponds']==6)
        electronics=cfg['profiles'][p]['electronics_w']/1000
        for schedule in ('2025','2026'):
            g=[r for r in energy if r['profile']==p and r['schedule']==schedule]
            kwh=float(np.mean([r['kwh_30d'] for r in g]))*365/30
            # Repeat a complete weekly schedule for continuous electronics power.
            hrs=np.arange(7*288)*pond.DT_HOURS
            e_cost=float(tou_rates(hrs,schedule=schedule).mean())*electronics*8760
            cost=float(np.mean([r['cost_30d_vnd'] for r in g]))*365/30+e_cost
            # Reprice only the energy term: preserve original annual kWh and TCO
            # anchors with an effective aeration tariff derived from these traces.
            tariff=float(np.mean([r['cost_30d_vnd'] for r in g])/np.mean([r['kwh_30d'] for r in g]))
            old_aer_kwh=reference['annual_kwh']-electronics*8760
            repriced=old_aer_kwh*tariff+e_cost
            annual=reference['annual_vnd']-reference['annual_kwh']*cfg['electricity_vnd_kwh']+repriced
            factor=sum(1/(1+cfg['real_discount'])**t for t in range(1,6))
            rows.append(dict(profile=p,schedule=schedule,trace_aer_kwh_year=kwh,effective_aer_tariff_vnd_kwh=tariff,
                trace_total_energy_vnd_year=cost,repriced_annual_vnd=annual,tco5_6pond_vnd=reference['installed_vnd']+factor*annual,
                offpeak_aer_share=float(sum(r['offpeak_kwh'] for r in g)/sum(r['kwh_30d'] for r in g))))
    coop=[]
    for households in (10,20):
        # One pond per household; access/radio coverage is a condition, not assumed proven.
        ref_cap=15000000.; ref_annual=1500000.; route_min=20
        visits_year=365/7*households
        coop.append(dict(households=households,ponds_per_household=1,reference_meter_assumed_vnd=ref_cap,
            gateway_plus_reference_share_vnd=(cfg['shared_gateway_vnd']+ref_cap)/households,
            annual_reference_backhaul_share_vnd=(ref_annual+cfg['farm_backhaul_annual_vnd'])/households,
            weekly_reference_route_hours=households*route_min/60,
            annual_reference_visit_count=visits_year,
            note='Does not replace continuous nodes, routine cleaning, travel cost, backup reference or coverage survey. Meter cost/service are unquoted assumptions.'))
    return dict(tou=rows,cooperative=coop)


def export_tables(result):
    paper=ROOT.parent/'Paper1_FisheryAIoT_V3'
    tables=paper/'tables'; tables.mkdir(exist_ok=True)
    lines=[r'\begin{tabular}{llrr}',r'\toprule Case & Controller & Hypoxia (h) & Energy (kWh) \\',r'\midrule']
    labels={'local_threshold':'Hysteresis','proposed':'Baseline gate','veto':'Veto only','supervised':'Supervised gate'}
    for r in result['closed_loop']['summary']:
        if r['case'] in ('gain_0.7','gain_1.0','gain_1.3','dropout','negative_drift'):
            lines.append(f"{r['case'].replace('_',' ')} & {labels[r['method']]} & {r['hypoxia']['mean']:.2f} & {r['energy']['mean']:.1f}"+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (tables/'control_robustness.tex').write_text('\n'.join(lines))
    lines=[r'\begin{tabular}{llrrr}',r'\toprule Profile & Schedule & Aeration tariff & Annual & 5-y TCO \\',r' & & (VND/kWh) & (M VND) & (M VND) \\',r'\midrule']
    for r in result['economics']['tou']:
        lines.append(f"{r['profile']} & {r['schedule']} & {r['effective_aer_tariff_vnd_kwh']:.0f} & {r['repriced_annual_vnd']/1e6:.2f} & {r['tco5_6pond_vnd']/1e6:.2f}"+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (tables/'electricity_tou.tex').write_text('\n'.join(lines))
    lines=[r'\begin{tabular}{rrr}',r'\toprule Sensor lag (h) & Gain MAE ($\mathrm{h}^{-1}$) & Bias MAE (mg/L) \\',r'\midrule']
    for r in result['dual_rate']:
        lines.append(f"{r['tau_h']:.2f} & {r['gain_mae_h_inv']:.3f} & {r['bias_mae_mg_l']:.3f}"+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (tables/'dual_rate_identification.tex').write_text('\n'.join(lines))


def main():
    start=time.perf_counter()
    coupled,energy=closed_loop()
    result=dict(seed=SEED,closed_loop=coupled,dual_rate=dual_rate_identification(),economics=economics(energy))
    result['runtime_s']=time.perf_counter()-start
    (OUT/'control_robustness_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    export_tables(result)
    print('Saved control_robustness_summary.json',flush=True)


if __name__=='__main__': main()
