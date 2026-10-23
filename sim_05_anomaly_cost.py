"""Seeded anomaly detection benchmark and Vietnam cost scenarios."""
from pathlib import Path
import csv
import json
import platform
import shutil
import numpy as np
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from anomaly import ResidualDetector, DiagnosticMonitor, features, fit_forest, managed_predictions, persistence

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 20261021
STEP_MIN = 5


def trajectory(seed, n=2016):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    temp = 28 + 2*np.sin(2*np.pi*t/288)
    command = ((t//36) % 2).astype(float)
    y = np.empty(n)
    y[0] = 5.
    for i in range(1, n):
        y[i] = .97*y[i-1]+.15+.018*(temp[i]-28)+.035*command[i-1]+rng.normal(0,.035)
    current = command*5 + rng.normal(0,.08,n)
    return y, temp, command, current


def benchmark():
    train = trajectory(SEED)
    calibration = trajectory(SEED+1)
    model = ResidualDetector().fit(*train[:3])
    forest = fit_forest(features(*train))
    cal_scores = (*model.scores(*calibration[:3]), -forest.score_samples(features(*calibration)))
    thresholds = [float(np.quantile(s,.995)) for s in cal_scores]
    rows = []
    for trial in range(30):
        for fault in ('healthy','spike','drift','stuck','dropout','motor_open','contactor_on','hypoxia'):
            # Development seeds are distinct from held-out evaluation seeds.
            # Freeze all managed-alarm choices before these new held-out seeds.
            y,temp,u,current = [v.copy() for v in trajectory(SEED+10000+trial)]
            start,end = 864,1152
            truth = np.zeros(len(y), bool)
            if fault != 'healthy':
                truth[start:end] = True
            if fault == 'spike':
                truth[:] = False
                truth[start:end:24] = True
                y[truth] += 2
            elif fault == 'drift': y[start:end] += np.linspace(0,1.8,end-start)
            elif fault == 'stuck': y[start:end] = y[start-1]
            elif fault == 'dropout': y[start:end] = np.nan
            elif fault == 'motor_open':
                current[start:end] = 0
                truth[start:end] = u[start:end] > 0
            elif fault == 'contactor_on':
                current[start:end] = 5
                truth[start:end] = u[start:end] == 0
            elif fault == 'hypoxia': y[start:end] -= 3.8
            # Invalid samples routed to rules; ML sees causal last-value imputation.
            filled = y.copy()
            for i in range(len(y)):
                if not np.isfinite(filled[i]): filled[i] = filled[i-1] if i else train[0][-1]
            scores = (*model.scores(filled,temp,u), -forest.score_samples(features(filled,temp,u,current)))
            monitor = DiagnosticMonitor()
            rules = np.array([bool(monitor.update(a,b,c)) for a,b,c in zip(y,u,current)])
            predictions = {k:s>h for k,s,h in zip(('ARX','CUSUM','IsolationForest'),scores,thresholds)}
            predictions['Rules'] = rules
            predictions['Hybrid'] = rules | predictions['ARX'] | predictions['CUSUM'] | predictions['IsolationForest']
            managed,notices,reset=managed_predictions(model,filled,temp,u,current,scores[2],thresholds[2],thresholds[1],raw_y=y)
            predictions['ResetCUSUM']=rules | reset
            predictions['PersistenceOnly']=persistence(predictions['Hybrid'])
            predictions['Managed']=managed
            for name,pred in predictions.items():
                tp,fp,fn = int(sum(pred&truth)),int(sum(pred&~truth)),int(sum(~pred&truth))
                hits = np.flatnonzero(pred&truth)
                # Each motor command subinterval is a separate event.
                starts = np.flatnonzero(truth & ~np.r_[False,truth[:-1]])
                ends = np.flatnonzero(truth & ~np.r_[truth[1:],False])+1
                delays = [int(np.flatnonzero(pred[a:b])[0])*STEP_MIN for a,b in zip(starts,ends) if pred[a:b].any()]
                event_hits = len(delays)
                episodes=pred & ~np.r_[False,pred[:-1]]
                notice_stream=notices if name=='Managed' else episodes
                rows.append(dict(trial=trial,fault=fault,method=name,tp=tp,fp=fp,fn=fn,
                    healthy_hours=float(sum(~truth)*STEP_MIN/60),
                    alarm_episodes=int(sum(pred & ~np.r_[False,pred[:-1]])),
                    false_alarm_episodes=int(sum(episodes & ~truth)),
                    notifications=int(sum(notices)) if name=='Managed' else int(sum(episodes)),
                    false_notifications=int(sum(notices & ~truth)) if name=='Managed' else int(sum(episodes & ~truth)),
                    events=len(starts),detected_events=event_hits,
                    notified_events=sum(int(notice_stream[a:b].any()) for a,b in zip(starts,ends)),
                    delay_minutes_mean=float(np.mean(delays)) if delays else None,
                    first_hit_minutes=int(hits[0]-start)*STEP_MIN if len(hits) else None))
    with (OUT/'anomaly_trials.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    summary=[]
    for fault in sorted({r['fault'] for r in rows}):
        for method in ('ARX','CUSUM','IsolationForest','Rules','Hybrid','ResetCUSUM','PersistenceOnly','Managed'):
            group=[r for r in rows if r['fault']==fault and r['method']==method]
            tp,fp,fn=[sum(r[k] for r in group) for k in ('tp','fp','fn')]
            events=sum(r['events'] for r in group)
            summary.append(dict(fault=fault,method=method,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                false_positive_samples_per_healthy_day=fp/sum(r['healthy_hours'] for r in group)*24,
                false_alarm_episodes_per_healthy_day=sum(r['false_alarm_episodes'] for r in group)/sum(r['healthy_hours'] for r in group)*24,
                false_notifications_per_healthy_day=sum(r['false_notifications'] for r in group)/sum(r['healthy_hours'] for r in group)*24,
                event_recall=sum(r['detected_events'] for r in group)/events if events else None,
                notification_event_recall=sum(r['notified_events'] for r in group)/events if events else None,
                detected_trial_delay_median_min=float(np.median([r['delay_minutes_mean'] for r in group if r['delay_minutes_mean'] is not None])) if any(r['delay_minutes_mean'] is not None for r in group) else None))
    return dict(test_seed_start=SEED+10000,test_draws=30,
        thresholds=dict(zip(('ARX','CUSUM','IsolationForest'),thresholds)),summary=summary,
        note='Synthetic independent healthy fit/calibration/test trajectories. No point adjustment. Conditional delay excludes missed events; report event recall alongside. No RUL validation.')


def costs():
    cfg=json.loads((ROOT/'config/cost_assumptions.json').read_text(encoding='utf-8'))
    rng=np.random.default_rng(SEED)
    output=[]
    for ponds in (1,6,12):
        for name,p in cfg['profiles'].items():
            capex=sum(p['bom_vnd'].values())+cfg['shared_gateway_vnd']/ponds
            opex=365/p['clean_days']*cfg['visit_vnd']+p['probe_replacement_vnd']/p['probe_life_years']+cfg['annual_consumables_vnd']+cfg['farm_backhaul_annual_vnd']/ponds
            control=json.loads((ROOT/'results/do_drift_control_summary.json').read_text(encoding='utf-8'))
            block=control['cleaning_sweep'][str(p['clean_days'])]
            policy=p['policy']
            kwh=.5*(block['positive'][policy]['energy_kwh_mean']+block['negative_energy'][policy])*365/30
            kwh+=p['electronics_w']*24*365/1000
            annual=opex+kwh*cfg['electricity_vnd_kwh']
            factor=sum(1/(1+cfg['real_discount'])**t for t in range(1,6))
            # Shared paired draws per profile/scale facilitate comparison.
            draws=np.random.default_rng(SEED).triangular(.7,1,1.5,(5000,3))
            totals=capex*draws[:,0]+factor*(opex*draws[:,1]+kwh*cfg['electricity_vnd_kwh']*draws[:,2])
            output.append(dict(profile=name,ponds=ponds,installed_vnd=capex,
                annual_vnd=annual,tco5_vnd=capex+annual*factor,
                tco5_p10_vnd=float(np.quantile(totals,.1)),tco5_p90_vnd=float(np.quantile(totals,.9)),
                annual_kwh=kwh,monthly_reserve_vnd=annual/12,
                note='Annualized probe replacement reserve; existing aerator capital excluded; no mortality benefit assumed.'))
    return output


def main():
    result=dict(seed=SEED,python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
                anomaly=benchmark(),cost=costs())
    (OUT/'anomaly_cost_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4))
    for method in ('Hybrid','ResetCUSUM','PersistenceOnly','Managed'):
        items=[r for r in result['anomaly']['summary'] if r['method']==method and r['fault']!='healthy']
        ax.plot([r['fault'] for r in items],[r['event_recall'] for r in items],'-o',label=method)
    ax.set(ylabel='Event recall (synthetic)',ylim=(-.03,1.05)); ax.tick_params(axis='x',rotation=25)
    ax.legend(ncol=3,fontsize=8); fig.tight_layout(); fig.savefig(ROOT/'figures/anomaly_event_recall.pdf'); fig.savefig(ROOT/'figures/anomaly_event_recall.png',dpi=180)
    lines=[r'\begin{tabular}{llrrr}',r'\toprule Profile & Ponds & CAPEX (M VND) & Annual (M VND) & 5-y TCO (M VND) \\',r'\midrule']
    for r in result['cost']:
        lines.append(f"{r['profile']} & {r['ponds']} & {r['installed_vnd']/1e6:.2f} & {r['annual_vnd']/1e6:.2f} & {r['tco5_vnd']/1e6:.2f}"+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (OUT/'cost_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    paper=ROOT.parent/'Paper1_FisheryAIoT_V3'
    if paper.exists():
        (paper/'tables').mkdir(exist_ok=True)
        shutil.copy2(OUT/'cost_table.tex',paper/'tables/vietnam_cost_table.tex')
        shutil.copy2(ROOT/'figures/anomaly_event_recall.pdf',paper/'figures/fig6_anomaly_event_recall.pdf')
        write_anomaly_table(result['anomaly'],paper/'tables/anomaly_metrics.tex')
    print(json.dumps(result['cost'],indent=2))


def write_anomaly_table(block,path):
    methods={'Hybrid':'Raw union','PersistenceOnly':'3/5 only','Managed':'Managed'}
    lines=[r'\begin{tabular}{llrrrrr}',
        r'\toprule Fault & Method & Precision & Overlap & Notified & FP/day & False notices/day \\',r'\midrule']
    for r in block['summary']:
        if r['method'] in methods and r['fault'] in ('healthy','spike','drift','hypoxia','dropout'):
            precision='--' if r['fault']=='healthy' else f"{r['precision']:.3f}"
            recall='--' if r['event_recall'] is None else f"{r['event_recall']:.3f}"
            notified='--' if r['notification_event_recall'] is None else f"{r['notification_event_recall']:.3f}"
            lines.append(f"{r['fault']} & {methods[r['method']]} & {precision} & {recall} & {notified} & {r['false_positive_samples_per_healthy_day']:.2f} & {r['false_notifications_per_healthy_day']:.2f}"+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    path.write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__': main()
