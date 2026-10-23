"""Independent paired gain-response map; not calibration to a named pond."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_02_do_drift_control as pond
from sim_06_control_robustness import Supervisor

ROOT=Path(__file__).resolve().parent
SEED=20261021


def summarize(frame):
    rows=[];rng=np.random.default_rng(SEED+800)
    for gain,g in frame.groupby('gain'):
        base=g[g.policy=='local_threshold'].set_index('trial')
        for policy in ('proposed','veto'):
            p=g[g.policy==policy].set_index('trial').loc[base.index]
            delta=p.hypoxia.to_numpy()-base.hypoxia.to_numpy()
            energy=p.energy.to_numpy()-base.energy.to_numpy()
            sampled=rng.choice(delta,(5000,len(delta)),replace=True).mean(axis=1)
            low,high=np.quantile(sampled,[.025,.975])
            rows.append(dict(gain=float(gain),policy=policy,n=len(delta),hypoxia_difference_mean=float(delta.mean()),
                             hypoxia_difference_ci95=[float(low),float(high)],
                             energy_difference_mean=float(energy.mean()),
                             fraction_draws_more_hypoxia=float((delta>0).mean()),
                             hypoxia_mean=float(p.hypoxia.mean()),hysteresis_hypoxia_mean=float(base.hypoxia.mean())))
    return rows


def main():
    coef,_=pond.train_clean_ar(pond.SEED);rows=[]
    gains=np.round(np.arange(.60,1.401,.05),2)
    for gain in gains:
        for i in range(30):
            sc=pond.draw_scenario(np.random.default_rng(SEED+8000+i),'positive',k_aer_scale=float(gain),perturb_gain=False)
            for policy in ('local_threshold','proposed','veto'):
                sup=Supervisor(sc['temp_w']) if policy=='veto' else None
                result=pond.rollout(sc,'proposed' if sup else policy,14,coef,sup)
                rows.append(dict(gain=float(gain),trial=i,policy=policy,hypoxia=result['hypoxia_hours'],energy=result['energy_kwh']))
        print('Transfer grid',gain,'complete',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(ROOT/'results/transfer_boundary_trials.csv',index=False)
    summary=summarize(frame)
    result=dict(seed=SEED,draw_seed_offset=8000,draws_per_gain=30,gains=list(gains),forecast_training_seed=pond.SEED,
                source='Uncalibrated numerical pond; no measured aeration-input/fouling-reference dataset available.',
                summary=summary,inference='Pointwise descriptive paired bootstrap intervals; not simultaneous confidence bands or a certified operating threshold.')
    (ROOT/'results/transfer_boundary_summary.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for policy,label,color in [('proposed','Equilibrium gate','#b65b3f'),('veto','Veto floor','#207c80')]:
        g=[x for x in summary if x['policy']==policy];x=[r['gain'] for r in g];y=np.array([r['hypoxia_difference_mean'] for r in g])
        axes[0].plot(x,y,'o-',label=label,color=color)
        axes[0].fill_between(x,[r['hypoxia_difference_ci95'][0] for r in g],[r['hypoxia_difference_ci95'][1] for r in g],alpha=.15,color=color)
        axes[1].plot(x,[r['energy_difference_mean'] for r in g],'o-',label=label,color=color)
    for ax in axes:ax.axhline(0,color='black',linewidth=.8);ax.set_xlabel('True / assumed aeration transfer coefficient');ax.legend(fontsize=8)
    axes[0].set_ylabel('Hypoxia difference from hysteresis (h)');axes[1].set_ylabel('Energy difference from hysteresis (kWh)')
    fig.tight_layout();fig.savefig(ROOT/'figures/transfer_boundary.pdf');fig.savefig(ROOT/'figures/transfer_boundary.png',dpi=180)


if __name__=='__main__':main()
