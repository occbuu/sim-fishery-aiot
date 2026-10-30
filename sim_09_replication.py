"""Review-triggered independent replication of the transfer-gain contrast.

Freeze the original map forecast. Three new 100-draw banks share draws across
six predeclared ratios. No parameter or endpoint is tuned to these outcomes.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sim_02_do_drift_control as pond

ROOT=Path(__file__).resolve().parent
SEED=20261028
GAINS=(.60,.65,.70,.75,.80,1.00)
BANKS=(12000,13000,14000)
N=100

def summarize(frame):
    rows=[]
    for (gain,bank),group in frame.groupby(['gain','bank']):
        wide=group.pivot(index='trial',columns='policy',values='hypoxia')
        assert len(wide)==N and not wide.isna().any().any()
        delta=(wide.proposed-wide.local_threshold).to_numpy()
        rng=np.random.default_rng(SEED+int(round(gain*100))+int(bank))
        means=rng.choice(delta,(5000,len(delta))).mean(axis=1)
        rows.append(dict(gain=float(gain),bank=int(bank),n=len(delta),mean=float(delta.mean()),
            ci95=np.quantile(means,[.025,.975]).tolist(),sd=float(delta.std(ddof=1)),
            fraction_more_hypoxia=float((delta>0).mean())))
    pooled=[]
    for gain,group in frame.groupby('gain'):
        wide=group.pivot(index=['bank','trial'],columns='policy',values='hypoxia')
        assert len(wide)==N*len(BANKS) and not wide.isna().any().any()
        delta=(wide.proposed-wide.local_threshold).to_numpy()
        rng=np.random.default_rng(SEED+50000+int(round(gain*100)))
        means=rng.choice(delta,(5000,len(delta))).mean(axis=1)
        energy=group.pivot(index=['bank','trial'],columns='policy',values='energy')
        pooled.append(dict(gain=float(gain),n=len(delta),mean=float(delta.mean()),
            ci95=np.quantile(means,[.025,.975]).tolist(),sd=float(delta.std(ddof=1)),
            monte_carlo_se=float(delta.std(ddof=1)/np.sqrt(len(delta))),
            fraction_more_hypoxia=float((delta>0).mean()),
            energy_difference=float((energy.proposed-energy.local_threshold).mean())))
    return rows,pooled

def main():
    coef,_=pond.train_clean_ar(pond.SEED)
    rows=[]
    for bank in BANKS:
        for gain in GAINS:
            for trial in range(N):
                seed=SEED+bank+trial
                sc=pond.draw_scenario(np.random.default_rng(seed),'positive',k_aer_scale=gain,perturb_gain=False)
                for policy in ('local_threshold','proposed'):
                    result=pond.rollout(sc,policy,14,coef)
                    rows.append(dict(gain=gain,bank=bank,trial=trial,seed=seed,policy=policy,
                        hypoxia=result['hypoxia_hours'],energy=result['energy_kwh']))
            print(f'bank {bank} ratio {gain:.2f}: complete',flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/'results/replication_trials.csv',index=False)
    per_bank,pooled=summarize(frame)
    report=dict(seed=SEED,bank_offsets=list(BANKS),draws_per_bank=N,gains=list(GAINS),
        forecast_training_seed=pond.SEED,per_bank=per_bank,pooled=pooled,
        design='Review-triggered replication; new draws from the same imposed generator. The six ratios were fixed before running. Pointwise paired percentile bootstrap, 5000 resamples; all 300 independent draws pooled per ratio.',
        scope='Sampling robustness within one simulator; not structural, sensor-model or field validation.')
    (ROOT/'results/replication_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8.2,3.8))
    for j,bank in enumerate(BANKS):
        r=[x for x in per_bank if x['bank']==bank]
        x=np.array([z['gain'] for z in r])+(j-1)*.004
        y=np.array([z['mean'] for z in r]);lo=np.array([z['ci95'][0] for z in r]);hi=np.array([z['ci95'][1] for z in r])
        ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt='o',capsize=2,alpha=.65,label=f'New bank {j+1} (100 draws)')
    ax.plot([z['gain'] for z in pooled],[z['mean'] for z in pooled],'kD--',lw=1,label='Pooled mean (300 draws)')
    ax.axhline(0,c='black',lw=.7);ax.set(xlabel='True / nominal aeration transfer ratio',ylabel='Gate minus hysteresis hypoxia (h / 30 d)')
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(ROOT.parent/'Paper1_FisheryAIoT_V3/figures/replication_banks.pdf')
    plt.close(fig)
    print(json.dumps(pooled,indent=2),flush=True)

if __name__=='__main__':main()
