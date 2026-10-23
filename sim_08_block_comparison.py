"""Cross frozen forecast seeds and scenario banks at transfer ratio 0.70.

All banks disable plant-gain and photosynthesis-gain multipliers, exactly as
their original 0.70 experiments. This is a numerical attribution check, not
new field calibration or a pooled operating-limit estimate.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sim_02_do_drift_control as pond

ROOT=Path(__file__).resolve().parent
SEED=20261021
FORECASTS={'original50':pond.SEED+7,'supervision30':SEED,'map30':pond.SEED}
BANKS={'original50':[pond.SEED+420000+17*i for i in range(50)],
       'supervision30':[SEED+1000+i for i in range(30)],
       'map30':[SEED+8000+i for i in range(30)]}


def paired_summary(differences, seed):
    a=np.asarray(differences,dtype=float)
    means=np.random.default_rng(seed).choice(a,(5000,len(a)),replace=True).mean(axis=1)
    return dict(n=len(a),mean=float(a.mean()),ci95=[float(v) for v in np.quantile(means,[.025,.975])])


def main():
    coefficients={key:pond.train_clean_ar(seed)[0] for key,seed in FORECASTS.items()}
    rows=[]
    for bank,seeds in BANKS.items():
        for i,seed in enumerate(seeds):
            scenario=pond.draw_scenario(np.random.default_rng(seed),'positive',k_aer_scale=.70,perturb_gain=False)
            baseline=pond.rollout(scenario,'local_threshold',14,coefficients['original50'])
            for model,coef in coefficients.items():
                result=pond.rollout(scenario,'proposed',14,coef)
                rows.append(dict(bank=bank,trial=i,scenario_seed=seed,forecast=model,
                                 hysteresis_hypoxia=baseline['hypoxia_hours'],
                                 gate_hypoxia=result['hypoxia_hours'],
                                 difference=result['hypoxia_hours']-baseline['hypoxia_hours']))
        print('Completed block',bank,flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/'results/block_comparison_trials.csv',index=False)
    cells=[]
    for b,bank in enumerate(BANKS):
        for j,forecast in enumerate(FORECASTS):
            g=frame[(frame.bank==bank)&(frame.forecast==forecast)]
            cells.append(dict(bank=bank,forecast=forecast,gate_mean=float(g.gate_hypoxia.mean()),
                              hysteresis_mean=float(g.hysteresis_hypoxia.mean()),
                              **paired_summary(g.difference,SEED+9100+3*b+j)))
    # Each contrast below is paired on identical scenario draws within a bank.
    contrasts=[]
    for b,bank in enumerate(BANKS):
        g=frame[frame.bank==bank].pivot(index='trial',columns='forecast',values='difference')
        for j,model in enumerate(('original50','supervision30')):
            contrasts.append(dict(bank=bank,contrast='map30 minus '+model,
                                  **paired_summary(g['map30']-g[model],SEED+9200+2*b+j)))
    result=dict(transfer_ratio=.70,clean_days=14,drift='positive',
                perturb_gain=False,photosynthesis_multiplier=1.0,
                forecast_seeds=FORECASTS,scenario_seeds=BANKS,
                coefficients={k:[float(v) for v in a] for k,a in coefficients.items()},
                cells=cells,forecast_contrasts=contrasts,rollouts=440,
                scope='Fixed-bank counterfactual replay; pointwise descriptive paired bootstrap, not independent farm evidence.')
    (ROOT/'results/block_comparison_summary.json').write_text(json.dumps(result,indent=2))
    lines=[r'\begin{tabular}{llrrl}',r'\toprule',
           r'Scenario bank & Frozen forecast & $N$ & Gate $-$ hysteresis (h) & Pointwise 95\% interval \\',r'\midrule']
    names={'original50':'Original','supervision30':'Supervision','map30':'Map'}
    for r in cells:
        lo,hi=r['ci95']
        lines.append(f"{names[r['bank']]} & {names[r['forecast']]} & {r['n']} & {r['mean']:.2f} & {lo:.2f} to {hi:.2f}"+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    paper=ROOT.parent/'Paper1_FisheryAIoT_V3'
    (paper/'tables/block_comparison.tex').write_text('\n'.join(lines),encoding='utf-8')
    print('Cross-block comparison written: 440 rollouts.',flush=True)


if __name__=='__main__':main()
