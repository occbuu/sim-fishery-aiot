"""Primary physical-outcome tables for the focused numerical control paper."""
from pathlib import Path
import json,shutil

ROOT=Path(__file__).resolve().parent
PAPER=ROOT.parent/'Paper1_FisheryAIoT_V3'


def table(name,cols,header,rows):
    text=[r'\begin{tabular}{'+cols+'}',r'\toprule',header+r' \\',r'\midrule']+[x+r' \\' for x in rows]+[r'\bottomrule',r'\end{tabular}']
    (PAPER/'tables'/name).write_text('\n'.join(text),encoding='utf-8')


def main():
    base=json.loads((ROOT/'results/do_drift_control_summary.json').read_text())
    labels={'local_threshold':'Hysteresis','naive_edge_ar':'Local forecast','ident_pulse':'Pulse only','proposed':'Equilibrium gate','cloud_ar':'Cloud forecast'}
    rows=[]
    for mode in ('positive','negative'):
        for policy in labels:
            r=base[mode]['policies'][policy]
            rows.append(f"{mode.title()} & {labels[policy]} & {r['hypoxia_hours_mean']:.2f} & {r['energy_kwh_mean']:.1f} & {r['false_aer_hours_mean']:.2f}")
    table('primary_control.tex','llrrr','Drift & Policy & Hypoxia (h) & Energy (kWh) & False aeration (h)',rows)
    stress=json.loads((ROOT/'results/control_robustness_summary.json').read_text())
    rows=[]
    for r in stress['closed_loop']['summary']:
        if r['case'] in ('gain_0.7','gain_1.0','negative_drift'):
            name={'proposed':'Equilibrium gate','local_threshold':'Hysteresis','veto':'Veto','supervised':'Alarm-to-command'}[r['method']]
            rows.append(f"{r['case'].replace('_',' ')} & {name} & {r['hypoxia']['mean']:.2f} & {r['energy']['mean']:.1f}")
    table('primary_supervision.tex','llrr','Scenario & Policy & Hypoxia (h) & Energy (kWh)',rows)
    boundary=json.loads((ROOT/'results/transfer_boundary_summary.json').read_text())
    rows=[]
    for r in boundary['summary']:
        if r['policy']=='proposed' and r['gain'] in (.6,.65,.7,.75,.8,1.,1.4):
            low,high=r['hypoxia_difference_ci95']
            rows.append(f"{r['gain']:.2f} & {r['hypoxia_difference_mean']:.2f} & {low:.2f} to {high:.2f} & {r['energy_difference_mean']:.1f}")
    table('transfer_boundary.tex','rrlr',r'Transfer ratio & $\Delta$ hypoxia (h) & Pointwise bootstrap 95\% & $\Delta$ energy (kWh)',rows)
    shutil.copy2(ROOT/'figures/transfer_boundary.pdf',PAPER/'figures/transfer_boundary.pdf')
    blocks=json.loads((ROOT/'results/block_comparison_summary.json').read_text())
    cells={(r['bank'],r['forecast']):r for r in blocks['cells']}
    a=cells['original50','map30']['mean'];b=cells['supervision30','map30']['mean'];c=cells['map30','map30']['mean']
    spread=max(max(r['mean'] for r in blocks['cells'] if r['bank']==bank)-min(r['mean'] for r in blocks['cells'] if r['bank']==bank) for bank in blocks['scenario_seeds'])
    (PAPER/'tables/block_comparison_findings.tex').write_text(
        "The three 0.70 blocks are not repeated estimates from identical inputs. All already disable the transfer-gain and photosynthesis-gain multipliers; switching off those perturbations therefore does not explain the discrepancy. "
        "Weather, process noise, measurement noise and fouling draws are paired within each block but differ between seed banks. The frozen forecast is also trained with different seeds. "
        f"A counterfactual replay crosses all three frozen forecasts with the original 50, supervision 30 and map 30 scenario banks (440 rollouts; Supplement). Holding the map forecast fixed gives mean gate-minus-hysteresis hypoxia of {a:.2f}, {b:.2f} and {c:.2f} h across those banks. "
        f"Changing only the forecast within a bank produces a mean-effect spread no larger than {spread:.2f} h, and all paired map-forecast versus alternative-forecast intervals include zero. "
        "Thus sampled scenario histories account for much of the observed block difference in this replay; the individual contributions of weather, noise and fouling are not separately identified. The response curve is conditional on its scenario bank and frozen forecast, not only the nominal transfer ratio.",encoding='utf-8')
    design=[]
    names={'original50':'Original','supervision30':'Supervision','map30':'Map'}
    for name,seeds in blocks['scenario_seeds'].items():
        step=seeds[1]-seeds[0]
        design.append(f"{names[name]} & {len(seeds)} & {seeds[0]} + {step}i & {blocks['forecast_seeds'][name]} & Off / off")
    table('block_design.tex','lrrrl',r'Block & $N$ & Scenario seed ($i=0,\ldots,N-1$) & Forecast seed & Gain / photo noise',design)
    import subprocess,sys
    subprocess.run([sys.executable,str(ROOT.parent/'build_manuscript_references.py')],check=True)
    print('Focused control tables and gain-response figure exported.')


if __name__=='__main__':main()
