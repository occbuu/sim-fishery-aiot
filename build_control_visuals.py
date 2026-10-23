"""Vector figures of implemented numerical policies and matched stress results."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sim_02_do_drift_control as pond
from sim_06_control_robustness import SEED,Supervisor,ResidualDetector,tou_rates,TOU

ROOT=Path(__file__).resolve().parent
PAPER=ROOT.parent/'Paper1_FisheryAIoT_V3'
OUT=ROOT/'results'


def closed_loop():
    fig,ax=plt.subplots(figsize=(9.8,4.7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ax.text(.5,.97,'Closed numerical loop: latent plant versus observed controller inputs',ha='center',fontsize=12,weight='bold')
    box(ax,.025,.65,.27,.18,'Pond state x(t)\nTrue transfer coefficient\nLatent; not controller inputs', '#e7f0f7')
    box(ax,.365,.65,.27,.18,'Sensor chain\nLag + imposed bias + noise\nObserved reading y(t)', '#f7efda')
    box(ax,.705,.65,.27,.18,'Nominal equilibrium fit\nObserved y + command history\nBias estimate -> candidate gate', '#e7f0f7')
    box(ax,.365,.22,.27,.19,'Veto supervision\nRaw hysteresis is command floor\nNegative estimate: raw/pulse\nMissing or raw <3: request ON', '#e2f0e6')
    box(ax,.025,.22,.27,.19,'Applied binary command u(t)\nNumerical aeration input\nNo physical relay verification', '#e2f0e6')
    for left,right in [(.295,.365),(.635,.705)]:ax.annotate('',xy=(right,.74),xytext=(left,.74),arrowprops=dict(arrowstyle='->',lw=1.4))
    ax.annotate('',xy=(.5,.41),xytext=(.5,.65),arrowprops=dict(arrowstyle='->',lw=1.4))
    ax.text(.51,.52,'raw y',fontsize=9)
    ax.annotate('',xy=(.295,.315),xytext=(.365,.315),arrowprops=dict(arrowstyle='->',lw=1.4))
    ax.annotate('',xy=(.16,.65),xytext=(.16,.41),arrowprops=dict(arrowstyle='->',lw=1.4))
    ax.text(.17,.52,'applied u',fontsize=9)
    ax.plot([.84,.84,.67,.67],[.65,.49,.49,.315],color='#34536d',lw=1.2)
    ax.annotate('',xy=(.635,.315),xytext=(.67,.315),arrowprops=dict(arrowstyle='->',lw=1.4))
    ax.text(.84,.38,'candidate + bias estimate',ha='center',fontsize=8)
    ax.text(.5,.08,'No latent x, true bias or true transfer coefficient enters the veto.\nA negative estimate alone does not force ON: raw hysteresis / pulse state is retained.',ha='center',fontsize=9)
    fig.savefig(PAPER/'figures/closed_loop_veto.pdf',bbox_inches='tight');plt.close(fig)


def reference_disagreement():
    sys.path.insert(0,str(ROOT.parent/'DataOpen'))
    from analyze_open_boundaries import flyover
    report=flyover(include_pairs=True);frame=pd.DataFrame(report.pop('pairs'))
    frame.to_csv(OUT/'fwi_reference_pairs.csv',index=False)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.6,3.7))
    for i,(pond,g) in enumerate(frame.groupby('pond',sort=True)):
        ax.scatter(g.reference_do,g.monitor_do,s=24,alpha=.8,color=plt.get_cmap('tab20')(i%20))
    low=float(frame[['reference_do','monitor_do']].min().min())-.3;high=float(frame[['reference_do','monitor_do']].max().max())+.3
    ax.plot([low,high],[low,high],'k--',lw=.8);ax.set(xlim=(low,high),ylim=(low,high),xlabel='Handheld ProDSS DO (mg/L)',ylabel='Deployed-monitor DO (mg/L)',title='48 pairs / 17 pond labels')
    edges=np.arange(np.floor(frame.signed_do.min())-.25,np.ceil(frame.signed_do.max())+.76,.5)
    bx.hist(frame.signed_do,bins=edges,color='#4b849e',edgecolor='white');bx.axvline(0,c='k',ls=':',lw=.8)
    bx.axvline(frame.signed_do.median(),color='#ac4827',ls='--',label=f'Median signed: {frame.signed_do.median():.2f}')
    bx.set(xlabel='Monitor minus ProDSS (mg/L)',ylabel='Number of pairs',title=f'Median absolute difference: {frame.absolute_do.median():.2f} mg/L');bx.legend(fontsize=8)
    for a in (ax,bx):a.grid(alpha=.15)
    fig.tight_layout();fig.savefig(PAPER/'figures/field_reference_disagreement.pdf');plt.close(fig)
    return report


def box(ax,x,y,w,h,text,color='#e7f0f7'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012',facecolor=color,edgecolor='#34536d'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)


def workflow():
    fig,ax=plt.subplots(figsize=(10,5.1));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ax.text(.27,.97,'Implemented numerical command supervision',ha='center',fontsize=12,weight='bold')
    box(ax,.025,.72,.48,.15,'Observed DO + candidate gate command\nRaw hysteresis: on <3.6; off >5.2 mg/L')
    box(ax,.025,.46,.48,.16,'Negative bias estimate? Retain raw hysteresis\nand scheduled pulse instead of upward correction\nOtherwise: candidate OR raw hysteresis')
    box(ax,.025,.20,.48,.16,'Missing or raw DO <3.0 mg/L: request aeration\nVeto-only: no residual-alarm actuation\nSupervised: confirmed residual alarm also requests ON')
    for top,bottom in [(.72,.62),(.46,.36)]:ax.annotate('',xy=(.265,bottom),xytext=(.265,top),arrowprops=dict(arrowstyle='->',lw=1.5))
    ax.text(.77,.97,'Separate identification stress experiment',ha='center',fontsize=11,weight='bold')
    box(ax,.565,.72,.41,.15,'Two ideal fixed-speed capacity stages\nu=0.5 for 3 h; u=1.0 for 3 h', '#f7efda')
    box(ax,.565,.46,.41,.16,'Fit gain + bias + initial DO\nKnown saturation and respiration\nFitted model omits membrane lag', '#f7efda')
    box(ax,.565,.20,.41,.16,'Assess errors as imposed sensor lag increases\nNo fitted gain is fed into the gate\nNo field excitation or calibration claimed', '#f7efda')
    for top,bottom in [(.72,.62),(.46,.36)]:ax.annotate('',xy=(.77,bottom),xytext=(.77,top),arrowprops=dict(arrowstyle='->',lw=1.5))
    ax.text(.5,.065,'The 75-minute scheduled gate pulse and the six-hour two-stage experiment are distinct.\nA 3 mg/L numerical evaluation floor is not a certified species-survival threshold.',ha='center',fontsize=9)
    fig.savefig(PAPER/'figures/control_workflow.pdf',bbox_inches='tight');plt.close(fig)


def paired_frontier():
    raw=pd.read_csv(OUT/'closed_loop_trials.csv');names={'local_threshold':'Hysteresis','proposed':'Gate','veto':'Veto','supervised':'Alarm-to-command'}
    fig,axes=plt.subplots(1,3,figsize=(10,3.4));rows=[]
    for ax,gain in zip(axes,[.7,1.,1.3]):
        group=raw[raw['case']==f'gain_{gain}'];points=[]
        for j,(method,label) in enumerate(names.items()):
            g=group[group.method==method];xy=g[['energy','hypoxia']].to_numpy();rng=np.random.default_rng(SEED+6500+j)
            sample=xy[rng.integers(0,len(xy),(5000,len(xy)))].mean(axis=1);mean=xy.mean(axis=0);lo,hi=np.quantile(sample,[.025,.975],axis=0)
            ax.errorbar(mean[0],mean[1],xerr=[[mean[0]-lo[0]],[hi[0]-mean[0]]],yerr=[[mean[1]-lo[1]],[hi[1]-mean[1]]],fmt='o',label=label,capsize=2)
            points.append(mean);rows.append(dict(gain=gain,method=method,n=len(g),energy=float(mean[0]),hypoxia=float(mean[1])))
        points=np.array(points);nd=[p for p in points if not any(np.all(q<=p) and np.any(q<p) for q in points)]
        nd=sorted(nd,key=lambda p:p[0]);ax.plot([p[0] for p in nd],[p[1] for p in nd],'k--',alpha=.35)
        ax.set(title=f'Transfer ratio {gain:.1f}',xlabel='Aeration energy (kWh / 30 d)',ylabel='Hypoxia (h / 30 d)');ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8);fig.tight_layout();fig.savefig(PAPER/'figures/energy_hypoxia_frontier.pdf');plt.close(fig)
    return rows


def structural_traces():
    coef,_=pond.train_clean_ar(SEED)
    train=pond.draw_scenario(np.random.default_rng(SEED+7),'none',drift_rate0=0.)
    tr=pond.rollout(train,'local_threshold',7,coef);residual=ResidualDetector().fit(tr['y'],train['temp_w'],tr['u'])
    cal=pond.draw_scenario(np.random.default_rng(SEED+8),'none',drift_rate0=0.)
    tr=pond.rollout(cal,'local_threshold',7,coef);threshold=float(np.quantile(residual.scores(tr['y'],cal['temp_w'],tr['u'])[1],.995))
    fig,axes=plt.subplots(3,1,figsize=(9,6.5),sharex=True);traces=[];metrics=[]
    for ax,exchange in zip(axes,[.2,1.,3.]):
        sc=pond.draw_scenario(np.random.default_rng(SEED+3000),'positive',perturb_gain=False);sc['two_layer_exchange']=exchange
        for method in ['local_threshold','supervised']:
            sup=Supervisor(sc['temp_w'],residual,threshold) if method=='supervised' else None
            out=pond.rollout(sc,'proposed' if sup else method,14,coef,sup)
            hidden=(out['x']>4.5)&(out['bottom']<2.)
            metrics.append(dict(exchange=exchange,method=method,trial=0,seed=SEED+3000,hidden_hours=float(hidden.sum()*pond.DT_HOURS)))
            for layer,key in [('surface','x'),('bottom','bottom')]:
                ax.plot(sc['t_hours'][::3]/24,out[key][::3],lw=.65,alpha=.85,label=f'{method}: {layer}',ls='-' if method=='local_threshold' else '--')
            if method=='local_threshold':ax.fill_between(sc['t_hours']/24,0,14,where=hidden,color='red',alpha=.10)
            traces.append(pd.DataFrame(dict(day=sc['t_hours']/24,exchange=exchange,method=method,surface=out['x'],bottom=out['bottom'])))
        ax.axhline(3,c='k',ls=':',lw=.6);ax.set(ylim=(0,14),ylabel='DO (mg/L)',title=f'Imposed exchange {exchange:g} / h');ax.grid(alpha=.2)
    axes[0].legend(fontsize=7,ncol=2,loc='upper right');axes[-1].set_xlabel('Day');fig.tight_layout();fig.savefig(PAPER/'figures/two_compartment_traces.pdf');plt.close(fig)
    pd.concat(traces).to_csv(OUT/'structural_trace_samples.csv',index=False)
    return metrics


def tables():
    from build_control_artifacts import table
    raw=pd.read_csv(OUT/'closed_loop_trials.csv');rows=[]
    for case in ['two_layer_0.2','two_layer_1.0','two_layer_3.0']:
        for method,label in [('local_threshold','Hysteresis'),('supervised','Alarm-to-command')]:
            g=raw[(raw['case']==case)&(raw.method==method)]
            rows.append(f"{case.split('_')[-1]} & {label} & {len(g)} & {g.hypoxia.mean():.2f} & {g.bottom_hypoxia.mean():.2f} & {g.energy.mean():.1f}")
    table('structural_stress.tex','rlrrrr',r'$k_e$ (h$^{-1}$) & Policy & $N$ & Surface hypoxia (h) & Bottom hypoxia (h) & Energy (kWh)',rows)
    raw=pd.read_csv(OUT/'tou_trials.csv');raw=raw[raw.schedule==2026];rows=[]
    for profile in ['Starter','Serviceable']:
        g=raw[raw.profile==profile];total=g.kwh_30d.sum();effective=g.cost_30d_vnd.sum()/total
        for label,field,rate in [('Low','offpeak_kwh',TOU['low_vnd_kwh']),('Normal','normal_kwh',TOU['normal_vnd_kwh']),('Peak','peak_kwh',TOU['peak_vnd_kwh'])]:
            rows.append(f"{profile} & {label} & {rate} & {100*g[field].sum()/total:.1f} & {effective:.0f} & {100*(1-effective/2204.0655):.1f}")
    table('tou_breakdown.tex','llrrrr',r'Profile & Period & VND/kWh & Runtime (\%) & Effective VND/kWh & Flat reduction (\%)',rows)


def main():
    workflow();closed_loop();field=reference_disagreement();points=paired_frontier();metrics=structural_traces();tables()
    (OUT/'control_visuals_summary.json').write_text(json.dumps(dict(frontier=points,structural_trace_metrics=metrics,
        field_reference=field,
        inference='Matched policy means and pointwise intervals; finite-policy nondominance, not a globally optimized frontier. Trace trial 0 is illustrative; separate table averages 30 draws. Not field measurements.'),indent=2))
    print('Control workflow, matched energy/hypoxia plot, structural traces and tables exported.')


if __name__=='__main__':main()
