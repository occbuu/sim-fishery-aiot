"""Revision vector figures from frozen outcomes; no selective outcome changes."""
from run_revision import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
PAPER_ROOT=ROOT.parent/'Paper1/IEEEAccess/Rev1'
LATEX_ROOT=PAPER_ROOT/'IEEEAccess_Rev1_MainManuscript_LaTeX'
FIG=(LATEX_ROOT if LATEX_ROOT.is_dir() else PAPER_ROOT)/'figures'
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':12,'axes.labelsize':12,'axes.titlesize':12,'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':11,'pdf.fonttype':42,'savefig.bbox':'tight'})

def finish(fig,name):fig.tight_layout();fig.savefig(FIG/(name+'.pdf'));plt.close(fig)

def existing():
    # Replace the crowded baseline composite with two readable full-width panels.
    old=json.loads((ROOT/'results/do_drift_control_summary.json').read_text());fig,ax=plt.subplots(1,2,figsize=(9,3.9))
    names={'local_threshold':'Hysteresis','naive_edge_ar':'Local forecast','ident_pulse':'Pulse only','proposed':'Gate','cloud_ar':'Cloud forecast'}
    for axis,mode in zip(ax,('positive','negative')):
        for j,(key,name) in enumerate(names.items()):
            d=old[mode]['policies'][key];axis.errorbar(d['energy_kwh_mean'],d['hypoxia_hours_mean'],yerr=d['hypoxia_hours_sd'],fmt='o',capsize=3,label=name)
        axis.set(xlabel='Energy proxy (kWh / 30 d)',ylabel='Hypoxia (h / 30 d)',title=mode.capitalize()+' probe drift');axis.grid(alpha=.2)
    ax[1].legend(loc='upper right',fontsize=10);finish(fig,'fig3_do_drift_control_simulation')
    bd=json.loads((ROOT/'results/transfer_boundary_summary.json').read_text())['summary'];fig,axes=plt.subplots(1,2,figsize=(9,3.9))
    for policy,label,color in [('proposed','Gate','#b65b3f'),('veto','Veto','#207c80')]:
        g=[r for r in bd if r['policy']==policy];x=[r['gain'] for r in g]
        axes[0].plot(x,[r['hypoxia_difference_mean'] for r in g],'o-',label=label,color=color)
        axes[0].fill_between(x,[r['hypoxia_difference_ci95'][0] for r in g],[r['hypoxia_difference_ci95'][1] for r in g],alpha=.16,color=color)
        axes[1].plot(x,[r['energy_difference_mean'] for r in g],'o-',label=label,color=color)
    for a in axes:a.axhline(0,c='k',lw=.7);a.set_xlabel('True / assumed transfer ratio');a.legend();a.grid(alpha=.2)
    axes[0].set_ylabel('Hypoxia difference (h / 30 d)');axes[1].set_ylabel('Energy difference (kWh / 30 d)');finish(fig,'transfer_boundary')
    rep=json.loads((ROOT/'results/replication_summary.json').read_text());fig,a=plt.subplots(figsize=(8.8,3.9))
    for j,bank in enumerate(rep['bank_offsets']):
        g=[r for r in rep['per_bank'] if r['bank']==bank];x=np.array([r['gain'] for r in g])+(j-1)*.004;y=np.array([r['mean'] for r in g])
        a.errorbar(x,y,yerr=[y-np.array([r['ci95'][0] for r in g]),np.array([r['ci95'][1] for r in g])-y],fmt='o',capsize=3,label=f'Bank {j+1}, 100 draws')
    a.plot([r['gain'] for r in rep['pooled']],[r['mean'] for r in rep['pooled']],'kD--',label='Pooled, 300 draws');a.axhline(0,c='k',lw=.7)
    a.set(xlabel='True / assumed transfer ratio',ylabel='Gate minus hysteresis hypoxia (h / 30 d)');a.legend(fontsize=10);a.grid(alpha=.2);finish(fig,'replication_banks')
    d=pd.read_csv(ROOT/'results/fwi_reference_pairs.csv');x=d.reference_do;y=d.monitor_do;delta=y-x;mean=delta.mean();sd=delta.std()
    fig,(a,b)=plt.subplots(1,2,figsize=(9.2,3.9));colors=pd.Categorical(d.pond).codes
    a.scatter(x,y,c=colors,cmap='tab20',s=28);a.plot([0,12],[0,12],'k--',label='Equality');m,c=np.polyfit(x,y,1);xx=np.array([x.min(),x.max()]);a.plot(xx,m*xx+c,label='Descriptive OLS')
    a.set(xlabel='Handheld DO (mg/L)',ylabel='Monitor DO (mg/L)',xlim=(min(x.min(),y.min())-.3,max(x.max(),y.max())+.3));a.legend(fontsize=10)
    b.scatter((x+y)/2,delta,c=colors,cmap='tab20',s=28);b.axhline(mean,c='r',label='Mean difference');b.axhline(mean-1.96*sd,ls='--',c='grey',label='Mean +/- 1.96 SD');b.axhline(mean+1.96*sd,ls='--',c='grey')
    b.set(xlabel='Mean DO (mg/L)',ylabel='Monitor minus handheld (mg/L)');b.legend(fontsize=9)
    for axis in (a,b):axis.grid(alpha=.2)
    finish(fig,'field_reference_disagreement')
    d=pd.read_csv(ROOT/'results/structural_trace_samples.csv');fig,axes=plt.subplots(3,1,figsize=(9.2,7.7),sharex=True)
    for a,ex in zip(axes,(.2,1.,3.)):
        for method,name,ls in [('local_threshold','Hysteresis','-'),('supervised','Alarm-to-command','--')]:
            g=d[(d.exchange==ex)&(d.method==method)].iloc[::3]
            for layer,color in [('surface','#306aa4'),('bottom','#ba522b')]:a.plot(g.day,g[layer],ls=ls,color=color,lw=.8,label=name+': '+layer)
        h=d[(d.exchange==ex)&(d.method=='local_threshold')];a.fill_between(h.day,0,14,where=(h.surface>4.5)&(h.bottom<2),color='red',alpha=.10)
        a.axhline(3,c='k',ls=':',lw=.8);a.set(ylabel='DO (mg/L)',ylim=(0,14),title=f'Exchange {ex:g} per hour');a.grid(alpha=.2)
    axes[0].legend(ncol=2,fontsize=10);axes[-1].set_xlabel('Simulation time (days)');finish(fig,'two_compartment_traces')
    # Existing semantic diagram and matched frontier: rebuild from source with larger explicit fonts.
    import types,re
    source=(ROOT/'build_control_visuals.py').read_text()
    source=re.sub(r'fontsize=(\d+(?:\.\d+)?)',lambda m:'fontsize='+str(max(11.,float(m[1]))),source)
    module=types.ModuleType('revision_visuals');module.__file__=str(ROOT/'build_control_visuals.py');exec(compile(source,module.__file__,'exec'),module.__dict__)
    module.PAPER=FIG.parent;module.closed_loop();module.paired_frontier()

if __name__=='__main__':existing();print('Seven manuscript vector figures rebuilt')
