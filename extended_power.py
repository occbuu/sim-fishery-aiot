"""Unmeasured motor/startup sensitivity, anchored to electrical input proxy.
2.2 kW is electrical running input at reference efficiency .85; it is NOT
divided by efficiency twice. Relative efficiency .85/eta is a sensitivity only.
"""
from run_revision import *
d=pd.read_csv(OUT/'comparators_trials.csv');rows=[]
for eta in (.75,.85,.95):
 for start_wh in (0.,10.,50.):
  for idle_w in (0.,2.,5.):
   for _,r in d.iterrows():
    # All traces start OFF. N_on=(transitions+terminal_state)/2.
    # Terminal state is not saved here; floor/ceil give rigorous +/- one start bounds.
    starts_low=np.floor(r.switches/2);starts_high=np.ceil(r.switches/2)
    idle=(720-r.aer_hours)*idle_w/1000
    rows.append(dict(eta=eta,start_wh=start_wh,idle_w=idle_w,trial=int(r.trial),policy=r.policy,
     energy_low=r.energy_kwh*.85/eta+starts_low*start_wh/1000+idle,
     energy_high=r.energy_kwh*.85/eta+starts_high*start_wh/1000+idle))
pd.DataFrame(rows).to_csv(OUT/'power_sensitivity.csv',index=False)
df=pd.DataFrame(rows);means=df.groupby(['eta','start_wh','idle_w','policy'])[['energy_low','energy_high']].mean().reset_index()
means.to_csv(OUT/'power_sensitivity_means.csv',index=False)
save('power_sensitivity',dict(design='27 unmeasured parameter combinations; efficiency anchor .85, efficiencies .75/.85/.95, startup 0/10/50 Wh per ON transition, idle 0/2/5 W. Start count bounded by floor/ceil(total transitions/2).',
    ranges=means.groupby('policy').agg(minimum=('energy_low','min'),maximum=('energy_high','max')).to_dict('index'),
    alarm_more_than_veto_all_settings=bool(all(g.set_index('policy').loc['alarm','energy_low']>g.set_index('policy').loc['veto','energy_high'] for _,g in means.groupby(['eta','start_wh','idle_w'])))))
