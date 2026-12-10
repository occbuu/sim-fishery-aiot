"""Retrospective runtime-matched timing counterfactual, selected on runtime only.
Narrow/wide pre-dawn windows bracket alarm mean runtime. Trial-order allocation
minimizes aggregate runtime mismatch without looking at oxygen outcomes.
This is an attribution comparison, not a deployable tuned scheduling policy.
"""
from run_revision import *
from schedule import predawn_active
coef,_=p.train_clean_ar(20261021);rows=[]
for i in range(30):
    sc=p.draw_scenario(np.random.default_rng(20261021+1000+i),'positive',perturb_gain=False)
    for steps in (66,67,68):
        base=Supervisor(sc['temp_w'])
        # Integer clock slots prevent floating modulo round-off from dropping
        # the first scheduled sample at non-binary fractions of an hour.
        def schedule(k,y,c,b,d,prev):return int(base(k,y,c,b,d,prev) or predawn_active(k,steps,p.STEPS_PER_DAY))
        r=p.rollout(sc,'proposed',14,coef,schedule)
        rows.append(dict(trial=i,width_steps=steps,**metrics(r)))
df=pd.DataFrame(rows);df.to_csv(OUT/'runtime_match_candidates.csv',index=False)
alarm=pd.read_csv(OUT/'comparators_trials.csv');target=float(alarm[alarm.policy=='alarm'].aer_hours.sum())
best=None
for lo,hi in ((66,67),(67,68)):
    for count in range(31):
        chosen=df[((df.trial<count)&(df.width_steps==hi))|((df.trial>=count)&(df.width_steps==lo))]
        error=abs(chosen.aer_hours.sum()-target)
        if best is None or error<best[0]:best=(error,chosen.copy(),lo,hi,count)
err,selected,lo,hi,count=best;selected.to_csv(OUT/'runtime_matched_trials.csv',index=False)
save('runtime_matched',dict(selection='Retrospective aggregate runtime matching only; first k trial IDs receive longer window, remaining IDs shorter. Oxygen outcomes not used for selection.',short_steps=lo,long_steps=hi,long_trials=count,
    target_runtime_h=target/30,residual_runtime_difference_h=float(selected.aer_hours.mean()-target/30),means=selected.mean(numeric_only=True).to_dict()))
print((OUT/'runtime_matched.json').read_text())
