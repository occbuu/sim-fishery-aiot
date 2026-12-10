"""Causal controller-HIL: board command is applied to next numerical interval.
No physical aerator/sensor/power instrumentation. Forecast and estimator on MCU.
"""
from pathlib import Path
import sys,time,json,csv,hashlib,argparse
import numpy as np
import serial
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent))
import sim_02_do_drift_control as p
sys.path.insert(0,str(ROOT/'host'))
from collect_serial import fnv
from datetime import datetime,timezone

def main():
    a=argparse.ArgumentParser();a.add_argument('--port',required=True);a.add_argument('--board',required=True);args=a.parse_args()
    out=ROOT.parent/'results';logs=ROOT.parent/'logs'
    seriallog=(logs/(args.board+'_onboard_serial.jsonl')).open('w',encoding='utf-8',buffering=1)
    ser=serial.Serial();ser.port=args.port;ser.baudrate=115200;ser.timeout=.1;ser.dtr=False;ser.rts=False;ser.open();time.sleep(.5)
    def record(direction,data):seriallog.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),monotonic_ns=time.perf_counter_ns(),direction=direction,hex=data.hex()))+'\n')
    def request(payload,prefix):
        data=(payload+'|'+format(fnv(payload),'08x')+'\n').encode();record('tx',data);start=time.perf_counter_ns();ser.write(data)
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            raw=ser.readline()
            if not raw:continue
            record('rx',raw)
            try:
                text,digest=raw.decode('ascii').strip().rsplit('|',1)
                if fnv(text)==int(digest,16) and text.startswith(prefix):return text,(time.perf_counter_ns()-start)/1e6
            except (ValueError,UnicodeDecodeError):pass
        raise TimeoutError(prefix)
    rows=[];runs=[];coef,_=p.train_clean_ar(p.SEED)
    original_n=p.TOTAL_STEPS
    try:
        info,_=request('HELLO','INFO,')
        for gain in (.7,1.):
            p.TOTAL_STEPS=original_n
            full=p.draw_scenario(np.random.default_rng(20261210+1000),'positive',k_aer_scale=gain,perturb_gain=False)
            p.TOTAL_STEPS=864
            sc={k:(v[:864] if isinstance(v,np.ndarray) else v) for k,v in full.items()}
            for mode in (0,1):
                request('RESET','RESET_OK');history=[5.8];rawstate=0;runrows=[]
                def control(k,y,candidate,b,diag,previous):
                    nonlocal rawstate
                    history.append(float(y))
                    pred=float(y) if k<12 else float(p._features(y,history[k-6],history[k-12],sc['hour_of_day'][k],previous)@coef)
                    if y<3.6:rawstate=1
                    elif y>5.2:rawstate=0
                    expected=int(candidate if mode==0 else ((rawstate or diag) if b<0 else (candidate or rawstate)) or y<3)
                    cmd=f'AUTO,{k},{y:.12f},{sc["hour_of_day"][k]:.12f},{sc["do_sat"][k]:.12f},0,{mode}'
                    reply,rtt=request(cmd,f'AUTO_RESULT,{k},');v=reply.split(',');actual=int(v[2]);prediction=float(v[3]);bias=float(v[4])
                    row=dict(board=args.board,gain=gain,mode=mode,step=k,requested=expected,received=actual,applied=actual,host_forecast=pred,board_forecast=prediction,host_bias=b,board_bias=bias,
                        forecast_error=abs(pred-prediction),bias_error=abs(b-bias),kernel_us=int(v[5]),free_heap=int(v[6]),rtt_ms=rtt,command_match=actual==expected)
                    rows.append(row);runrows.append(row)
                    return actual
                r=p.rollout(sc,'proposed',14,coef,control)
                runs.append(dict(gain=gain,mode=mode,frames=len(runrows),command_mismatches=sum(not x['command_match'] for x in runrows),
                    max_forecast_error=max(x['forecast_error'] for x in runrows),max_bias_error=max(x['bias_error'] for x in runrows),
                    hypoxia_h=r['hypoxia_hours'],energy_proxy_kwh=r['energy_kwh'],scope='72-hour numerical plant; actual returned MCU command drives each subsequent interval'))
                print(args.board,gain,mode,runs[-1],flush=True)
        request('RESET','RESET_OK')
        with (out/(args.board+'_onboard_samples.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        report=dict(board=args.board,port=args.port,device_info=info,runs=runs,frames=len(rows),
            command_mismatches=sum(not x['command_match'] for x in rows),max_forecast_error=max(x['forecast_error'] for x in rows),max_bias_error=max(x['bias_error'] for x in rows),
            kernel_us_quantiles=np.quantile([x['kernel_us'] for x in rows],[.5,.95,.99,1]).tolist(),minimum_observed_heap=min(x['free_heap'] for x in rows),
            rtt_ms_quantiles=np.quantile([x['rtt_ms'] for x in rows],[.5,.95,.99,1]).tolist(),firmware_sha256=hashlib.sha256((ROOT/'firmware/src/main.cpp').read_bytes()).hexdigest(),
            pass_all=all(x['command_match'] and x['forecast_error']<1e-8 and x['bias_error']<1e-8 for x in rows),
            limitations='Single physical board per family. Accelerated simulation clock; no physical DO sensor, relay, external power/deadline measurement or 30-day soak. S and clock supplied by host; forecast/bias calculated on board.')
        (out/(args.board+'_onboard_summary.json')).write_text(json.dumps(report,indent=2))
        if not report['pass_all']:raise RuntimeError('Onboard conformance failure; inspect samples')
    finally:
        p.TOTAL_STEPS=original_n;ser.close();seriallog.close()
if __name__=='__main__':main()
