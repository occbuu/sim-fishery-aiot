"""Physical serial conformance/robustness tests; no sensor/actuator/power claim."""
from pathlib import Path
from datetime import datetime,timezone
import serial,time,json,csv,random,statistics,math,hashlib,sys,argparse
ROOT=Path(__file__).resolve().parents[1]
def fnv(payload):
    h=2166136261
    for b in payload.encode('ascii'):h=((h^b)*16777619)&0xffffffff
    return h

def gate_step(previous,y,b,forecast,diag):
    q=2 if abs(b)>.72 else (1 if abs(b)>.36 else 0)
    correction=max(b,-.72) if q==2 and b<-.72 else b
    on=3.6+1.15 if q==2 and b>.72 else 3.6
    off=5.2+.45*(on-3.6);corrected=y-correction
    if y<3 or diag:return True
    if corrected<on or (q==0 and forecast-correction<3.6 and corrected<4.8):return True
    if corrected>off:return False
    return previous

class Reference:
    def __init__(self):self.raw=self.hyst=self.gate=self.veto=False
    def step(self,y,b,forecast,valid,diag):
        if not valid or not all(map(math.isfinite,(y,b,forecast))):self.hyst=self.gate=self.veto=True
        else:
            if y<3.6:self.raw=True
            elif y>5.2:self.raw=False
            self.hyst=self.raw
            self.gate=gate_step(self.gate,y,b,forecast,diag)
            candidate=gate_step(self.veto,y,b,forecast,diag)
            self.veto=bool((self.raw or diag) if b<0 else (candidate or self.raw)) or y<3
        return [int(self.hyst),int(self.gate),int(self.veto)]

def percentile(values,q):
    x=sorted(values);position=(len(x)-1)*q;a=int(position);b=min(a+1,len(x)-1)
    return x[a]+(x[b]-x[a])*(position-a)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',required=True);parser.add_argument('--label',required=True);parser.add_argument('--count',type=int,default=1000);args=parser.parse_args()
    run_id=args.label+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    log=(ROOT/'logs'/(run_id+'_serial.jsonl')).open('w',encoding='utf-8',buffering=1)
    def record(direction,data):log.write(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'monotonic_ns':time.perf_counter_ns(),'direction':direction,'hex':data.hex(),'text':data.decode('utf-8','replace')})+'\n')
    ser=serial.Serial();ser.port=args.port;ser.baudrate=115200;ser.timeout=.15;ser.dtr=False;ser.rts=False;ser.open();time.sleep(.5)
    def receive(prefix,timeout=4):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            data=ser.readline()
            if not data:continue
            record('rx',data)
            try:
                payload,digest=data.decode('ascii').strip().rsplit('|',1)
                if fnv(payload)!=int(digest,16):continue
                if payload.startswith(prefix):return payload
            except (ValueError,UnicodeDecodeError):continue
        raise TimeoutError('No matching reply: '+prefix)
    def request(payload,prefix=None):
        data=(payload+'|'+format(fnv(payload),'08x')+'\n').encode('ascii');record('tx',data);start=time.perf_counter_ns();ser.write(data);reply=receive(prefix or payload.split(',')[0]);return reply,(time.perf_counter_ns()-start)/1e6
    rows=[];failures=[];benches=[];faults=[]
    try:
        info,_=request('HELLO','INFO,');request('RESET','RESET_OK');ref=Reference()
        target=[(y,b,forecast,valid,diag) for y,b,forecast,valid,diag in [
            (6,0,6,1,0),(3.5,0,5,1,0),(4.4,0,5,1,0),(5.3,0,6,1,0),
            (3.4,-.7,4.8,1,0),(2.8,-2,6,1,0),(5.5,1,7,1,0),(6,0,6,1,1),
            (4,0,5,0,0),(4.2,0,5,1,0),(3.6,0,3.6,1,0),(5.2,0,5.2,1,0),
            (3,0,3,1,0),(4.8,.36,4.5,1,0),(5,.72,4,1,0),(5,-.72,4,1,0)]]
        rng=random.Random(20261030)
        target += [(round(rng.uniform(.8,10),6),round(rng.uniform(-2.2,2.2),6),round(rng.uniform(.8,10),6),int(rng.random()>.05),int(rng.random()<.03)) for _ in range(args.count)]
        (ROOT/'results'/(run_id+'_fixture.json')).write_text(json.dumps(target,indent=2),encoding='utf-8')
        for seq,(y,b,pred,valid,diag) in enumerate(target):
            payload=f'STEP,{seq},{y:.6f},{b:.6f},{pred:.6f},{valid},{diag}'
            reply,rtt=request(payload,f'RESULT,{seq},');a=reply.split(',');actual=list(map(int,a[2:5]));expected=ref.step(y,b,pred,valid,diag)
            row=dict(seq=seq,y=y,bias_estimate=b,forecast=pred,valid=valid,diag=diag,expected_hyst=expected[0],expected_gate=expected[1],expected_veto=expected[2],hyst=actual[0],gate=actual[1],veto=actual[2],kernel_us=int(a[5]),free_heap=int(a[6]),host_roundtrip_ms=rtt,match=actual==expected)
            rows.append(row)
            if actual!=expected:failures.append(row)
        for bad,expected in [(b'HELLO|00000000\n','ERR,CHECKSUM'),(b'X'*260+b'\n','ERR,OVERFLOW')]:
            record('tx',bad);ser.write(bad);faults.append({'test':expected,'reply':receive(expected),'pass':True})
        reply,_=request('NOT_A_COMMAND','ERR,COMMAND');faults.append({'test':'unknown_command','reply':reply,'pass':True})
        request('STEP,999999,4.000000,0.000000,5.000000,1,0','RESULT,999999,')
        timeout_reply=receive('TIMEOUT,2000,1,1,1',timeout=3.5);faults.append({'test':'host_silence_timeout','reply':timeout_reply,'pass':True})
        for _ in range(20):
            reply,rtt=request('BENCH','BENCH,');a=reply.split(',');benches.append({'calls':int(a[1]),'elapsed_us':int(a[2]),'free_heap':int(a[3]),'checksum':int(a[4]),'host_roundtrip_ms':rtt})
        request('RESET','RESET_OK')
        report=dict(run_id=run_id,port=args.port,board_label=args.label,device_info=info,physical_board=True,seed=20261030,fixture_count=len(rows),mismatches=len(failures),faults=faults,
            kernel_us={'median':statistics.median(r['kernel_us'] for r in rows),'p95':percentile([r['kernel_us'] for r in rows],.95),'p99':percentile([r['kernel_us'] for r in rows],.99),'maximum':max(r['kernel_us'] for r in rows),'zero_samples':sum(r['kernel_us']==0 for r in rows)},
            host_roundtrip_ms={'median':statistics.median(r['host_roundtrip_ms'] for r in rows),'p99':percentile([r['host_roundtrip_ms'] for r in rows],.99)},
            free_heap_min=min(r['free_heap'] for r in rows),benchmarks=benches,failures=failures,
            scope='Serial decision-kernel conformance and board-reported timing/heap. Bias estimate and forecast are host-supplied test inputs; no onboard estimator/forecaster, full pond HIL, external timing/power measurement, wet sensor or relay test. Benchmark elapsed includes periodic yield; single-call micros has finite resolution.',
            firmware_source_sha256=hashlib.sha256((ROOT/'firmware/src/main.cpp').read_bytes()).hexdigest())
        (ROOT/'results'/(run_id+'_summary.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
        with (ROOT/'results'/(run_id+'_samples.csv')).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        print(json.dumps({k:v for k,v in report.items() if k not in ['benchmarks','failures']},indent=2),flush=True)
        return 1 if failures else 0
    except Exception as e:
        (ROOT/'results'/(run_id+'_error.json')).write_text(json.dumps({'error':repr(e),'completed_samples':len(rows),'port':args.port},indent=2),encoding='utf-8');raise
    finally:ser.close();log.close()
if __name__=='__main__':sys.exit(main())
