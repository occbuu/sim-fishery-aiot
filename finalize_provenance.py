from pathlib import Path
import json,hashlib,sys,platform,importlib.metadata as meta
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
old=ROOT/'results/run_manifest.json';saved=ROOT/'results/run_manifest_initial.json'
if old.exists() and not saved.exists():saved.write_bytes(old.read_bytes())
if old.exists() and 'elapsed_s' in json.loads(old.read_text(encoding='utf-8')) and (ROOT/'logs/numerical_release_run.txt').exists():
    (ROOT/'results/run_manifest_release.json').write_bytes(old.read_bytes())
files=[]
for path in sorted(ROOT.rglob('*')):
    if not path.is_file() or any(x in path.parts for x in ('__pycache__','.pio','backups','.git')):continue
    if path.name in ('provenance_manifest.json','run_manifest.json'):continue
    files.append(dict(path=str(path.relative_to(PROJECT)).replace('\\','/'),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
manifest=dict(prepared_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,platform=platform.platform(),
    packages={p:meta.version(p) for p in ('numpy','pandas','scipy','matplotlib')},
    hardware_toolchain='PlatformIO 6.2.0 / pyserial 3.5 in .tooling/platformio-venv; platforms and board build settings pinned in firmware/platformio.ini. Resolved build output in logs.',
    scope='Final reproduction sources. Initial numerical run was followed by plant+membrane refinement, runtime-only matching, electrical sensitivity, purged-holdout sensitivity and physical-board runs. A final complete numerical rerun is recorded in logs/numerical_release_run.txt and results/run_manifest_release.json. Initial run manifest is preserved separately; final hashes identify the reproduction version.',
    flash_backups='Full original-before-Rev1 images kept local under hardware/backups; excluded from distributable package. Hashes and byte sizes retained in results/backup_manifest.json.',files=files)
(ROOT/'results/provenance_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(ROOT/'results/run_manifest.json').write_text(json.dumps(dict(prepared_utc=manifest['prepared_utc'],scope=manifest['scope'],seed=20261210,script_sha256=hashlib.sha256((ROOT/'run_revision.py').read_bytes()).hexdigest(),simulator_sha256=hashlib.sha256((PROJECT/'simulateCode/sim_02_do_drift_control.py').read_bytes()).hexdigest()),indent=2),encoding='utf-8')
(ROOT/'requirements-tested.txt').write_text('\n'.join(f'{p}=={v}' for p,v in manifest['packages'].items())+'\n',encoding='utf-8')
(ROOT/'requirements-hardware.txt').write_text('platformio==6.2.0\npyserial==3.5\n',encoding='utf-8')
print('Provenance:',len(files),'files; private flash images excluded')
