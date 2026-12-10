"""Guard identity, verify full backup, erase flash and install Rev1 firmware."""
from pathlib import Path
import sys,subprocess,json,hashlib,shutil
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
PY=PROJECT/'.tooling/platformio-venv/Scripts/python.exe'
ESP=PROJECT/'.tooling/platformio-core/packages/tool-esptoolpy/esptool.py'
logdir=ROOT.parent/'logs';records=[]
def run(label,args):
    start=datetime.now(timezone.utc).isoformat();r=subprocess.run([str(PY),str(ESP)]+args,capture_output=True,text=True,timeout=600)
    (logdir/(label+'.txt')).write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
    records.append(dict(label=label,start_utc=start,command=[str(PY),str(ESP)]+args,exit_code=r.returncode))
    (ROOT.parent/'results/flash_commands.json').write_text(json.dumps(records,indent=2))
    if r.returncode:raise RuntimeError(label+' failed')
    return r.stdout
backups=[]
for board,port,mac,size,baud in [('esp8266','COM7','c8:c9:a3:2d:61:9f',0x400000,921600),('esp32s3','COM5','7c:e8:b1:a3:f3:64',0x1000000,2000000)]:
    base=['--port',port,'--baud',str(baud),'--chip',board]
    info=run(board+'_identity',base+['chip_id'])
    if mac not in info.lower():raise RuntimeError('Wrong chip identity')
    backup=ROOT/'backups'/(board+'_before_rev1.bin')
    if backup.stat().st_size!=size:raise RuntimeError('Incomplete backup')
    backups.append(dict(board=board,mac=mac,bytes=size,sha256=hashlib.sha256(backup.read_bytes()).hexdigest()))
    (ROOT.parent/'results/backup_manifest.json').write_text(json.dumps(backups,indent=2))
    if board=='esp32s3':
        security=run(board+'_security',base+['get_security_info'])
        if 'Flags: 0x00000000' not in security:raise RuntimeError('Unexpected security state')
    run(board+'_erase',base+['erase_flash'])
    for offset in (0,size-65536):
        probe=ROOT/'backups'/f'{board}_erased_{offset:x}.bin'
        run(board+f'_erased_read_{offset:x}',base+['read_flash',hex(offset),'0x10000',str(probe)])
        if probe.read_bytes()!=b'\xff'*65536:raise RuntimeError('Erase spot-check failed')
    env='esp8266_4m' if board=='esp8266' else 'esp32s3_16m'
    source=ROOT/'firmware/.pio/build'/env;art=ROOT/'firmware/artifacts'/env;art.mkdir(parents=True,exist_ok=True)
    for file in list(source.glob('*.bin'))+list(source.glob('*.elf')):shutil.copy2(file,art/file.name)
    if board=='esp8266':images=['0x0',str(art/'firmware.bin')]
    else:
        boot=PROJECT/'.tooling/platformio-core/packages/framework-arduinoespressif32/tools/partitions/boot_app0.bin'
        shutil.copy2(boot,art/'boot_app0.bin')
        images=['0x0',str(art/'bootloader.bin'),'0x8000',str(art/'partitions.bin'),'0xe000',str(art/'boot_app0.bin'),'0x10000',str(art/'firmware.bin')]
    run(board+'_flash',base+['write_flash','--flash_mode','dio','--flash_size','4MB' if board=='esp8266' else '16MB']+images)
    print(board,'erased, spot-checked blank, flashed with verified image hashes',flush=True)
