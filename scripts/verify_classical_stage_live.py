"""Real CUDA stage migration: continuous 4 versus Drive-saved 2+2 updates.

Uses the same immutable plan/source/data for both branches. The Drive branch
becomes the subsequent full-stage recovery point; no mocked transport is used.
"""
from __future__ import annotations
import argparse
import gc
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compare(a, b, path='state'):
    import torch
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            raise AssertionError('tensor mismatch: ' + path)
    elif isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise AssertionError('mapping mismatch: ' + path)
        for key in a:
            compare(a[key], b[key], path + '.' + str(key))
    elif isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            raise AssertionError('sequence mismatch: ' + path)
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + '[' + str(i) + ']')
    elif type(a) is not type(b) or a != b:
        raise AssertionError('value mismatch: ' + path)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('repo','packed','plan','parent-checkpoint','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--folder-id',required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/'launch.lock').open('a+')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError('original proof driver still owns this output directory') from exc
    lock.seek(0);lock.truncate();lock.write(json.dumps({'pid':os.getpid(),'command':sys.argv}));lock.flush()
    if (a.out/'proof.json').exists():
        raise FileExistsError('completed proof already exists; inspect instead of rerunning')
    operation=a.out/'operation.json'
    if operation.exists():
        previous=json.loads(operation.read_text())
        command_file=Path('/proc')/str(previous['pid'])/'cmdline'
        current=command_file.read_bytes().decode(errors='replace').rstrip('\0').split('\0') if command_file.exists() else []
        raise RuntimeError('previous proof operation exists; inspect its PID/command/log instead of restarting: '+json.dumps({'operation':previous,'current_command':current}))
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    if str(torch.__version__)!='2.14.1+cu130': raise RuntimeError('proof runtime differs from planned T4 runtime')
    sys.path.insert(0,str(a.repo/'scripts'))
    from drive_checkpointing import DriveCheckpointStore,build_drive_service,STATE_KEYS
    import google.auth
    credentials,_=google.auth.default()
    service=build_drive_service(credentials)
    plan=json.loads(a.plan.read_text())
    store=DriveCheckpointStore(service,a.folder_id,plan['run_id'],a.out/'proof-discovery')
    # An interrupted proof must be inspected deliberately, never reset/re-dispatch.
    if list((a.out/'continuous').glob('checkpoint*.pt')) or list((a.out/'split-first').glob('checkpoint*.pt')):
        raise RuntimeError('partial proof exists; inspect its original operations and receipts')
    base=[sys.executable,str(a.repo/'scripts/continue_classical.py'),'--plan',str(a.plan),
          '--packed',str(a.packed),'--parent-checkpoint',str(a.parent_checkpoint),'--device','cuda',
          '--save-every','250','--save-seconds','300','--eval-every','500','--eval-batches','8','--generation-tokens','120']
    import continue_classical as runner
    probe=runner.parser().parse_args(base[2:]+['--out',str(a.out/'continuous'),'--pilot-updates','4'])
    _,_,fingerprint,*_=runner.prepare(probe)
    if store.latest_verified(fingerprint) is not None:
        raise RuntimeError('cloud stage already exists; inspect its original operation before any proof branch')
    def run(name,n,cloud):
        out=a.out/name;out.mkdir(exist_ok=True)
        command=base+['--out',str(out),'--pilot-updates',str(n)]
        if cloud: command+=['--folder-id',a.folder_id,'--journal-dir',str(a.out/'upload-journal')]
        print('PROOF_START',json.dumps({'name':name,'command':command}),flush=True)
        with (out/'full_train.log').open('w') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUNBUFFERED':'1'})
            (a.out/'operation.json').write_text(json.dumps({'pid':process.pid,'command':command,'out':str(out),'log':str(out/'full_train.log')}))
            code=process.wait()
        if code: raise RuntimeError(name+' failed exit '+str(code)+'; inspect '+str(out/'full_train.log'))
        result=json.loads((out/'result.json').read_text())
        if result['updates_this_run']!=n or result['stop_reason']!='pilot_boundary':
            raise AssertionError('pilot did not consume requested healthy updates: '+name)
        return result
    continuous=run('continuous',4,False)
    if continuous['fingerprint']!=fingerprint: raise AssertionError('preflight identity changed')
    first=run('split-first',2,True)
    second=run('split-resumed',2,True)
    if first['updates']!=2 or second['updates']!=4 or second['resume_from'] is None:
        raise AssertionError('unexpected restored update counts')
    fresh=DriveCheckpointStore(service,a.folder_id,plan['run_id'],a.out/'fresh-readback-journal')
    download=a.out/'readback_step4.pt'
    receipt=fresh.restore_latest(fingerprint,download)
    if receipt is None or receipt['updates']!=4 or sha(download)!=receipt['sha256']:
        raise AssertionError('fresh Drive restore mismatch')
    local=torch.load(continuous['checkpoint'],map_location='cpu',weights_only=True)
    restored=torch.load(download,map_location='cpu',weights_only=True)
    if not STATE_KEYS <= restored.keys(): raise AssertionError('missing complete state keys')
    compare(local,restored)
    config=restored['config']
    if config['device']!='cuda' or config['torch_version']!=str(torch.__version__):
        raise AssertionError('runtime evidence mismatch')
    report={'passed':True,'scope':'real CUDA continuous4 versus Drive2+2; exact complete state comparison',
       'fingerprint':fingerprint,'data_identity':plan['data_identity'],'device':'cuda',
       'gpu':torch.cuda.get_device_name(),'torch_version':str(torch.__version__),
       'finite_loss':all(__import__('math').isfinite(r['validation_after']['nll']) for r in (continuous,first,second)),
       'updates':4,'restored_updates':2,'actual_optimizer_updates_after_restore':2,
       'cloud_checkpoint':receipt,'fresh_download_sha256_verified':True,'full_state_restored':True,
       'complete_state_exactly_equal':True,'compared_state_keys':sorted(restored),
       'plan_sha256':sha(a.plan),'source_revision':config['source_revision'],
       'runner_sha256':sha(a.repo/'scripts/continue_classical.py'),'proof_script_sha256':sha(__file__),
       'continuous_result':continuous,'first_result':first,'resumed_result':second}
    del local,restored;gc.collect()
    for name in ('gpu_pilot','gpu_resume'):
        (a.packed/(name+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    approval=json.loads((a.packed/'training_approval.json').read_text())
    for name in ('gpu_pilot','gpu_resume'):
        approval['gates'][name]=True
        approval.setdefault('evidence',{})[name]={'file':name+'.json','sha256':sha(a.packed/(name+'.json'))}
    (a.packed/'training_approval.json').write_text(json.dumps(approval,ensure_ascii=False,indent=2)+'\n')
    (a.out/'proof.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('GPU_STAGE_PROOF_PASSED',json.dumps({k:report[k] for k in ('passed','fingerprint','updates','complete_state_exactly_equal','cloud_checkpoint')}),flush=True)

if __name__=='__main__': main()
