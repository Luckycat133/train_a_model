"""Real CPU state recovery, full coverage tails and data identity refusal."""
import hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
import numpy as np
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1];SCRIPT=ROOT/'scripts/pretrain_classical.py'
def equal(a,b):
 if torch.is_tensor(a):return torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b

def run(*args,success=True):
 r=subprocess.run([sys.executable,str(SCRIPT),*map(str,args)],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 if success:assert r.returncode==0,r.stdout
 else:assert r.returncode!=0,r.stdout
 return r

def fixture(tmp, *, pattern='天地玄黃宇宙洪荒日月盈昃辰宿列張'):
 corpus=tmp/'corpus';corpus.mkdir();files={}
 for split,n in [('train',177),('validation',51),('test',43)]:
  p=corpus/(split+'.jsonl');p.write_text(json.dumps({'text':''.join(pattern[i%len(pattern)] for i in range(n))},ensure_ascii=False)+'\n')
  files[split]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 (corpus/'manifest.json').write_text(json.dumps({'snapshot':'classical-training-snapshot-v1','files':files,'training_gate_ready':False}))
 run('pack','--corpus',corpus)
 return corpus/'packed'

def command(data,out,max_updates,*extra):
 return ('train','--packed',data,'--out',out,'--device','cpu','--tiny','--context','8','--batch','2','--accumulation','3','--max-updates',max_updates,'--seconds','60','--eval-batches','1','--generation-tokens','2','--checkpoint-every','2',*extra)

def latest(out):return out/json.loads((out/'latest.json').read_text())['checkpoint']

def test_real_cpu_interrupted_matches_continuous_and_tail(tmp_path):
 data=fixture(tmp_path);a=tmp_path/'split';b=tmp_path/'continuous'
 run(*command(data,a,2));first=latest(a)
 first_result=json.loads((a/'result.json').read_text());assert first_result['state']=='paused' and first_result['stop_reason']=='update_budget'
 run(*command(data,a,20,'--resume',first));run(*command(data,b,20))
 sa=torch.load(latest(a),weights_only=True);sb=torch.load(latest(b),weights_only=True)
 for key in ('fingerprint','config','model_state_dict','optimizer_state_dict','scheduler_state_dict','scaler_state_dict','sampler_state','python_rng_state','numpy_rng_state','cpu_rng_state','updates','attempts','tokens'):assert equal(sa[key],sb[key]),key
 r=json.loads((a/'result.json').read_text());assert r['pass_complete'];assert r['tokens']==r['total_targets'];assert r['attempts']==r['updates'];assert r['validation_after']['nll']>0
 assert sa['sampler_state']['cursor']==len(sa['sampler_state']['permutation'])
 assert any(not torch.equal(sa['model_state_dict'][k],torch.load(first,weights_only=True)['model_state_dict'][k]) for k in sa['model_state_dict'])

@pytest.mark.parametrize('target',['train.bin','tokenizer.json'])
def test_corrupt_inputs_refused(tmp_path,target):
 data=fixture(tmp_path);p=data/target;p.write_bytes(p.read_bytes()+b'X')
 run(*command(data,tmp_path/'bad',1),success=False)
 assert not list((tmp_path/'bad').glob('checkpoint*.pt'))

def test_full_gate_and_config_mismatch_refused(tmp_path):
 data=fixture(tmp_path);a=tmp_path/'pilot';run(*command(data,a,1));ck=latest(a)
 run(*command(data,tmp_path/'full',30,'--full-corpus'),success=False)
 run(*command(data,tmp_path/'changed',2,'--resume',ck,'--lr','.001'),success=False)
 run(*command(data,tmp_path/'too-big',301),success=False)


def test_turing_never_uses_emulated_bf16():
 spec=importlib.util.spec_from_file_location('classical_runner',SCRIPT);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 class Cuda:
  def get_device_capability(self,d):return (7,5)
  def is_bf16_supported(self,**kw):raise AssertionError('Turing should never consult emulated capability')
 class T:cuda=Cuda();float16='fp16';bfloat16='bf16';float32='fp32'
 class Device:type='cuda'
 assert m.native_precision(T,Device())=='fp16'


def test_amp_overflow_retries_same_window_without_advancing_scheduler():
 spec=importlib.util.spec_from_file_location('classical_amp',SCRIPT);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 torch.manual_seed(42);model=torch.nn.Linear(2,1);optimizer=torch.optim.SGD(model.parameters(),lr=.01)
 scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=1);scaler=torch.amp.GradScaler('cpu',init_scale=8)
 before=model.weight.detach().clone();calls=[];first=[True]
 def hook(grad):
  if first[0]:first[0]=False;return torch.full_like(grad,float('inf'))
  return grad
 h=model.weight.register_hook(hook)
 def loss_fn(x,y):
  mask=torch.rand(2);calls.append(mask.clone())
  return (model(x*mask)-y).square().sum()
 x=torch.ones(1,2);y=torch.zeros(1,1)
 _,attempts=m.optimizer_update(model,optimizer,scheduler,scaler,[(x,y)],1,loss_fn)
 h.remove()
 assert attempts==2 and scheduler.last_epoch==1 and scaler.get_scale()==4
 assert torch.equal(calls[0],calls[1])
 assert not torch.equal(model.weight,before)


def test_optimized_python_still_enforces_full_gate(tmp_path):
 data=fixture(tmp_path)
 r=subprocess.run([sys.executable,'-O',str(SCRIPT),*map(str,command(data,tmp_path/'denied',2,'--full-corpus'))],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 assert r.returncode!=0 and not list((tmp_path/'denied').glob('checkpoint*.pt'))


def test_checkpoint_ratio_is_restored_and_config_drift_refused(tmp_path):
 data=fixture(tmp_path);out=tmp_path/'no-recompute'
 run(*command(data,out,1,'--checkpoint-ratio','0'))
 ck=latest(out)
 assert json.loads((out/'config.json').read_text())['gradient_checkpointing_ratio']==0
 run(*command(data,out,20,'--checkpoint-ratio','0','--resume',ck))
 assert json.loads((out/'result.json').read_text())['pass_complete']
 run(*command(data,tmp_path/'mismatch',20,'--checkpoint-ratio','.5','--resume',ck),success=False)
 run(*command(data,tmp_path/'invalid',1,'--checkpoint-ratio','nan'),success=False)
