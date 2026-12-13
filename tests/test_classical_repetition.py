"""Independent candidate oracle, normalization/gradient and continuation contracts."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import pytest,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.corpus.repetition import (DEFAULT_REPETITION_NGRAM,DEFAULT_REPETITION_WINDOW,DEFAULT_REPETITION_WEIGHT,repetition_defaults,validate_repetition_config,repetition_loss,repetition_candidates)
def _load_module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def oracle(x,y,n,w):
 result=[]
 for b,seq in enumerate(x.tolist()):
  for t,target in enumerate(y[b].tolist()):
   if target<=3:continue
   start=1+max([-1]+[j for j in range(t+1) if seq[j]<=3])
   if t-start+1<n-1:continue
   prefix=seq[t-n+2:t+1] if n>1 else []
   neg=set()
   for j in range(max(start+n-1,t-w+1),t+1):
    if seq[j-n+1:j]==prefix and seq[j]>3 and seq[j]!=target:neg.add(seq[j])
   result.extend((b,t,c,len(neg)) for c in sorted(neg))
 return result

def test_defaults_and_validation():
 assert repetition_defaults()==dict(repetition_weight=0.0,repetition_ngram=4,repetition_window=64)
 for v in [-.1,float('nan'),float('inf'),True]:
  with pytest.raises(ValueError):validate_repetition_config(v,4,64)
 for n,w in [(0,64),(4,0),(True,64),(4,True)]:
  with pytest.raises(ValueError):validate_repetition_config(.1,n,w)

@pytest.mark.parametrize('n',[1,2,3,4])
@pytest.mark.parametrize('window',[1,3,64])
def test_candidate_oracle_covers_current_input_shift_eos_and_duplicates(n,window):
 torch.manual_seed(123);x=torch.randint(4,10,(3,48));x[0,:8]=torch.tensor([4,5,6,7,4,5,6,8]);x[1,12]=3;x[1,27]=2;x[2,33:]=0
 y=torch.cat([x[:,1:],torch.full((3,1),-100)],1);y[2,33:]=-100
 assert repetition_candidates(x,y,ngram=n,window=window)==oracle(x,y,n,window)

def test_fourgram_off_by_one_regression_and_gradient():
 x=torch.tensor([[4,5,6,7,4,5,6]]);y=torch.tensor([[5,6,7,4,5,6,8]]);z=torch.zeros(1,7,10,requires_grad=True)
 assert repetition_candidates(x,y,ngram=4,window=64)==[(0,6,7,1)]
 loss=repetition_loss(z,x,y,ngram=4,window=64);assert torch.allclose(loss,-torch.log(torch.tensor(.9)))
 loss.backward();assert z.grad[0,6,7]>0 and z.grad[0,:6].abs().sum()==0

def test_gold_legitimate_repeat_and_eos_do_not_penalize():
 for x,y in [(torch.tensor([[4,5,6,7,4,5,6]]),torch.tensor([[5,6,7,4,5,6,7]])),(torch.tensor([[4,5,6,7,3,4,5,6]]),torch.tensor([[5,6,7,3,4,5,6,8]]))]:
  z=torch.zeros(*x.shape,10,requires_grad=True);loss=repetition_loss(z,x,y,ngram=4,window=64);assert loss==0;loss.backward();assert z.grad.abs().sum()==0

def test_duplicate_candidates_are_a_set_and_sum_is_microbatch_partition_invariant():
 x=torch.tensor([[4,5,6,7,4,5,6,7,4,5,6],[4,5,6,8,4,5,6,9,4,5,6]])
 y=torch.cat([x[:,1:],torch.tensor([[9],[7]])],1);torch.manual_seed(5);z=torch.randn(2,11,12,requires_grad=True)
 pairs=repetition_candidates(x,y,ngram=4,window=64);assert len(pairs)==len(set((b,t,c) for b,t,c,k in pairs))
 all_loss=repetition_loss(z,x,y,ngram=4,window=64);parts=sum(repetition_loss(z[i:i+1],x[i:i+1],y[i:i+1],ngram=4,window=64) for i in range(2));assert torch.allclose(all_loss,parts)
 all_loss.backward();assert torch.isfinite(z.grad).all()

def test_extreme_logits_remain_finite():
 x=torch.tensor([[4,5,6,7,4,5,6]]);y=torch.tensor([[5,6,7,4,5,6,8]])
 z=torch.full((1,7,10),-100.,requires_grad=True);z.data[0,6,7]=100
 loss=repetition_loss(z,x,y,ngram=4,window=64);assert torch.isfinite(loss);loss.backward();assert torch.isfinite(z.grad).all()

# ---------------------------------------------------------------------------
# continue_classical.py 集成：config / 指纹对非零 feature 设置的绑定与校验。
# ---------------------------------------------------------------------------

cpu = _load_module('rep_cpu_fixture', ROOT / 'tests' / 'test_classical_pretrain_cpu.py')
runner = _load_module('rep_continue_runner', ROOT / 'scripts' / 'continue_classical.py')


def _continuation_fixture(tmp_path, **options):
    packed = cpu.fixture(tmp_path, **options)
    parent_out = tmp_path / 'parent'
    cpu.run(*cpu.command(packed, parent_out, 1, '--checkpoint-ratio', '0'))
    parent = cpu.latest(parent_out)
    state = torch.load(parent, weights_only=True)
    meta = json.loads((packed / 'manifest.json').read_text())
    report = packed / 'admission.json'
    report.write_text(json.dumps({
        'passed': True,
        'data_identity': state['config']['data_identity'],
        'scope': 'synthetic repetition config test',
    }))
    approval = dict(
        data_identity=state['config']['data_identity'],
        gates={k: True for k in ('corpus_audit', 'cpu_resume', 'gpu_resume', 'gpu_pilot')},
        evidence={k: dict(file=report.name, sha256=runner.digest(report))
                  for k in ('corpus_audit', 'cpu_resume', 'gpu_resume', 'gpu_pilot')},
    )
    (packed / 'training_approval.json').write_text(json.dumps(approval))
    plan = dict(
        format='classical-continuation-plan-v1', run_id='run-rep',
        parent=dict(sha256=runner.digest(parent), fingerprint=state['fingerprint'],
                    tokenizer_sha256=meta['tokenizer_sha256'], model=state['config']['model']),
        data_identity=state['config']['data_identity'], epochs=2, context=8, batch=2,
        accumulation=3, seed=1729, learning_rate=1e-4, warmup_updates=1,
        checkpoint_ratio=0, diagnosis='repetition config binding test',
        max_validation_nll_increase=10, admission_report_sha256=runner.digest(report),
    )
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    return packed, plan_path


def _args(runner, packed, plan_path, out):
    return runner.parser().parse_args([
        '--packed', str(packed), '--plan', str(plan_path), '--out', str(out),
        '--device', 'cpu', '--pilot-updates', '1',
    ])


def test_repetition_off_leaves_config_unchanged(tmp_path):
    packed, plan_path = _continuation_fixture(tmp_path)
    _, config_off, fp_off, *_ = runner.prepare(_args(runner, packed, plan_path, tmp_path / 'out_off'))
    assert 'repetition_weight' not in config_off
    assert 'repetition_ngram' not in config_off
    assert 'repetition_window' not in config_off
    # 同一 plan 两次 prepare，指纹与 config 必须稳定（可精确恢复）。
    _, config_off2, fp_off2, *_ = runner.prepare(_args(runner, packed, plan_path, tmp_path / 'out_off2'))
    assert config_off == config_off2 and fp_off == fp_off2


def test_repetition_on_binds_config_and_fingerprint(tmp_path):
    packed, plan_path = _continuation_fixture(tmp_path)
    _, config_off, fp_off, *_ = runner.prepare(_args(runner, packed, plan_path, tmp_path / 'out_off'))

    plan = json.loads(plan_path.read_text())
    plan['repetition_weight'] = 0.1
    plan_path.write_text(json.dumps(plan))

    _, config_on, fp_on, *_ = runner.prepare(_args(runner, packed, plan_path, tmp_path / 'out_on'))
    assert config_on['repetition_weight'] == 0.1
    assert config_on['repetition_ngram'] == DEFAULT_REPETITION_NGRAM
    assert config_on['repetition_window'] == DEFAULT_REPETITION_WINDOW
    # 非零 feature 设置必须绑入 config，从而改变指纹（新 stage 身份）。
    assert fp_on != fp_off

    # 非法非零设置被拒绝（weight 为负）。
    plan2 = json.loads(plan_path.read_text())
    plan2['repetition_weight'] = -0.1
    plan_path.write_text(json.dumps(plan2))
    with pytest.raises(ValueError, match='non-negative'):
        runner.prepare(_args(runner, packed, plan_path, tmp_path / 'out_bad'))


def test_sparse_normalization_matches_dense_loss_and_gradients():
    torch.manual_seed(71)
    x = torch.tensor([[4,5,6,7,4,5,6,8,4,5,6], [4,5,6,7,3,4,5,6,7,8,9]])
    y = torch.cat([x[:, 1:], torch.tensor([[9], [7]])], dim=1)
    logits = torch.randn(2, 11, 15, requires_grad=True)
    pairs = oracle(x, y, 4, 64)
    assert any(k > 1 for _, _, _, k in pairs)
    probs = logits.softmax(-1)
    dense = sum(-torch.log1p(-probs[b, t, c]) / k for b, t, c, k in pairs)
    sparse = repetition_loss(logits, x, y, ngram=4, window=64)
    torch.testing.assert_close(sparse, dense)
    torch.testing.assert_close(torch.autograd.grad(sparse, logits)[0],
                               torch.autograd.grad(dense, logits)[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_high_probability_negative_keeps_its_corrective_gradient(dtype):
    """A logit gap of 200 used to hit the probability clamp and zero the gradient."""
    x = torch.tensor([[4, 5, 6, 7, 4, 5, 6]])
    y = torch.tensor([[5, 6, 7, 4, 5, 6, 8]])
    z = torch.full((1, 7, 10), -100.0, dtype=dtype)
    z[0, 6, 7] = 100
    z.requires_grad_(True)
    # Reproduce the old formulation on exactly the same logits for comparison.
    old = -torch.log1p(-z[0, 6].float().softmax(0)[7].clamp(max=1.0 - 1e-7))
    old_grad = torch.autograd.grad(old, z)[0]
    loss = repetition_loss(z, x, y, ngram=4, window=64)
    grad = torch.autograd.grad(loss, z)[0]
    expected = 200.0 - torch.log(torch.tensor(9.0))
    assert old_grad[0, 6, 7].item() == 0
    torch.testing.assert_close(loss, expected)
    assert grad[0, 6, 7].item() == pytest.approx(1.0)
    assert grad[0, 6, 8].item() == pytest.approx(-1/9, abs=0.001)
    assert torch.isfinite(grad).all() and grad[0, :6].abs().sum().item() == 0


def test_unlikelihood_matches_independent_one_vs_rest_reference_at_ties():
    x = torch.tensor([[4, 5, 6, 7, 4, 5, 6, 8, 4, 5, 6]])
    y = torch.cat([x[:, 1:], torch.tensor([[9]])], dim=1)
    logits = torch.full((1, 11, 10), -50.0)
    logits[0, 10, 7:9] = 50.0
    logits.requires_grad_(True)
    ref = torch.zeros((), dtype=torch.float64)
    for b, t, c, count in oracle(x, y, 4, 64):
        row = logits[b, t].double()
        others = torch.cat([row[:c], row[c+1:]])
        ref = ref + torch.nn.functional.softplus(row[c] - others.logsumexp(0)) / count
    actual = repetition_loss(logits, x, y, ngram=4, window=64)
    torch.testing.assert_close(actual, ref.float())
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(ref, logits)[0])


def test_candidate_out_of_bounds():
    x = torch.tensor([[4, 5, 6, 12, 4, 5, 6]])
    y = torch.tensor([[5, 6, 12, 4, 5, 6, 8]])
    with pytest.raises(ValueError, match="candidate outside vocabulary"):
        repetition_loss(torch.zeros(1, 7, 10), x, y, ngram=4, window=64)


def test_han_loss_and_gradient_after_recounting_negatives():
    x = torch.tensor([[4, 7, 5, 6, 4, 7, 5, 8, 4, 7, 5]])
    y = torch.tensor([[-100] * 10 + [9]])
    z = torch.zeros(1, 11, 10, requires_grad=True)
    actual = repetition_loss(z, x, y, ngram=4, window=64, han_ids=frozenset((4, 5, 6, 9)))
    # Only id 6 remains after removing punctuation id 8. Its weight is now one.
    expected = -torch.log1p(-z[0, 10].softmax(dim=-1)[6])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0])
    ignored = repetition_loss(z, x, y, ngram=4, window=64, han_ids=frozenset((4, 5, 9)))
    assert ignored.item() == 0 and not torch.autograd.grad(ignored, z)[0].any()


@pytest.mark.parametrize('scope,pattern', [
    ('han_content', '天地玄天地，天地'),
    ('han_local', '天地玄，天地黃，'),
])
def test_han_scope_bound_to_stage_and_exact_resume(tmp_path, monkeypatch, scope, pattern):
    # Both 8-token fixtures exercise nonzero auxiliary gradients. han_local
    # must see a candidate across the comma and a Han gold label.
    packed, plan_path = _continuation_fixture(tmp_path, pattern=pattern)
    plan = json.loads(plan_path.read_text())
    plan['repetition_scope'] = scope
    plan_path.write_text(json.dumps(plan))

    def run_args(name, steps=1, resume=None):
        args = _args(runner, packed, plan_path, tmp_path / name)
        args.parent_checkpoint = cpu.latest(tmp_path / 'parent')
        args.pilot_updates = steps
        args.eval_batches, args.generation_tokens = 1, 2
        args.resume = resume
        return args

    with pytest.raises(ValueError, match=scope):
        runner.prepare(run_args('inert'))
    plan.update(repetition_weight=.1, repetition_ngram=plan['context'] + 1)
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='context'):
        runner.prepare(run_args('oversized'))
    plan.update(repetition_weight=.1, repetition_ngram=3)
    plan_path.write_text(json.dumps(plan))
    _, cfg, fp, vocab, *_ = runner.prepare(run_args('scoped'))
    assert cfg['repetition_scope'] == scope
    assert cfg['source_hashes']['src/corpus/repetition.py'] == runner.digest(ROOT / 'src/corpus/repetition.py')
    ids = frozenset(vocab[c] for c in set(pattern) - {'，'})
    observed = []

    def probe(logits, x, y, **kwargs):
        assert kwargs['han_ids'] == ids
        raw = repetition_candidates(x, y, ngram=kwargs['ngram'], window=kwargs['window'])
        filtered = repetition_candidates(x, y, **kwargs)
        assert all(c in ids for _, _, c, _ in filtered)
        loss = repetition_loss(logits, x, y, **kwargs)
        if scope == 'han_local':
            assert vocab['，'] in kwargs['separator_ids']
            marker = any(c == vocab['玄'] and y[b, t].item() == vocab['黃']
                         for b, t, c, _ in filtered)
        else:
            marker = any(c == vocab['，'] for _, _, c, _ in raw)
        observed.append((loss.item(), marker))
        return loss

    monkeypatch.setattr(runner, 'repetition_loss', probe)
    runner.train(run_args('full', 3))
    assert any(loss > 0 and dropped for loss, dropped in observed)
    runner.train(run_args('part'))
    first = cpu.latest(tmp_path / 'part')
    observed.clear()
    runner.train(run_args('split', 2, first))
    assert any(loss > 0 and dropped for loss, dropped in observed)
    assert cpu.equal(torch.load(cpu.latest(tmp_path / 'full'), weights_only=True),
                     torch.load(cpu.latest(tmp_path / 'split'), weights_only=True))
    del plan['repetition_scope']
    plan_path.write_text(json.dumps(plan))
    _, unfiltered, other, *_ = runner.prepare(run_args('other'))
    assert 'repetition_scope' not in unfiltered and other != fp
    with pytest.raises(ValueError, match='mismatch'):
        runner.train(run_args('wrong', 2, first))
