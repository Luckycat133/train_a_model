"""Strict policy control-plane checks; no mocked CUDA numerical claim."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / 'scripts/classical_runtime_policy.py'


def load_policy():
    spec = importlib.util.spec_from_file_location('strict_runtime_test', POLICY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTorch:
    """Tests only ordering, rejection and recorded settings, never CUDA math."""
    def __init__(self, *, available=True, initialized=False):
        self.available = available
        self.initialized = initialized
        self.strict = False
        self.warn_only = True
        self.events = []
        self.cuda = SimpleNamespace(is_available=lambda: available,
            is_initialized=lambda: self.initialized,
            get_device_name=lambda: 'protocol-test-device',
            get_device_capability=lambda: (7, 5))
        self.backends = SimpleNamespace(cudnn=SimpleNamespace(
            benchmark=True, deterministic=False, allow_tf32=True,
            version=lambda: 9999), cuda=SimpleNamespace(matmul=SimpleNamespace(
                allow_tf32=False, allow_fp16_reduced_precision_reduction=True,
                allow_bf16_reduced_precision_reduction=True)))
        self.version = SimpleNamespace(cuda='protocol-test-runtime')
        self.utils = SimpleNamespace(deterministic=SimpleNamespace(fill_uninitialized_memory=True))
    def use_deterministic_algorithms(self, enabled, *, warn_only):
        self.events.append(('deterministic', enabled, warn_only))
        self.strict, self.warn_only = enabled, warn_only
    def are_deterministic_algorithms_enabled(self):
        return self.strict
    def is_deterministic_algorithms_warn_only_enabled(self):
        return self.warn_only


def test_cpu_policy_is_strict_without_touching_cuda_environment():
    policy = load_policy(); torch = FakeTorch(available=False)
    environ = {'CUBLAS_WORKSPACE_CONFIG': 'unrelated-cpu-process-value'}
    receipt = policy.configure_runtime_policy('cpu', torch_module=torch, environ=environ)
    assert torch.events == [('deterministic', True, False)]
    assert receipt['device'] == 'cpu' and receipt['deterministic_algorithms'] is True
    assert receipt['warn_only'] is False and receipt['cublas_workspace_config'] is None
    assert environ == {'CUBLAS_WORKSPACE_CONFIG': 'unrelated-cpu-process-value'}
    assert torch.backends.cudnn.benchmark is True  # CPU does not reconfigure CUDA.


def test_cuda_policy_sets_cublas_before_device_queries_and_is_idempotent():
    policy = load_policy(); torch = FakeTorch(); environ = {}
    def device_name():
        assert environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        assert torch.strict and not torch.warn_only
        torch.initialized = True
        return 'protocol-test-device'
    torch.cuda.get_device_name = device_name
    first = policy.configure_runtime_policy('cuda', torch_module=torch, environ=environ)
    second = policy.configure_runtime_policy('cuda', torch_module=torch, environ=environ)
    assert first == second
    assert first['cublas_workspace_config'] == ':4096:8'
    assert first['cudnn_deterministic'] is True and first['cudnn_benchmark'] is False
    assert first['device_name'] == 'protocol-test-device'


@pytest.mark.parametrize('workspace', ['', ':16:8', ':4096:2', 'invalid'])
def test_conflicting_cuda_workspace_is_rejected_not_overwritten(workspace):
    policy = load_policy(); torch = FakeTorch()
    environ = {'CUBLAS_WORKSPACE_CONFIG': workspace}
    with pytest.raises(ValueError, match='CUBLAS_WORKSPACE_CONFIG'):
        policy.configure_runtime_policy('cuda', torch_module=torch, environ=environ)
    assert environ['CUBLAS_WORKSPACE_CONFIG'] == workspace and torch.events == []


@pytest.mark.parametrize('workspace', [None, ':4096:8'])
def test_first_policy_after_cuda_initialization_is_rejected(workspace):
    policy = load_policy(); torch = FakeTorch(initialized=True)
    environ = {} if workspace is None else {'CUBLAS_WORKSPACE_CONFIG': workspace}
    with pytest.raises(RuntimeError, match='before CUDA initialization'):
        policy.configure_runtime_policy('cuda', torch_module=torch, environ=environ)
    assert torch.events == []
    assert environ == ({} if workspace is None else {'CUBLAS_WORKSPACE_CONFIG': workspace})


def test_policy_refuses_warn_only_or_an_ineffective_setting():
    policy = load_policy(); torch = FakeTorch(available=False)
    torch.use_deterministic_algorithms = lambda enabled, **kwargs: None
    with pytest.raises(RuntimeError, match='strict deterministic'):
        policy.configure_runtime_policy('cpu', torch_module=torch, environ={})


def test_auto_cpu_does_not_force_cuda_workspace():
    policy = load_policy(); torch = FakeTorch(available=False); environ = {}
    assert policy.configure_runtime_policy('auto', torch_module=torch, environ=environ)['device'] == 'cpu'
    assert environ == {}


@pytest.mark.parametrize('changed', ['algorithms', 'warn_only', 'benchmark', 'cudnn', 'uninitialized', 'tf32'])
def test_repeated_cuda_prepare_refuses_runtime_flag_drift(changed):
    policy = load_policy(); torch = FakeTorch(); environ = {}
    policy.configure_runtime_policy('cuda', torch_module=torch, environ=environ)
    torch.initialized = True
    if changed == 'algorithms': torch.strict = False
    elif changed == 'warn_only': torch.warn_only = True
    elif changed == 'benchmark': torch.backends.cudnn.benchmark = True
    elif changed == 'cudnn': torch.backends.cudnn.deterministic = False
    elif changed == 'uninitialized': torch.utils.deterministic.fill_uninitialized_memory = False
    else: torch.backends.cuda.matmul.allow_tf32 = True
    with pytest.raises(RuntimeError, match='changed after configuration'):
        policy.configure_runtime_policy('cuda', torch_module=torch, environ=environ)


def test_repeated_cuda_prepare_refuses_removed_workspace_and_receipt_mutation_is_isolated():
    policy = load_policy(); torch = FakeTorch(); environ = {}
    first = policy.configure_runtime_policy('cuda', torch_module=torch, environ=environ)
    first['device_capability'][0] = 999
    assert policy.configure_runtime_policy('cuda', torch_module=torch, environ=environ)['device_capability'] == [7, 5]
    del environ['CUBLAS_WORKSPACE_CONFIG']
    with pytest.raises(RuntimeError, match='changed after configuration'):
        policy.configure_runtime_policy('cuda', torch_module=torch, environ=environ)
    assert 'CUBLAS_WORKSPACE_CONFIG' not in environ
