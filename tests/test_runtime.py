from saa_xai.runtime import resolve_compute_runtime
def test_cpu_explicit(): assert resolve_compute_runtime({'backend':'cpu'}).backend=='cpu'
def test_auto_valid(): assert resolve_compute_runtime({'backend':'auto'}).backend in {'cpu','cuda'}
def test_manifest_fields(): assert 'fallback_reason' in resolve_compute_runtime({'backend':'cpu'}).manifest()

def test_explicit_cpu_runtime_does_not_import_torch(monkeypatch):
    import builtins
    from saa_xai.runtime import resolve_compute_runtime
    real_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("explicit CPU runtime must not import torch")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    runtime = resolve_compute_runtime({"backend": "cpu"})
    assert runtime.backend == "cpu"
    assert runtime.torch_version is None


def test_cuda_resolution_has_no_gpu_exclusivity_or_free_memory_gate(monkeypatch):
    import sys, types
    class Props:
        name='Shared CUDA Device'
        total_memory=1
    class Cuda:
        @staticmethod
        def is_available(): return True
        @staticmethod
        def get_device_properties(index): return Props()
    fake=types.SimpleNamespace(
        __version__='2.fake',
        version=types.SimpleNamespace(cuda='12.fake'),
        cuda=Cuda(),
        backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=False,deterministic=False)),
        use_deterministic_algorithms=lambda value: None,
    )
    monkeypatch.setitem(sys.modules,'torch',fake)
    runtime=resolve_compute_runtime({'backend':'cuda','allow_cpu_fallback':False})
    assert runtime.backend=='cuda'
    assert runtime.device=='cuda:0'
    assert runtime.total_memory_bytes==1
