from saa_xai.cli import main
def test_audit_cli(): assert main(['audit','--root','.'])==0


def test_run_output_root_override_is_exposed():
    from saa_xai.cli import build_parser
    ns=build_parser().parse_args(['run','--config','configs/demo.yaml','--output-root','custom/results'])
    assert ns.output_root=='custom/results'


def test_module_entrypoint_uses_deterministic_post_main_exit():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    text=(root/'src/saa_xai/__main__.py').read_text()
    assert 'sys.stdout.flush()' in text
    assert 'sys.stderr.flush()' in text
    assert 'os._exit(code)' in text


def test_cli_real_run_requests_hard_exit_contract():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    cli=(root/'src/saa_xai/cli.py').read_text()
    pipe=(root/'src/saa_xai/pipeline.py').read_text()
    assert 'actual_cli = argv is None' in cli
    assert 'hard_exit=actual_cli' in cli
    assert 'if hard_exit:' in pipe and 'os._exit(0)' in pipe


def test_run_backend_override_is_exposed():
    from saa_xai.cli import build_parser
    ns=build_parser().parse_args(['run','--config','configs/full.yaml','--backend','cuda'])
    assert ns.backend=='cuda'
    assert ns.allow_cpu_fallback is None


def test_cuda_override_forces_no_cpu_fallback_by_default():
    from saa_xai.cli import build_parser, _apply_run_overrides
    from saa_xai.config import load_config
    args=build_parser().parse_args(['run','--config','configs/full.yaml','--backend','cuda'])
    cfg=_apply_run_overrides(load_config('configs/full.yaml'),args)
    assert cfg.compute['backend']=='cuda'
    assert cfg.compute['allow_cpu_fallback'] is False


def test_cuda_override_can_explicitly_allow_cpu_fallback():
    from saa_xai.cli import build_parser, _apply_run_overrides
    from saa_xai.config import load_config
    args=build_parser().parse_args(['run','--config','configs/full.yaml','--backend','cuda','--allow-cpu-fallback'])
    cfg=_apply_run_overrides(load_config('configs/full.yaml'),args)
    assert cfg.compute['backend']=='cuda'
    assert cfg.compute['allow_cpu_fallback'] is True
