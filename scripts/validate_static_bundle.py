from __future__ import annotations

import compileall
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit('usage: validate_static_bundle.py RESULT_JSON')
    result_path = Path(sys.argv[1]).resolve()
    payload: dict[str, object] = {}

    payload['compileall'] = {'status':'PASS' if compileall.compile_dir(str(ROOT/'src'),quiet=1) and compileall.compile_dir(str(ROOT/'scripts'),quiet=1) else 'FAIL'}

    pip_capture = io.StringIO()
    with tempfile.TemporaryDirectory(prefix='saa-wheel-') as td:
        try:
            from pip._internal.cli.main import main as pip_main
            with contextlib.redirect_stdout(pip_capture), contextlib.redirect_stderr(pip_capture):
                wheel_rc = int(pip_main(['wheel','--no-deps','--no-build-isolation','--no-cache-dir','-w',td,str(ROOT)]))
            wheels = [p.name for p in Path(td).glob('*.whl')]
        except Exception as error:
            wheel_rc = 2; wheels=[]; pip_capture.write(f'\n{type(error).__name__}: {error}')
    payload['wheel_build']={'status':'PASS' if wheel_rc==0 and len(wheels)==1 else 'FAIL','returncode':wheel_rc,'wheels':wheels,'log':pip_capture.getvalue()[-40000:]}

    import pytest
    pytest_capture=io.StringIO()
    with contextlib.redirect_stdout(pytest_capture), contextlib.redirect_stderr(pytest_capture):
        pytest_rc=int(pytest.main(['-q']))
    pytest_text=pytest_capture.getvalue()
    payload['pytest']={'status':'PASS' if pytest_rc==0 else 'FAIL','returncode':pytest_rc,'output':pytest_text[-40000:]}

    integration_capture=io.StringIO()
    with contextlib.redirect_stdout(integration_capture), contextlib.redirect_stderr(integration_capture):
        integration_rc=int(pytest.main(['-q','-m','integration']))
    payload['integration_pytest']={'status':'PASS' if integration_rc==0 else 'FAIL','returncode':integration_rc,'output':integration_capture.getvalue()[-40000:]}

    math_capture=io.StringIO(); math_rc=2
    try:
        with contextlib.redirect_stdout(math_capture), contextlib.redirect_stderr(math_capture):
            runpy.run_path(str(ROOT/'scripts/math_selfcheck.py'),run_name='__main__')
    except SystemExit as error:
        math_rc=int(error.code or 0)
    except Exception as error:
        math_capture.write(f'\n{type(error).__name__}: {error}')
    math_text=math_capture.getvalue()
    try: math_payload=json.loads(math_text)
    except Exception: math_payload={}
    payload['math_selfcheck']={'status':'PASS' if math_rc==0 and math_payload.get('status')=='PASS' else 'FAIL','returncode':math_rc,'payload':math_payload}

    try:
        from saa_xai.config import load_config
        from saa_xai.runtime import resolve_compute_runtime
        cuda=resolve_compute_runtime(load_config(ROOT/'configs/full.yaml').compute).manifest()
        payload['cuda_probe']={'status':'PASS','payload':cuda}
    except Exception as error:
        payload['cuda_probe']={'status':'FAIL','error':f'{type(error).__name__}: {error}'}

    status='PASS' if all(isinstance(v,dict) and v.get('status')=='PASS' for v in payload.values()) else 'FAIL'
    result={'status':status,'checks':payload}
    result_path.write_text(json.dumps(result,indent=2,default=str,allow_nan=False),encoding='utf-8')
    return 0 if status=='PASS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
