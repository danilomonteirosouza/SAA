from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    env.update({'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','MPLBACKEND':'Agg'})
    return env


def _override(source: str, output: Path, destination: Path) -> Path:
    raw = yaml.safe_load((ROOT / source).read_text(encoding='utf-8'))
    raw['output']['root'] = str(output)
    destination.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
    return destination


def _run(name: str, config: Path, timeout: int, logs: Path) -> dict:
    out_path = logs / f'{name}.stdout.log'
    err_path = logs / f'{name}.stderr.log'
    started = time.time()
    try:
        with out_path.open('w', encoding='utf-8') as out, err_path.open('w', encoding='utf-8') as err:
            completed = subprocess.run(
                [sys.executable, '-m', 'saa_xai', 'run', '--config', str(config)],
                cwd=ROOT, env=_env(), stdout=out, stderr=err,
                timeout=timeout, check=False, text=True,
            )
        rc = completed.returncode
        reason = None
    except subprocess.TimeoutExpired:
        rc = None; reason = 'timeout'
    except Exception as error:
        rc = None; reason = f'{type(error).__name__}: {error}'
    payload = {'name':name, 'returncode':rc, 'seconds':time.time()-started, 'status':'PASS' if rc == 0 else 'FAIL', 'stdout_log':str(out_path), 'stderr_log':str(err_path)}
    if reason is not None: payload['reason'] = reason
    return payload


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit('usage: validate_smoke_bundle.py OUTPUT_BASE RESULT_JSON')
    base = Path(sys.argv[1]).resolve(); result_path = Path(sys.argv[2]).resolve()
    base.mkdir(parents=True, exist_ok=True)
    cfg = base / 'configs'; logs = base / 'runner_logs'
    cfg.mkdir(exist_ok=True); logs.mkdir(exist_ok=True)
    specs = [
        ('fresh_demo','configs/demo.yaml',base/'demo',cfg/'demo.yaml',45),
        ('full_protocol_smoke','configs/full_smoke.yaml',base/'full_smoke',cfg/'full_smoke.yaml',60),
        ('positive_release','configs/positive_release_smoke.yaml',base/'positive',cfg/'positive_release.yaml',45),
    ]
    results=[]
    for name,source,out,dest,timeout in specs:
        results.append(_run(name,_override(source,out,dest),timeout,logs))
        if results[-1]['status'] != 'PASS': break
    status='PASS' if len(results)==len(specs) and all(x['status']=='PASS' for x in results) else 'FAIL'
    payload={'status':status,'results':results,'outputs':{'demo':str(base/'demo'),'full_smoke':str(base/'full_smoke'),'positive':str(base/'positive')}}
    result_path.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    return 0 if status=='PASS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
