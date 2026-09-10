from __future__ import annotations

import json, os, re, shlex, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml
from release_common import source_tree_digest

ROOT=Path(__file__).resolve().parents[1]
ENV=os.environ.copy(); ENV['PYTHONPATH']=str(ROOT/'src')+os.pathsep+ENV.get('PYTHONPATH',''); ENV.update({'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','MPLBACKEND':'Agg'})
VERSION='0.3.4'


def run(name, command, *, cwd=ROOT, env=None, timeout=240):
    """Run one release check with file-backed output and a hard timeout.

    File-backed stdout/stderr avoids pipe inheritance from native-library child
    processes, which can otherwise keep ``subprocess.run`` waiting after the
    main CLI process has exited.
    """
    print(f'[validate] {name}', flush=True)
    started=time.time()
    returncode=None; reason=None
    with tempfile.TemporaryFile(mode='w+t', encoding='utf-8') as out_file, tempfile.TemporaryFile(mode='w+t', encoding='utf-8') as err_file:
        try:
            completed=subprocess.run(
                command, cwd=cwd, env=env or ENV, text=True,
                stdout=out_file, stderr=err_file, timeout=timeout,
                check=False,
            )
            returncode=completed.returncode
        except subprocess.TimeoutExpired:
            reason='timeout'
        except Exception as error:
            reason=f'exception:{type(error).__name__}:{error}'
        out_file.flush(); err_file.flush()
        out_file.seek(0); err_file.seek(0)
        out=out_file.read()[-40000:]
        err=err_file.read()[-40000:]
    status='PASS' if returncode==0 and reason is None else 'FAIL'
    payload={
        'name':name,'command':[str(x) for x in command],
        'returncode':returncode,'seconds':time.time()-started,
        'stdout':out,'stderr':err,'status':status,
    }
    if reason is not None: payload['reason']=reason
    return payload


def cleanup_transient(root: Path = ROOT):
    # Generated debris only. VCS metadata is never part of cleanup.
    for name in ['.pytest_cache','.coverage','build','dist','.release-check-logs']:
        p=root/name
        if p.is_dir(): shutil.rmtree(p,ignore_errors=True)
        elif p.exists(): p.unlink()
    for p in root.rglob('__pycache__'): shutil.rmtree(p,ignore_errors=True)
    for p in list(root.glob('*.egg-info'))+list((root/'src').glob('*.egg-info')): shutil.rmtree(p,ignore_errors=True)


def source_cleanliness(root: Path = ROOT):
    forbidden=[]
    for name in ['.pytest_cache','.coverage','build','dist','.release-check-logs']:
        if (root/name).exists(): forbidden.append(name)
    forbidden += [str(p.relative_to(root)) for p in root.rglob('__pycache__')]
    forbidden += [p.name for p in root.glob('*.egg-info')]
    forbidden += [str(p.relative_to(root)) for p in (root/'src').glob('*.egg-info')]
    return {'name':'source_tree_clean','status':'PASS' if not forbidden else 'FAIL','forbidden':sorted(set(forbidden))}


def artifact_check(root:Path):
    required_csv=['candidate_recourses.csv','actionability_evidence.csv','actionability_labels.csv','risk_predictions.csv','gate_decisions.csv','certification_results.csv','risk_coverage.csv','baseline_results.csv','ablation_results.csv','cross_generator_results.csv','shift_results.csv','subgroup_results.csv','protocol_power.csv','published_baseline_status.csv','statistical_tests.csv','runtime_metrics.csv']
    missing=[f'csv/{x}' for x in required_csv if not (root/'csv'/x).exists()]
    required_reports=[root/'tables/method_summary.csv',root/'tables/method_summary.tex',root/'figures/actionability_risk_coverage.pdf',root/'figures/actionability_risk_coverage.png']
    required_logs=[root/'logs/execution.log',root/'logs/events.jsonl']
    required=required_reports+required_logs
    missing += [str(p.relative_to(root)) for p in required if not p.exists()]
    zero=[str(p.relative_to(root)) for p in required if p.exists() and p.stat().st_size==0]
    event_errors=[]; stages=set()
    event_path=root/'logs/events.jsonl'
    if event_path.is_file():
        for i,line in enumerate(event_path.read_text(encoding='utf-8').splitlines(),1):
            try:
                payload=json.loads(line); stages.add(str(payload.get('stage')))
            except Exception as error:
                event_errors.append(f'line {i}: {error!r}')
    required_stages={'START','RUNTIME','PLAN','BLOCK_START','DATA','SPLIT','MODEL_FIT','GENERATORS_FIT','BASELINES_FIT','CANDIDATES','ASSURANCE_FIT','ALPHA_START','ALPHA_DONE','BLOCK_DONE','STATISTICS','REPORT_DONE','DONE'}
    missing_stages=sorted(required_stages-stages)
    ok=not missing and not zero and not event_errors and not missing_stages
    return {'name':'required_artifacts_and_logs','status':'PASS' if ok else 'FAIL','missing':missing,'zero_size':zero,'event_errors':event_errors,'missing_log_stages':missing_stages}


def main():
    git_before=(ROOT/'.git').exists()
    cleanup_transient()
    if git_before and not (ROOT/'.git').exists():
        raise RuntimeError('Validation cleanup removed .git')
    checks=[source_cleanliness()]

    with tempfile.TemporaryDirectory(prefix='saa-v034-release-') as td:
        temp=Path(td)
        smoke_base=temp/'smokes'; smoke_json=temp/'smoke_bundle.json'; static_json=temp/'static_bundle.json'
        smoke_stdout=(temp/'smoke_bundle.stdout.log').open('w',encoding='utf-8')
        smoke_stderr=(temp/'smoke_bundle.stderr.log').open('w',encoding='utf-8')
        static_stdout=(temp/'static_bundle.stdout.log').open('w',encoding='utf-8')
        static_stderr=(temp/'static_bundle.stderr.log').open('w',encoding='utf-8')
        print('[validate] start isolated smoke/static bundles',flush=True)
        smoke_proc=subprocess.Popen([sys.executable,'scripts/validate_smoke_bundle.py',str(smoke_base),str(smoke_json)],cwd=ROOT,env=ENV,stdout=smoke_stdout,stderr=smoke_stderr,text=True)
        static_proc=subprocess.Popen([sys.executable,'scripts/validate_static_bundle.py',str(static_json)],cwd=ROOT,env=ENV,stdout=static_stdout,stderr=static_stderr,text=True)
        bundle_error=None
        try:
            smoke_rc=smoke_proc.wait(timeout=180)
            static_rc=static_proc.wait(timeout=180)
        except subprocess.TimeoutExpired as error:
            bundle_error=f'timeout:{error}'
            for proc in (smoke_proc,static_proc):
                if proc.poll() is None:
                    proc.kill()
            smoke_rc=smoke_proc.wait(); static_rc=static_proc.wait()
        finally:
            smoke_stdout.close(); smoke_stderr.close(); static_stdout.close(); static_stderr.close()
        checks.append({'name':'isolated_validation_bundles','status':'PASS' if smoke_rc==0 and static_rc==0 and bundle_error is None else 'FAIL','smoke_returncode':smoke_rc,'static_returncode':static_rc,'error':bundle_error})
        try: smoke_payload=json.loads(smoke_json.read_text(encoding='utf-8'))
        except Exception as error: smoke_payload={'status':'FAIL','error':repr(error),'results':[]}
        try: static_payload=json.loads(static_json.read_text(encoding='utf-8'))
        except Exception as error: static_payload={'status':'FAIL','error':repr(error),'checks':{}}

        smoke_by_name={str(x.get('name')):x for x in smoke_payload.get('results',[]) if isinstance(x,dict)}
        for name in ('fresh_demo','full_protocol_smoke','positive_release'):
            item=smoke_by_name.get(name,{})
            checks.append({'name':name,'status':'PASS' if item.get('status')=='PASS' else 'FAIL','evidence':item})
        static_checks=static_payload.get('checks',{}) if isinstance(static_payload.get('checks',{}),dict) else {}
        name_map={'compileall':'compileall','wheel_build':'wheel_build','pytest':'unit_and_math_pytest','integration_pytest':'integration_pytest','math_selfcheck':'math_selfcheck','cuda_probe':'cuda_probe'}
        for key,name in name_map.items():
            item=static_checks.get(key,{})
            checks.append({'name':name,'status':'PASS' if item.get('status')=='PASS' else 'FAIL','evidence':item})

        pytest_output=str(static_checks.get('pytest',{}).get('output',''))
        m=re.search(r'(\d+) passed',pytest_output); test_count=int(m.group(1)) if m else None
        math_payload=static_checks.get('math_selfcheck',{}).get('payload',{}) if isinstance(static_checks.get('math_selfcheck',{}),dict) else {}
        cuda_payload=static_checks.get('cuda_probe',{}).get('payload',{}) if isinstance(static_checks.get('cuda_probe',{}),dict) else {}

        # No external scientific process is launched after this point.
        from saa_xai.config import load_config
        from saa_xai.publication import source_publication_preflight
        from saa_xai.protocol import validate_protocol_budget
        from saa_xai.audit import audit_project
        from saa_xai.reporting import generate_reports

        def direct(name, fn):
            print(f'[validate] {name}', flush=True); started=time.time()
            try:
                value=fn()
                return {'name':name,'returncode':0,'seconds':time.time()-started,'stdout':json.dumps(value,default=str) if value is not None else '', 'stderr':'','status':'PASS','value':value}
            except Exception as error:
                return {'name':name,'returncode':None,'seconds':time.time()-started,'stdout':'','stderr':repr(error),'status':'FAIL','reason':'exception'}

        full_cfg=load_config(ROOT/'configs/full.yaml')
        checks.append(direct('source_publication_preflight',lambda: source_publication_preflight(full_cfg)))
        checks.append(direct('protocol_cost_budget',lambda: validate_protocol_budget(full_cfg.experiment).as_dict()))
        smoke_out=smoke_base/'full_smoke'; positive_out=smoke_base/'positive'
        checks.append(direct('dynamic_semantic_audit',lambda: audit_project(ROOT,smoke_out,positive_out)))
        checks.append(direct('report_generation',lambda: [str(p) for p in generate_reports(smoke_out)]))
        checks.append(artifact_check(smoke_out))
        try:
            import pandas as pd
            b=pd.read_csv(positive_out/'csv'/'baseline_results.csv'); saa=b[b.method=='SAA']
            positive_ok=(not saa.empty and (saa.coverage.astype(float)>0).any() and saa.has_release_region.astype(bool).any())
            positive_evidence=saa[['coverage','certified_upper_bound','has_release_region']].to_dict('records')
        except Exception as error:
            positive_ok=False; positive_evidence=repr(error)
        checks.append({'name':'positive_release_hard_blocker','status':'PASS' if positive_ok else 'FAIL','evidence':positive_evidence})
        try:
            import saa_xai
            isolated_ok=(saa_xai.__version__==VERSION); isolated_value=saa_xai.__version__
        except Exception as error:
            isolated_ok=False; isolated_value=repr(error)
        checks.append({'name':'isolated_package_import','status':'PASS' if isolated_ok else 'FAIL','version':isolated_value})

    status='PUBLICATION_READY_SOURCE' if all(c.get('status')=='PASS' for c in checks) else 'NOT_READY'
    payload={
        'project':'Selective Actionability Assurance','version':VERSION,'status':status,
        'validated_source_digest':source_tree_digest(ROOT),
        'validation_environment':{'python':sys.version,'platform':sys.platform,'cuda_probe':cuda_payload},
        'pytest_passed':test_count,'math_selfcheck_passed':math_payload.get('passed'),'math_selfcheck_total':math_payload.get('total'),
        'checks':checks,
        'release_policy':'The source archive may be built only after PUBLICATION_READY_SOURCE. The archive is extracted and the same dynamic scientific checks are run again.',
        'runtime_policy':'The costly FULL run has its own fail-before-output preflight: Python 3.10-3.12 plus pinned reachml==0.2.0a1 are required. Backend and CPU-fallback selection are operational overrides and do not invalidate the locked scientific protocol.',
        'cuda_sharing_policy':'CUDA execution does not require exclusive GPU ownership, idle utilization, an empty process list, or a minimum free-VRAM threshold. Device capability is checked; allocation failures remain runtime errors when CPU fallback is disabled.',
        'scientific_provenance':'Dependable XAI v0.4.7 is an engineering reference only; no scientific mathematics is imported.',
        'published_method_policy':'ReachML authors-package responsiveness is pinned. iCARMA is explicitly a paper-objective reproduction because no official public repository was identified at the review cutoff; it is never labeled official.',
        'full_scientific_run':'Not executed during source release validation. A bounded FULL protocol, cost preflight, all-branch FULL smoke, positive-release E2E, unit tests, integration tests, mathematical self-checks, and wheel build are mandatory before packaging.'
    }
    (ROOT/'RELEASE_VALIDATION.json').write_text(json.dumps(payload,indent=2,default=str,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':status,'pytest_passed':test_count,'math_checks':f"{math_payload.get('passed')}/{math_payload.get('total')}",'checks':[{'name':c['name'],'status':c['status']} for c in checks]},indent=2))
    return 0 if status=='PUBLICATION_READY_SOURCE' else 2

if __name__=='__main__':
    code=main()
    try: sys.stdout.flush(); sys.stderr.flush()
    finally: os._exit(int(code))
