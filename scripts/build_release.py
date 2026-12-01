from __future__ import annotations
import hashlib, json, os, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_common import source_tree_digest, seal_files

ROOT=Path(__file__).resolve().parents[1]
VERSION='0.4.0'
NAME=f'selective_actionability_assurance_cuda_native_v{VERSION.replace(".","")}'
OUTDIR=Path('/mnt/data')
ARCHIVE_EXCLUDE_DIRS={'.pytest_cache','__pycache__','results','build','dist','.git','.release-check-logs'}
CLEANABLE_DIRS={'.pytest_cache','build','dist','.release-check-logs'}
EXCLUDE_FILES={'.coverage','ARCHIVE_VALIDATION.json','FILE_MANIFEST.sha256'}


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def clean_runtime_debris(root: Path) -> None:
    """Remove generated build/test debris only. Never delete results or VCS metadata."""
    for name in CLEANABLE_DIRS:
        p=root/name
        if p.exists(): shutil.rmtree(p,ignore_errors=True)
    for p in root.rglob('__pycache__'):
        shutil.rmtree(p,ignore_errors=True)
    cov=root/'.coverage'
    if cov.exists(): cov.unlink()


def clean_files(root: Path) -> list[Path]:
    # Same inclusion semantics used by the validation seal, plus RELEASE_VALIDATION.
    files=seal_files(root)
    report=root/'RELEASE_VALIDATION.json'
    if report.is_file(): files.append(report)
    return sorted(set(files),key=lambda p:p.relative_to(root).as_posix())


def validator_env(root: Path) -> dict[str,str]:
    env=os.environ.copy()
    env['PYTHONPATH']=str(root/'src')+os.pathsep+env.get('PYTHONPATH','')
    env.update({'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','MPLBACKEND':'Agg'})
    return env


def run_post_extraction_validator(root: Path, *, timeout: int=180) -> dict:
    started=time.time()
    completed=subprocess.run(
        [sys.executable,'scripts/validate_release.py'],cwd=root,env=validator_env(root),
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        timeout=timeout,check=False,
    )
    report=root/'RELEASE_VALIDATION.json'; payload={}
    if report.is_file():
        try: payload=json.loads(report.read_text(encoding='utf-8'))
        except Exception as error: payload={'parse_error':repr(error)}
    current=source_tree_digest(root)
    seal_ok=payload.get('validated_source_digest')==current
    status='PASS' if completed.returncode==0 and payload.get('status')=='PUBLICATION_READY_SOURCE' and seal_ok else 'FAIL'
    return {'returncode':completed.returncode,'seconds':time.time()-started,'status':status,'validator_status':payload.get('status'),'seal_ok':seal_ok,'validated_source_digest':payload.get('validated_source_digest'),'current_source_digest':current,'pytest_passed':payload.get('pytest_passed'),'math_selfcheck_passed':payload.get('math_selfcheck_passed'),'math_selfcheck_total':payload.get('math_selfcheck_total')}


def require_fresh_validation_seal(root: Path) -> dict:
    report=root/'RELEASE_VALIDATION.json'
    if not report.is_file():
        raise RuntimeError('RELEASE_VALIDATION.json missing; run scripts/validate_release.py first')
    payload=json.loads(report.read_text(encoding='utf-8'))
    current=source_tree_digest(root)
    if payload.get('status')!='PUBLICATION_READY_SOURCE':
        raise RuntimeError('Source validation status is not PUBLICATION_READY_SOURCE')
    if payload.get('validated_source_digest')!=current:
        raise RuntimeError('Source tree changed after validation; rerun scripts/validate_release.py')
    return {'status':'PASS','validated_source_digest':current,'pytest_passed':payload.get('pytest_passed'),'math_selfcheck_passed':payload.get('math_selfcheck_passed'),'math_selfcheck_total':payload.get('math_selfcheck_total')}


def main() -> int:
    print('[release] start',flush=True)
    git_before=(ROOT/'.git').exists()
    clean_runtime_debris(ROOT)
    if git_before and not (ROOT/'.git').exists():
        raise RuntimeError('Release cleanup removed .git, which is forbidden')

    print('[release] validation seal',flush=True)
    try: pre=require_fresh_validation_seal(ROOT)
    except Exception as error:
        print(json.dumps({'status':'NOT_READY','stage':'validation_seal','error':repr(error)},indent=2)); return 2

    files=clean_files(ROOT)
    manifest_lines=[f'{sha(p)}  {p.relative_to(ROOT).as_posix()}' for p in files]
    manifest=ROOT/'FILE_MANIFEST.sha256'; manifest.write_text('\n'.join(manifest_lines)+'\n',encoding='utf-8')
    files=clean_files(ROOT)+[manifest]

    zip_path=OUTDIR/f'{NAME}.zip'; sha_path=OUTDIR/f'{NAME}.zip.sha256'; audit_path=OUTDIR/f'{NAME}_ARCHIVE_VALIDATION.json'
    for p in [zip_path,sha_path,audit_path]: p.unlink(missing_ok=True)

    print('[release] writing zip',flush=True)
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(files,key=lambda q:q.relative_to(ROOT).as_posix()): z.write(p,p.relative_to(ROOT).as_posix())

    print('[release] post-extraction definitive validation',flush=True)
    td=Path(tempfile.mkdtemp(prefix='saa-v034-archive-validation-'))
    try:
        extract=td/'src'; extract.mkdir()
        with zipfile.ZipFile(zip_path) as z:
            bad=z.testzip()
            if bad: raise RuntimeError(f'Corrupt ZIP member: {bad}')
            for info in z.infolist():
                target=(extract/info.filename).resolve()
                if not str(target).startswith(str(extract.resolve())+os.sep): raise RuntimeError(f'Unsafe ZIP path: {info.filename}')
                mode=(info.external_attr>>16)&0o170000
                if mode==0o120000: raise RuntimeError(f'Symlink forbidden in archive: {info.filename}')
            z.extractall(extract)
        manifest_errors=[]
        for line in (extract/'FILE_MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
            digest,rel=line.split('  ',1); p=extract/rel
            if not p.exists() or sha(p)!=digest: manifest_errors.append(rel)
        try: post=run_post_extraction_validator(extract,timeout=180)
        except subprocess.TimeoutExpired: post={'status':'FAIL','reason':'timeout'}
        print(f'[release] postvalidation={post.get("status")}',flush=True)
        status='PASS' if not manifest_errors and post.get('status')=='PASS' else 'FAIL'
        archive={'project':'Selective Actionability Assurance','version':VERSION,'status':status,'readiness':'PUBLICATION_READY_SOURCE_ARCHIVE' if status=='PASS' else 'NOT_READY','zip':zip_path.name,'zip_sha256':sha(zip_path),'manifest_entries':len(manifest_lines),'manifest_errors':manifest_errors,'source_validation_seal':pre,'post_extraction_definitive_validator':post,'note':'The 30-seed FULL is a separate runtime execution with fail-before-output dependency and compute-budget preflight.'}
        audit_path.write_text(json.dumps(archive,indent=2,allow_nan=False),encoding='utf-8')
        if status!='PASS': print(json.dumps(archive,indent=2)); return 3
    finally:
        shutil.rmtree(td,ignore_errors=True)

    digest=sha(zip_path); sha_path.write_text(f'{digest}  {zip_path.name}\n',encoding='utf-8')
    print(json.dumps({'status':'PUBLICATION_READY_SOURCE_ARCHIVE','zip':str(zip_path),'sha256':digest,'sha256_file':str(sha_path),'archive_validation':str(audit_path),'manifest_entries':len(manifest_lines)},indent=2))
    return 0

if __name__=='__main__':
    code=main()
    try: sys.stdout.flush(); sys.stderr.flush()
    finally: os._exit(int(code))
