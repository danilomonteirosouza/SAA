from pathlib import Path
import importlib.util

ROOT=Path(__file__).resolve().parents[1]

def _load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def test_validate_cleanup_never_deletes_results(tmp_path):
    mod=_load(ROOT/'scripts/validate_release.py','validate_release_safety')
    results=tmp_path/'results'; results.mkdir(); keep=results/'scientific.csv'; keep.write_text('do not delete')
    (tmp_path/'.pytest_cache').mkdir()
    mod.cleanup_transient(tmp_path)
    assert keep.read_text()=='do not delete'
    assert not (tmp_path/'.pytest_cache').exists()

def test_build_cleanup_never_deletes_results(tmp_path):
    mod=_load(ROOT/'scripts/build_release.py','build_release_safety')
    results=tmp_path/'results'; results.mkdir(); keep=results/'scientific.csv'; keep.write_text('do not delete')
    (tmp_path/'build').mkdir()
    mod.clean_runtime_debris(tmp_path)
    assert keep.read_text()=='do not delete'
    assert not (tmp_path/'build').exists()
    assert 'results' not in mod.CLEANABLE_DIRS
    assert 'results' in mod.ARCHIVE_EXCLUDE_DIRS


def test_release_validation_seal_detects_source_change(tmp_path):
    import importlib.util, json, shutil
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('release_common',root/'scripts/release_common.py')
    common=importlib.util.module_from_spec(spec); spec.loader.exec_module(common)
    work=tmp_path/'p'; work.mkdir(); (work/'a.txt').write_text('a')
    d1=common.source_tree_digest(work); (work/'a.txt').write_text('b'); d2=common.source_tree_digest(work)
    assert d1 != d2
