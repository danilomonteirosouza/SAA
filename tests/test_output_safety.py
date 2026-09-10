from pathlib import Path
import json
import pytest
from saa_xai.safety import assert_safe_output_root, prepare_fresh_output_root, OUTPUT_SENTINEL


def test_safe_output_refuses_project_and_parent(tmp_path):
    project=tmp_path/'project'; project.mkdir()
    with pytest.raises(ValueError): assert_safe_output_root(project,project_root=project)
    with pytest.raises(ValueError): assert_safe_output_root(tmp_path,project_root=project)


def test_fresh_output_refuses_non_owned_nonempty_directory(tmp_path):
    target=tmp_path/'foreign'/'out'; target.mkdir(parents=True); (target/'keep.txt').write_text('x')
    with pytest.raises(RuntimeError,match='Refusing to delete'):
        prepare_fresh_output_root(target,scientific_fingerprint='abc',project_root=tmp_path/'project')
    assert (target/'keep.txt').exists()


def test_fresh_output_can_replace_only_owned_directory(tmp_path):
    project=tmp_path/'project'; project.mkdir(); target=tmp_path/'runs'/'out'
    target.mkdir(parents=True); (target/OUTPUT_SENTINEL).write_text(json.dumps({'owner':'selective-actionability-assurance','scientific_fingerprint':'old'})); (target/'old.txt').write_text('old')
    out=prepare_fresh_output_root(target,scientific_fingerprint='new',project_root=project)
    assert out==target.resolve() and not (target/'old.txt').exists() and (target/OUTPUT_SENTINEL).exists()


def test_release_builder_never_marks_git_as_cleanable():
    root=Path(__file__).resolve().parents[1]
    text=(root/'scripts/build_release.py').read_text()
    assert "ARCHIVE_EXCLUDE_DIRS" in text and "'.git'" in text
    clean_line=next(line for line in text.splitlines() if line.startswith('CLEANABLE_DIRS='))
    assert '.git' not in clean_line
