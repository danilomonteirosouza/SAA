from pathlib import Path
import ast

def test_no_dependency_on_dependable_xai_package():
    root=Path(__file__).resolve().parents[1]/"src"; bad=[]
    for p in root.rglob("*.py"):
        tree=ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names=[]
            if isinstance(node,ast.Import): names=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom): names=[node.module or ""]
            if any(name.startswith("dependable_xai") for name in names): bad.append(str(p)); break
    assert not bad
