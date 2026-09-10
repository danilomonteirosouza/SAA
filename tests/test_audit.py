from pathlib import Path
from saa_xai.audit import audit_project
def test_audit_complete_project():
    root=Path(__file__).resolve().parents[1]; r=audit_project(root); assert r['status']=='PASS' and r['completion_percent']==100
