import json
from saa_xai.atomic import atomic_write_json
from saa_xai.checkpointing import CheckpointKey,CheckpointStore
def test_atomic_json(tmp_path):
    p=tmp_path/'x.json'; atomic_write_json(p,{'a':1}); assert json.loads(p.read_text())['a']==1
def test_checkpoint_roundtrip(tmp_path):
    s=CheckpointStore(tmp_path); k=CheckpointKey('d','m',1,'g',.05); assert not s.is_complete(k); s.mark_complete(k); assert s.is_complete(k)
