import pandas as pd
from saa_xai.artifacts import ArtifactStore
def test_artifact_csv(tmp_path):
    s=ArtifactStore(tmp_path); p=s.write_frame('x.csv',pd.DataFrame({'a':[1]})); assert p.exists() and pd.read_csv(p).iloc[0,0]==1
