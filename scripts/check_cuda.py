import json
from saa_xai.runtime import resolve_compute_runtime
print(json.dumps(resolve_compute_runtime({"backend":"auto"}).manifest(), indent=2))
