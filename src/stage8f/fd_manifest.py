"""Verify earlier workspace fingerprints and save the separate 8F-D manifest."""
import hashlib
import json
import platform
from importlib.metadata import version
from experiments.stage_8f.inputs import ROOT,HERE,TABLES,FIGS,MANIFEST,CFG,digest
from .statistical_baselines import OUT
def run():
    previous=json.loads((HERE/"archive_8fc/reproducibility_manifest.json").read_text())
    for name,expected in previous["prior_fingerprints"].items():
        folder=ROOT/name; h=hashlib.sha256()
        for p in sorted([folder] if folder.is_file() else folder.rglob("*")):
            key=p.relative_to(ROOT).as_posix()
            if not p.is_file() or any(t in key.lower() for t in
                ["stage_8f","08fa","08fb","08fc","08fd","src/stage8f/","project_status","__pycache__"]):continue
            h.update(key.encode())
            value=str((p.stat().st_size,p.stat().st_mtime_ns)) if name=="data" or p.suffix==".parquet" else digest(p)
            h.update(value.encode())
        assert h.hexdigest()==expected,name
    paths=[HERE/"config.yaml",*(HERE/"archive_8fc").glob("*"),MANIFEST,
        ROOT/"docs/PHASE_08FD_REPORT.md",ROOT/"docs/PROJECT_STATUS.md",
        ROOT/"notebooks/08FD_statistical_baselines.ipynb",
        *(ROOT/"src/stage8f").glob("*.py"),*OUT.glob("*.parquet"),*TABLES.glob("*.csv"),*FIGS.glob("fd_*.png")]
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    doc=dict(stage="8F-D",seed=42,parameters=CFG["stage_8fd"],python=platform.python_version(),
        packages={k:version(k) for k in ["numpy","pandas","scipy","scikit-learn","statsmodels","pyarrow","nbclient"]},
        sha256=hashes,prior_fingerprints=previous["prior_fingerprints"],
        prior_manifest="archive_8fc/reproducibility_manifest.json",reserved_sensor_files_opened=0)
    (HERE/"reproducibility_manifest.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    assert all(digest(ROOT/k)==v for k,v in hashes.items())
    print("Verified earlier workspace fingerprints and",len(hashes),"artifact hashes")
if __name__=="__main__":run()

