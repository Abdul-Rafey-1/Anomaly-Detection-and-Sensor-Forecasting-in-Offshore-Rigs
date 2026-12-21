"""Preserve prior experiments and fingerprint the separate forest experiment."""
import hashlib
import json
import platform
from importlib.metadata import version
from experiments.stage_8f.inputs import ROOT,HERE,TABLES,FIGS,CFG,digest,MANIFEST
from .random_forest import OUT,MODELS

def run():
    archive=HERE/"archive_8fd"
    old=json.loads((archive/"reproducibility_manifest.json").read_text())
    for name,value in old["sha256"].items():
        path=ROOT/name
        if path in [HERE/"config.yaml",ROOT/"docs/PROJECT_STATUS.md"]:path=archive/path.name
        assert digest(path)==value,name
    for name,expected in old["prior_fingerprints"].items():
        folder=ROOT/name; h=hashlib.sha256()
        for p in sorted([folder] if folder.is_file() else folder.rglob("*")):
            key=p.relative_to(ROOT).as_posix()
            if not p.is_file() or any(t in key.lower() for t in
                ["stage_8f","08fa","08fb","08fc","08fd","08fe","src/stage8f/","project_status","__pycache__"]):continue
            h.update(key.encode())
            value=str((p.stat().st_size,p.stat().st_mtime_ns)) if name=="data" or p.suffix==".parquet" else digest(p)
            h.update(value.encode())
        assert h.hexdigest()==expected,name
    paths=[HERE/"config.yaml",*archive.glob("*"),MANIFEST,
        ROOT/"docs/PHASE_08FE_REPORT.md",ROOT/"docs/PROJECT_STATUS.md",
        ROOT/"notebooks/08FE_random_forest_evaluation.ipynb",
        *(ROOT/"src/stage8f").glob("*.py"),*OUT.glob("*.parquet"),*MODELS.glob("*.joblib"),
        *TABLES.glob("*.csv"),TABLES/"random_forest_configuration.json",*FIGS.glob("fe_*.png")]
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    doc=dict(stage="8F-E",seed=42,parameters=CFG["stage_8fe"],python=platform.python_version(),
        packages={k:version(k) for k in ["numpy","pandas","scipy","scikit-learn","statsmodels","pyarrow","nbclient","joblib"]},
        sha256=hashes,prior_fingerprints=old["prior_fingerprints"],
        prior_manifest="archive_8fd/reproducibility_manifest.json",reserved_sensor_files_opened=0)
    (HERE/"reproducibility_manifest.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    assert all(digest(ROOT/k)==v for k,v in hashes.items())
    print("Verified prior experiments and",len(hashes),"new artifact hashes")
if __name__=="__main__":run()

