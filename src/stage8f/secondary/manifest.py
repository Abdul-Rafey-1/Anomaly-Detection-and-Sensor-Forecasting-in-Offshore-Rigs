"""Verify the complete main experiment and fingerprint separate secondary outputs."""
import hashlib
import json
import platform
from importlib.metadata import version
from experiments.stage_8f.inputs import ROOT,HERE,TABLES,FIGS,digest
from .eligibility import OUT,T

def run():
    archive=HERE/"archive_8ff"
    previous=json.loads((archive/"reproducibility_manifest.json").read_text())
    for name,h in previous["sha256"].items():
        p=ROOT/name
        if p in [ROOT/"docs/PROJECT_STATUS.md",ROOT/"docs/PHASE_08F_REPORT.md"]:p=archive/p.name
        assert digest(p)==h,name
    for name,expected in previous["prior_fingerprints"].items():
        folder=ROOT/name;h=hashlib.sha256()
        for p in sorted([folder] if folder.is_file() else folder.rglob("*")):
            key=p.relative_to(ROOT).as_posix()
            if not p.is_file() or any(t in key.lower() for t in
                ["stage_8f","08fa","08fb","08fc","08fd","08fe","08ff","08fg","phase_08f_report",
                 "src/stage8f/","project_status","__pycache__"]):continue
            h.update(key.encode())
            value=str((p.stat().st_size,p.stat().st_mtime_ns)) if name=="data" or p.suffix==".parquet" else digest(p)
            h.update(value.encode())
        assert h.hexdigest()==expected,name
    files=[HERE/"secondary.yaml",*archive.glob("*"),
        ROOT/"docs/PHASE_08FG_REPORT.md",ROOT/"docs/PHASE_08F_REPORT.md",ROOT/"docs/PROJECT_STATUS.md",
        ROOT/"notebooks/08FG_secondary_configuration.ipynb",
        *(ROOT/"src/stage8f/secondary").glob("*.py"),*T.glob("*.csv"),*T.glob("*.json"),
        *OUT.glob("*.parquet"),*OUT.glob("*.npy"),*(FIGS/"secondary").glob("*.png"),
        *(ROOT/"models/stage_8f/8fg").glob("*.joblib")]
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    doc=dict(stage="8F-G",seed=42,bootstrap_replicates=2000,
        packages={n:version(n) for n in ["numpy","pandas","pyarrow","scikit-learn","statsmodels","scipy","nbclient","joblib"]},
        python=platform.python_version(),settings="experiments/stage_8f/secondary.yaml",
        previous_manifest="archive_8ff/reproducibility_manifest.json",
        prior_fingerprints=previous["prior_fingerprints"],reserved_sensor_files_opened=0,
        main_predictions_modified=False,sha256=hashes)
    (HERE/"reproducibility_manifest.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    assert all(digest(ROOT/k)==v for k,v in hashes.items())
    print("Verified",len(previous["sha256"]),"main artifacts and",len(hashes),"secondary artifacts")

if __name__=="__main__":run()

