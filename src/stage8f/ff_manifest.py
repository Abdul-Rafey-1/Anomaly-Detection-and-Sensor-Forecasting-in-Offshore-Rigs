"""Freeze final evaluation outputs while checking all earlier experiment hashes."""
import hashlib
import json
import platform
from importlib.metadata import version
from experiments.stage_8f.inputs import ROOT,HERE,TABLES,FIGS,MANIFEST,digest
from .final_evaluation import OUT

def run():
    archive=HERE/"archive_8fe"
    old=json.loads((archive/"reproducibility_manifest.json").read_text())
    for name,h in old["sha256"].items():
        p=ROOT/name
        if p==ROOT/"docs/PROJECT_STATUS.md":p=archive/p.name
        assert digest(p)==h,name
    for name,expected in old["prior_fingerprints"].items():
        folder=ROOT/name;h=hashlib.sha256()
        for p in sorted([folder] if folder.is_file() else folder.rglob("*")):
            key=p.relative_to(ROOT).as_posix()
            if not p.is_file() or any(t in key.lower() for t in
               ["stage_8f","08fa","08fb","08fc","08fd","08fe","08ff","phase_08f_report",
                "src/stage8f/","project_status","__pycache__"]):continue
            h.update(key.encode())
            value=str((p.stat().st_size,p.stat().st_mtime_ns)) if name=="data" or p.suffix==".parquet" else digest(p)
            h.update(value.encode())
        assert h.hexdigest()==expected,name
    paths=[MANIFEST,HERE/"config.yaml",HERE/"final_evaluation_settings.json",*archive.glob("*"),
        ROOT/"docs/PHASE_08FF_REPORT.md",ROOT/"docs/PHASE_08F_REPORT.md",ROOT/"docs/PROJECT_STATUS.md",
        ROOT/"notebooks/08FF_final_comparative_evaluation.ipynb",*(ROOT/"src/stage8f").glob("*.py"),
        *OUT.glob("*.parquet"),OUT/"well_multiplicities.npy",*TABLES.glob("*.csv"),*FIGS.glob("ff_*.png")]
    frozen_inputs=[ROOT/k for k in old["sha256"] if k.endswith(("8fd/predictions.parquet","8fe/predictions.parquet"))]
    paths.extend(frozen_inputs)
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    doc=dict(stage="8F-F",seed=42,bootstrap_replicates=2000,cluster_unit="whole well",
        settings=json.loads((HERE/"final_evaluation_settings.json").read_text()),
        python=platform.python_version(),packages={k:version(k) for k in ["numpy","pandas","scikit-learn","pyarrow","matplotlib","nbclient"]},
        previous_manifest="archive_8fe/reproducibility_manifest.json",
        prior_fingerprints=old["prior_fingerprints"],reserved_sensor_files_opened=0,
        model_fits=0,threshold_fits=0,sha256=hashes)
    (HERE/"reproducibility_manifest.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    assert all(digest(ROOT/k)==v for k,v in hashes.items())
    print("Verified",len(old["sha256"]),"earlier artifact hashes and",len(hashes),"final input/output hashes")
if __name__=="__main__":run()

