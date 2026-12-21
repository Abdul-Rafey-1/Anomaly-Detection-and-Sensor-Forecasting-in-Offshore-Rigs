"""Fingerprint Stage 9B without altering the Stage 9A manifest."""
import json
import platform
from importlib.metadata import version
from .eligibility import ROOT,CONFIG,CFG,TABLES,FIGS,digest
from .preprocessing import OUT
from .verify_09b import preserve

def run():
    old,new=preserve()
    archive=ROOT/"config/archive_09a"
    prior=json.loads((archive/"reproducibility_manifest.json").read_text())
    files=[CONFIG,*archive.glob("*"),ROOT/"docs/PROJECT_STATUS.md",ROOT/"docs/PHASE_09B_REPORT.md",
           ROOT/"notebooks/09B_anomaly_preprocessing.ipynb",*OUT.glob("*.parquet"),
           *OUT.glob("*.csv"),*(ROOT/"src/module_c").glob("*.py"),*(FIGS/"9b").glob("*.png")]
    files += [p for p in TABLES.glob("*.csv") if p.relative_to(ROOT).as_posix() not in prior["sha256"]]
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    doc=dict(stage="9B",settings=CFG,python=platform.python_version(),
        packages={p:version(p) for p in ["numpy","pandas","scikit-learn","pyarrow","matplotlib","nbclient"]},
        assumptions=["Inclusive elapsed windows; metadata labels outside feature calculations",
            "First contiguous 300 owned seconds certified normal in the first clock run are commissioned",
            "Offline labels stand in for external certification; inference uses frozen registry only",
            "Global references fitted using confirmed-normal training windows only",
            "Training sampling deterministic, chronological within each file and capped per well",
            "No residual scores, detectors, thresholds or held-out test scoring"],
        earlier_stage_9a_hashes=old,earlier_experiment_hashes=new,
        reserved_files_opened=0,sha256=hashes)
    (TABLES/"reproducibility_manifest_09b.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    print("Verified",old,new,"prior hashes and recorded",len(hashes),"Stage 9B hashes")

if __name__=="__main__":run()

