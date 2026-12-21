"""Hash new Stage 9A deliverables and verified prior references."""
import json
import platform
from importlib.metadata import version
from .eligibility import ROOT,SOURCE,TABLES,FIGS,CONFIG,CFG,digest,population
from .verify import previous

def run():
    checked=previous()
    files=[CONFIG,ROOT/"config/phase_09_prior_project_plan.md",ROOT/"AGENTS.md",ROOT/"config.yaml",
           ROOT/"docs/PROJECT_PLAN.md",ROOT/"docs/PROJECT_STATUS.md",ROOT/"docs/PHASE_09A_REPORT.md",
           ROOT/"notebooks/09A_anomaly_eda.ipynb",ROOT/CFG["inventory"],ROOT/CFG["split_manifest"],
           SOURCE/"dataset.ini",ROOT/"outputs/tables/labels.csv",
           ROOT/"experiments/stage_8f/reproducibility_manifest.json",
           *(ROOT/"src/module_c").glob("*.py"),*TABLES.glob("*.csv"),*FIGS.glob("*.png")]
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    src=population()
    def metadata(r):
        p=SOURCE/r.instance
        stat=p.stat()
        assert stat.st_size==r.bytes
        return dict(instance=r.instance,bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,archived_label_rows=int(r.rows))
    doc=dict(stage="9A",configuration=CFG,python=platform.python_version(),
        packages={p:version(p) for p in ["numpy","pandas","pyarrow","matplotlib","nbclient","pyyaml"]},
        prior_hashes_checked=checked,reserved_source_files_opened=0,
        native_source_metadata=[metadata(r) for r in src.itertuples()],
        source_fingerprint_method="archived bytes and current directory metadata; sealed file contents are not read",
        assumptions=["Earliest-start ownership carried forward from the all-class inventory",
            "One labelled event recording is a descriptive event unit",
            "Sealed counts after ownership are bounded using archived label totals",
            "Sensor analysis uses proposed training wells only",
            "No detectors or thresholds estimated"],sha256=hashes)
    (TABLES/"reproducibility_manifest.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    assert all(digest(ROOT/name)==h for name,h in hashes.items())
    print("Verified",checked,"previous file hashes and",len(hashes),"Stage 9A artifact and input hashes")
if __name__=="__main__":run()

