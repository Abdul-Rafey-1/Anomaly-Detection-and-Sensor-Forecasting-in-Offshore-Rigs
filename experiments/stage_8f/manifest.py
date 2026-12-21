"""Capture input, output and code fingerprints without opening reserved source files."""
import hashlib
import importlib.metadata as packages
import json
import platform

from .inputs import ROOT, HERE, CFG, DATA, TABLES, FIGS, MANIFEST, digest, table, path_for


def prior_digest(folder):
    path = ROOT/folder
    h = hashlib.sha256()
    for f in sorted([path] if path.is_file() else path.rglob("*")):
        if not f.is_file() or any(t in f.relative_to(ROOT).as_posix().lower()
                                  for t in ["stage_8f","08fa","project_status","__pycache__"]):
            continue
        h.update(f.relative_to(ROOT).as_posix().encode())
        if folder=="data" or f.suffix==".parquet":
            # No content reads of earlier feature matrices or test predictions.
            value = str((f.stat().st_size,f.stat().st_mtime_ns))
        else:
            value = digest(f)
        h.update(value.encode())
    return h.hexdigest()


def run():
    before = json.loads((HERE/"preservation_before.json").read_text())
    after = {name:prior_digest(name) for name in before}
    assert before==after, "Prior workspace changed since the assessment snapshot"
    source = table("development_inputs")
    for r in source.itertuples():
        assert digest(path_for(r.instance))==r.sha256
    files = [MANIFEST,ROOT/"config.yaml",HERE/"config.yaml",HERE/"preservation_before.json",
             ROOT/"src/data_loader.py",ROOT/"src/preprocessing.py",ROOT/"docs/PHASE_08FA_REPORT.md",
             ROOT/"notebooks/08FA_eligibility_assessment.ipynb",*HERE.glob("*.py"),
             *TABLES.glob("*.csv"),*FIGS.glob("*.png"),*DATA.glob("*.parquet")]
    doc = dict(stage=CFG["stage"],seed=CFG["seed"],python=platform.python_version(),
               libraries={k:packages.version(k) for k in [
                   "numpy","pandas","pyarrow","matplotlib","PyYAML","nbformat","nbclient","ipykernel"]},
               split_source=CFG["manifest"],reserved_sensor_files_opened=0,
               original_inputs="See outputs/tables/stage_8f/development_inputs.csv for per-file SHA-256",
               preservation="SHA-256 of sorted paths and content hashes. For data/ and Parquets use size and mtime_ns only. Excludes Stage 8F, status and Python caches.",
               prior_fingerprints=after,sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    (HERE/"reproducibility_manifest.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    print("Verified",len(source),"development input hashes and earlier snapshots. Recorded",len(files),"hashes.")


if __name__=="__main__":
    run()

