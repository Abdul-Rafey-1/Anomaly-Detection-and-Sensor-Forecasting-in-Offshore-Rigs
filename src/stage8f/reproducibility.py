"""Fingerprint prior artifacts without opening any reserved sensor or prediction Parquet."""
import hashlib
import json
import platform
from importlib.metadata import version
from experiments.stage_8f.inputs import ROOT, HERE, TABLES, FIGS, CFG, digest
from .normalization import OUT


def previous(name):
    path = ROOT/name
    h = hashlib.sha256()
    for f in sorted([path] if path.is_file() else path.rglob("*")):
        key = f.relative_to(ROOT).as_posix()
        if not f.is_file() or any(t in key.lower() for t in
                ("stage_8f","08fa","project_status","__pycache__","src/stage8f/","08fb")):
            continue
        h.update(key.encode())
        fingerprint = (str((f.stat().st_size,f.stat().st_mtime_ns))
                       if name=="data" or f.suffix==".parquet" else digest(f))
        h.update(fingerprint.encode())
    return h.hexdigest()


def check():
    archive = HERE/"archive_8fa"
    prior = json.loads((archive/"reproducibility_manifest.json").read_text())
    for key, expected in prior["sha256"].items():
        path = ROOT/key
        actual = archive/"config.yaml" if path==HERE/"config.yaml" else path
        assert digest(actual)==expected, key
    assert (HERE/"config.yaml").read_text().startswith((archive/"config.yaml").read_text())
    for name,expected in prior["prior_fingerprints"].items():
        assert previous(name)==expected, name
    print("Preserved",len(prior["sha256"]),"8F-A hashes including archived settings and",
          len(prior["prior_fingerprints"]),"previous workspace fingerprints")
    return prior


def run():
    prior = check()
    files = [HERE/"config.yaml", *list((HERE/"archive_8fa").glob("*")),
             ROOT/"docs/PHASE_08FB_REPORT.md", ROOT/"docs/PROJECT_STATUS.md",
             ROOT/"notebooks/08FB_normalization_features.ipynb",
             *(ROOT/"src/stage8f").glob("*.py"), *OUT.glob("*.parquet"), *FIGS.glob("fb_*.png"),
             *[p for p in TABLES.glob("*.csv") if p.relative_to(ROOT).as_posix() not in prior["sha256"]]]
    hashes = {f.relative_to(ROOT).as_posix():digest(f) for f in files}
    for k,v in prior["sha256"].items():
        if k.endswith(("/minutes.parquet","/main_eligibility.parquet","/stage8d_split_manifest.csv")):
            hashes[k]=v
    doc = dict(stage="8F-B", seed=CFG["seed"], parameters=CFG["stage_8fb"],
        sensors=CFG["sensors"], main=CFG["configurations"]["main"], python=platform.python_version(),
        libraries={name:version(name) for name in prior["libraries"]},
        prior_manifest="archive_8fa/reproducibility_manifest.json", reserved_sensor_files_opened=0,
        prior_fingerprints=prior["prior_fingerprints"], preservation=prior["preservation"],
        sha256=hashes)
    (HERE/"reproducibility_manifest.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")
    print("Recorded",len(hashes),"SHA-256 hashes")


if __name__=="__main__":
    run()

