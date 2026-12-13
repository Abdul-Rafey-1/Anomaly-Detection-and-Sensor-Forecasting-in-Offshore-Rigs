"""Read one 3W recording at a time. Paths in config.yaml are repository-relative."""
from configparser import ConfigParser
from pathlib import Path

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]


def settings():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def dataset_info(folder):
    ini = ConfigParser()
    ini.optionxform = str
    with (folder / "dataset.ini").open(encoding="utf-8-sig") as stream:
        ini.read_file(stream)
    return ini


def instances(folder):
    for group in sorted(folder.iterdir()):
        if group.is_dir() and group.name.isdecimal():
            yield from sorted(group.glob("*.parquet"))


def open_instance(path):
    return pq.ParquetFile(path)


def read_columns(recording, columns):
    """Return exactly the requested physical fields, including timestamp if requested."""
    return recording.read(columns=columns, use_threads=False).to_pandas(ignore_metadata=True)

