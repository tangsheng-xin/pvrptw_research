"""Paths and file-naming conventions of Algorithm 2 (single source of truth for every other module).

Naming rule for experimental data (see data/README.md):
    data/<experiment_id>/<experiment_id>__<content>.<ext>
where <experiment_id> is the stem of the configuration file configs/<experiment_id>.json.
"""
import os
import sys

ALGO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../algo2_difopt
PROJECT_ROOT = os.path.dirname(ALGO_ROOT)                                # .../pvrptw_research
BENCHMARKS_DIR = os.path.join(PROJECT_ROOT, "benchmarks")
INSTANCE_DIR = os.path.join(BENCHMARKS_DIR, "instances", "cordeau2001_pvrptw")
REFERENCES_FILE = os.path.join(BENCHMARKS_DIR, "references", "pvrptw_references.json")
DATASET_MANIFEST = os.path.join(BENCHMARKS_DIR, "manifest.json")

CONFIG_DIR = os.path.join(ALGO_ROOT, "configs")
SHARED_CONFIG_DIR = os.path.join(CONFIG_DIR, "shared")
DATA_DIR = os.path.join(ALGO_ROOT, "data")
ALGORITHM_DIR = os.path.join(ALGO_ROOT, "algorithms")
EXPERIMENT_DIR = os.path.join(ALGO_ROOT, "experiments")
TEST_REPORT_DIR = os.path.join(ALGO_ROOT, "utils", "tests", "reports")


def ensure_import_path():
    if ALGO_ROOT not in sys.path:
        sys.path.insert(0, ALGO_ROOT)


def config_path(experiment_id):
    if "/" in experiment_id or "\\" in experiment_id or experiment_id.endswith(".json"):
        return os.path.abspath(experiment_id)
    return os.path.join(CONFIG_DIR, experiment_id + ".json")


def experiment_dir(experiment_id):
    return os.path.join(DATA_DIR, experiment_id)


def data_file(experiment_id, content, ext=None):
    """data/<id>/<id>__<content>.<ext> (ext=None -> a folder data/<id>/<id>__<content>/)"""
    name = f"{experiment_id}__{content}" + (f".{ext}" if ext else "")
    return os.path.join(experiment_dir(experiment_id), name)


def instance_file(key):
    return os.path.join(INSTANCE_DIR, f"{key}.txt")
