"""Paths and file-naming conventions of Algorithm 1 (single source of truth for every other module).

Naming rule for experimental data (see data/README.md):
    data/<experiment_id>/<experiment_id>__<content>.<ext>
where <experiment_id> is the stem of the configuration file configs/<experiment_id>.json.
"""
import os
import sys

ALGO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../algo1_gats
PROJECT_ROOT = os.path.dirname(ALGO_ROOT)                                # .../pvrptw_research
BENCHMARKS_DIR = os.path.join(PROJECT_ROOT, "benchmarks")
REFERENCES_FILE = os.path.join(BENCHMARKS_DIR, "references", "pvrptw_references.json")
INSTANCE_DIR = os.path.join(BENCHMARKS_DIR, "instances", "cordeau2001_pvrptw")

CONFIG_DIR = os.path.join(ALGO_ROOT, "configs")
SHARED_CONFIG_DIR = os.path.join(CONFIG_DIR, "shared")
DATA_DIR = os.path.join(ALGO_ROOT, "data")
BUILD_DIR = os.path.join(ALGO_ROOT, "build")
SOLVER_BIN = os.path.join(BUILD_DIR, "pvsolve")
UNIT_TEST_BIN = os.path.join(BUILD_DIR, "pvtests")
TEST_REPORT_DIR = os.path.join(ALGO_ROOT, "utils", "tests", "reports")


def ensure_import_path():
    """Make `import algorithms / experiments / utils` work when a script is started with `python3 -I`."""
    if ALGO_ROOT not in sys.path:
        sys.path.insert(0, ALGO_ROOT)


def config_path(experiment_id):
    """configs/<experiment_id>.json (accepts an id, a file name or a path)."""
    if os.path.sep in experiment_id or experiment_id.endswith(".json"):
        return os.path.abspath(experiment_id)
    return os.path.join(CONFIG_DIR, experiment_id + ".json")


def experiment_id_from_path(path):
    return os.path.splitext(os.path.basename(path))[0]


def experiment_dir(experiment_id):
    return os.path.join(DATA_DIR, experiment_id)


def data_file(experiment_id, content, ext):
    """data/<id>/<id>__<content>.<ext>"""
    return os.path.join(experiment_dir(experiment_id), f"{experiment_id}__{content}.{ext}")


def raw_dir(experiment_id):
    """Per-run raw solver output folders: data/<id>/<id>__raw/<run_id>/"""
    return os.path.join(experiment_dir(experiment_id), f"{experiment_id}__raw")


def bank_dir(experiment_id):
    """Seed banks generated for the experiment: data/<id>/<id>__banks/"""
    return os.path.join(experiment_dir(experiment_id), f"{experiment_id}__banks")


def instance_path(file_name):
    return os.path.join(INSTANCE_DIR, file_name)
