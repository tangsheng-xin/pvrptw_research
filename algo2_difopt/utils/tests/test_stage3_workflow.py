"""Verification of the Stage-3 workflow without a cloud account (nothing billable, nothing written to data/).

* utils/dotenv.py parsing (comments, quotes, BOM, export prefix);
* the AutoDL client against a local mock of the documented API (envelope, Authorization header, errors, redaction);
* bundle contents (POSIX member names, effective configuration) and safe extraction of downloaded results;
* end to end (needs bash; skipped on Windows): mock AutoDL API + LocalHost instead of SSH; the 'remote' Stage 3
  really runs (CPU, tiny budget) from the unpacked bundle in a temporary directory. Checks that the results are
  downloaded and verified BEFORE power_off, that power_off is always called (also when the remote run fails), that
  the watchdog is disarmed, and that the token appears in no output file.
"""
import json
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from algorithms.core.optimizer import BASE_CONFIG  # noqa: E402
from experiments import config, stage3_remote  # noqa: E402
from utils import dotenv, io, paths  # noqa: E402
from utils.gpu_platform import AutoDLClient, AutoDLError  # noqa: E402
from utils.remote_host import LocalHost  # noqa: E402

TOKEN = "test-token-7c1d5e9a"  # fake value; must never appear in any written file
NEEDS_BASH = pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="LocalHost needs bash (POSIX)")


# ---------------------------------------------------------------- mock of the documented AutoDL Pro API
class MockAutoDL:
    def __init__(self, fail_create=False):
        self.calls, self.state, self.fail_create = [], {}, fail_create
        self.lock = threading.Lock()
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _handle(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}
                ep = self.path.split("?")[0].rsplit("/", 1)[-1]
                with mock.lock:
                    mock.calls.append(dict(method=self.command, endpoint=ep, body=body, auth=self.headers.get("Authorization"), t=time.time()))
                    out = mock.respond(self.command, ep, body, self.headers.get("Authorization"))
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = _handle
            do_POST = _handle

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def respond(self, method, ep, body, auth):
        ok = lambda data: dict(code="Success", data=data, msg="", request_id="r1")  # noqa: E731
        if auth != TOKEN:
            return dict(code="AuthorizationFailed", data=None, msg="bad token", request_id="r0")
        uid = body.get("instance_uuid")
        if ep == "create":
            if self.fail_create:
                return dict(code="NoStock", data=None, msg="no gpu", request_id="r2")
            self.state["pro-test0001"] = dict(status="running", name=body.get("instance_name"))
            return ok("pro-test0001")
        if ep == "status":
            return ok(self.state[uid]["status"])
        if ep == "snapshot":
            return ok(dict(proxy_host="127.0.0.1", ssh_port=22, root_password="pw-secret", payg_price=1970, origin_pay_price=3030,
                           snapshot_gpu_alias_name="MOCK GPU", region_sign="test"))
        if ep == "list":
            return ok(dict(list=[dict(uuid=k, name=v["name"], status=v["status"]) for k, v in self.state.items()], max_page=1))
        if ep == "power_off":
            self.state[uid]["status"] = "shutdown"
            return ok(None)
        if ep == "power_on":
            self.state[uid]["status"] = "running"
            return ok(None)
        if ep == "release":
            self.state.pop(uid, None)
            return ok(None)
        return dict(code="NotFound", data=None, msg=ep, request_id="r3")

    def endpoints(self):
        return [c["endpoint"] for c in self.calls]

    def close(self):
        self.srv.shutdown()


# ---------------------------------------------------------------- unit checks
def test_dotenv_parse():
    text = '\ufeff# comment\nexport AUTODL_TOKEN="abc def"\nAUTODL_AUTHORISE_SPENDING=yes  # inline\nEMPTY=\nnoequals\nQ=\'x=y\'\n'
    d = dotenv.parse(text)
    assert d == {"AUTODL_TOKEN": "abc def", "AUTODL_AUTHORISE_SPENDING": "yes", "EMPTY": "", "Q": "x=y"}
    assert dotenv.truthy("Yes") and not dotenv.truthy("no") and not dotenv.truthy(None)


def test_env_template_is_safe():
    d = dotenv.parse(open(dotenv.ENV_TEMPLATE, encoding="utf-8").read())
    assert d["AUTODL_TOKEN"] == "" and d["AUTODL_AUTHORISE_SPENDING"] == "no"


def test_client_against_mock_api():
    m = MockAutoDL()
    logs = []
    try:
        c = AutoDLClient(TOKEN, m.url, log=logs.append)
        uid = c.create(dict(req_gpu_amount=1, expand_system_disk_by_gb=0, gpu_spec_uuid="5090-p", image_uuid="img", cuda_v_from=128,
                            instance_name="t1"))
        assert uid == "pro-test0001" and c.status(uid) == "running"
        assert c.snapshot(uid)["ssh_port"] == 22
        assert [i["uuid"] for i in c.find_by_name("t1")] == [uid]
        c.power_off(uid)
        assert c.status(uid) == "shutdown"
        assert all(x["auth"] == TOKEN for x in m.calls)
        assert [x["method"] for x in m.calls if x["endpoint"] in ("status", "snapshot")] == ["GET"] * 3
        with pytest.raises(AutoDLError):
            AutoDLClient("wrong-token", m.url).status(uid)
        dump = json.dumps(logs)
        assert TOKEN not in dump and "pw-secret" not in dump  # token never logged, root_password redacted
    finally:
        m.close()


def test_safe_extract_rejects_traversal(tmp_path):
    tp = tmp_path / "r.tar.gz"
    src = tmp_path / "f.txt"
    src.write_text("x", encoding="utf-8")
    with tarfile.open(tp, "w:gz") as t:
        t.add(src, arcname="a2_stage3/a2_stage3__runs.csv")
        t.add(src, arcname="logs/stage3.log")
        t.add(src, arcname="../evil.txt")
        t.add(src, arcname="other/x.txt")
    n = stage3_remote.safe_extract_results(str(tp), str(tmp_path / "data"), "a2_stage3")
    assert n == 2
    assert (tmp_path / "data" / "a2_stage3" / "a2_stage3__runs.csv").exists()
    assert (tmp_path / "data" / "a2_stage3" / "a2_stage3__remote_logs" / "stage3.log").exists()
    assert not (tmp_path / "evil.txt").exists()


# ---------------------------------------------------------------- end-to-end helpers
def tiny_cfg(remote_dir, api, **platform):
    cfg = config.load("a2_stage3")
    cfg.update(device="cpu", instances=["pr01"], seeds=[1], init_families=["geographic"], stage_deadline_h=0.1, max_seconds_per_trial=60,
               reserve_s=10, hard_deadline_margin_s=10, cpu_workers=2, decode_queue=4, max_batch=4, init_concurrency=2, repair_seconds=2,
               pilot_batch_sizes=[1], pilot_steps=2, solver_overrides={"steps": 60, "decode_every": 30})
    P = dict(cfg["platform"], api_host=api, remote_dir=remote_dir, python_setup="existing", python_executable=sys.executable,
             max_rental_hours=0.5, boot_timeout_min=1, ssh_timeout_min=1, setup_timeout_min=2, download_reserve_min=1,
             power_off_timeout_min=1, status_poll_s=0.2, job_poll_s=1, remote_watchdog=True, release_after_download=False)
    P.update(platform)
    cfg["platform"] = P
    return cfg


class Sandbox:
    """Temporary DATA_DIR with a fake Stage-2 tuning result, and a temporary 'remote' directory."""

    def __enter__(self):
        self.tmp = tempfile.mkdtemp(prefix="a2_stage3_test_")
        self.real = paths.DATA_DIR
        paths.DATA_DIR = os.path.join(self.tmp, "data")
        frozen = dict(BASE_CONFIG, _label="frozen")
        io.atomic_json(paths.data_file("a2_stage2", "tuning", "json"),
                       dict(schema_version="a2-tuning/1", selected=dict(label="baseline", overrides={}, config=frozen, rule="test")))
        self.remote = os.path.join(self.tmp, "remote")
        return self

    def __exit__(self, *exc):
        paths.DATA_DIR = self.real
        shutil.rmtree(self.tmp, ignore_errors=True)

    def files_containing(self, needle):
        hits = []
        for dp, _, fs in os.walk(self.tmp):
            for f in fs:
                p = os.path.join(dp, f)
                if f.endswith(".gz"):
                    continue
                with open(p, "rb") as fh:
                    if needle.encode() in fh.read():
                        hits.append(os.path.relpath(p, self.tmp))
        return hits


def wait_file(path, timeout_s=20):
    t_end = time.time() + timeout_s
    while time.time() < t_end and not os.path.exists(path):
        time.sleep(0.2)
    return os.path.exists(path)


@NEEDS_BASH
def test_stage3_end_to_end_with_mock_platform():
    m = MockAutoDL()
    try:
        with Sandbox() as sb:
            cfg = tiny_cfg(sb.remote, m.url)
            wf = stage3_remote.Stage3Remote(cfg, AutoDLClient(TOKEN, m.url), lambda snap: LocalHost(), token=TOKEN)
            wf.client.log = lambda rec: wf.events.log("api", **rec)
            st = wf.execute()
            assert st["final"] and st["trials_done"] == 1
            ep = m.endpoints()
            assert ep[0] == "create" and "snapshot" in ep and ep.count("power_off") == 1 and "release" not in ep
            # order: results downloaded (local events) before power_off reached the API
            evs = [json.loads(x) for x in open(paths.data_file("a2_stage3", "remote_events", "jsonl"), encoding="utf-8")]
            t_dl = next(e["wall"] for e in evs if e["ev"] == "results_downloaded")
            t_off = next(c["t"] for c in m.calls if c["endpoint"] == "power_off")
            assert t_dl < t_off
            state = io.read_json(paths.data_file("a2_stage3", "remote_state", "json"))
            assert state["powered_off"] and state["downloaded"] and state["instance_uuid"] == "pro-test0001"
            for content, ext in (("runs", "csv"), ("summary", "csv"), ("design", "json"), ("status", "json"), ("frozen_config", "json"),
                                 ("device_pilot", "json"), ("best_solutions", "jsonl"), ("trajectory", "csv")):
                assert os.path.exists(paths.data_file("a2_stage3", content, ext)), content
            assert os.path.exists(os.path.join(paths.data_file("a2_stage3", "remote_logs"), "stage3.log"))
            # watchdog was armed and then stopped by the workflow; the uploaded token was deleted
            assert wait_file(os.path.join(sb.remote, "logs", "watchdog.exit"))
            assert not os.path.exists(os.path.join(sb.remote, ".autodl_token"))
            assert sb.files_containing(TOKEN) == [] and sb.files_containing("pw-secret") == []
            # a second run does not rent anything: the stage is complete
            n = len(m.calls)
            wf2 = stage3_remote.Stage3Remote(cfg, AutoDLClient(TOKEN, m.url), lambda snap: LocalHost(), token=TOKEN)
            wf2.execute()
            assert len(m.calls) == n
    finally:
        m.close()


@NEEDS_BASH
def test_stage3_failure_still_downloads_and_powers_off():
    m = MockAutoDL()
    try:
        with Sandbox() as sb:
            cfg = tiny_cfg(sb.remote, m.url, python_executable="/nonexistent/python", remote_watchdog=False)
            wf = stage3_remote.Stage3Remote(cfg, AutoDLClient(TOKEN, m.url), lambda snap: LocalHost(), token=TOKEN)
            with pytest.raises(stage3_remote.Stage3Error):
                wf.execute()
            assert m.endpoints().count("power_off") == 1
            state = io.read_json(paths.data_file("a2_stage3", "remote_state", "json"))
            assert state["powered_off"] and state["downloaded"]
            assert os.path.exists(os.path.join(paths.data_file("a2_stage3", "remote_logs"), "stage3.log"))
            # a new run refuses nothing now (instance confirmed off); an unconfirmed one would block a new rental
            state["powered_off"] = False
            io.atomic_json(paths.data_file("a2_stage3", "remote_state", "json"), state)
            wf2 = stage3_remote.Stage3Remote(cfg, AutoDLClient(TOKEN, m.url), lambda snap: LocalHost(), token=TOKEN)
            with pytest.raises(stage3_remote.Stage3Error, match="recover"):
                wf2.execute()
            wf2.events.close()
    finally:
        m.close()


def test_create_error_rents_nothing():
    m = MockAutoDL(fail_create=True)
    try:
        with Sandbox() as sb:
            cfg = tiny_cfg(sb.remote, m.url)
            wf = stage3_remote.Stage3Remote(cfg, AutoDLClient(TOKEN, m.url), lambda snap: LocalHost(), token=TOKEN)
            with pytest.raises(AutoDLError):
                wf.execute()
            assert m.endpoints() == ["create"]
    finally:
        m.close()


def test_bundle_has_posix_paths_and_effective_config():
    with Sandbox() as sb:
        cfg = tiny_cfg(sb.remote, "http://127.0.0.1:9")
        stage3_remote.write_frozen_config(cfg)
        out = os.path.join(sb.tmp, "b.tar.gz")
        b = stage3_remote.make_bundle(cfg, out)
        with tarfile.open(out) as t:
            names = t.getnames()
            shipped = json.loads(t.extractfile("pvrptw_research/algo2_difopt/configs/a2_stage3.json").read().decode("utf-8"))
        assert all("\\" not in n and n.startswith("pvrptw_research/") for n in names)
        assert "pvrptw_research/benchmarks/instances/cordeau2001_pvrptw/pr01.txt" in names
        assert "pvrptw_research/algo2_difopt/data/a2_stage3/a2_stage3__frozen_config.json" in names
        assert not any(n.endswith(".env") or "/reports/" in n or "__pycache__" in n for n in names)
        assert shipped["device"] == "cpu" and shipped["instances"] == ["pr01"] and b["files"] == len(names)


@NEEDS_BASH
def test_recover_downloads_and_powers_off():
    m = MockAutoDL()
    try:
        with Sandbox() as sb:
            cfg = tiny_cfg(sb.remote, m.url)
            uid = AutoDLClient(TOKEN, m.url).create(dict(instance_name="lost"))
            # what an interrupted run leaves: partial remote data, a state file without confirmed power off
            rdata = os.path.join(sb.remote, "pvrptw_research", "algo2_difopt", "data", "a2_stage3")
            os.makedirs(rdata)
            io.atomic_json(os.path.join(rdata, "a2_stage3__status.json"), dict(stage=3, final=False, trials_done=3))
            io.atomic_json(paths.data_file("a2_stage3", "remote_state", "json"),
                           dict(instance_uuid=uid, powered_off=False, cap_wall=time.time() + 600))
            wf = stage3_remote.Stage3Remote(cfg, AutoDLClient(TOKEN, m.url), lambda snap: LocalHost(), token=TOKEN)
            state = wf.recover()
            assert state["downloaded"] and state["powered_off"]
            assert io.read_json(paths.data_file("a2_stage3", "status", "json"))["trials_done"] == 3
            assert m.endpoints()[-1] == "status" and m.endpoints().count("power_off") == 1
            # recovering again: instance is off and already downloaded -> no further API action besides status
            n = m.endpoints().count("power_off")
            stage3_remote.Stage3Remote(cfg, AutoDLClient(TOKEN, m.url), lambda snap: LocalHost(), token=TOKEN).recover()
            assert m.endpoints().count("power_off") == n
    finally:
        m.close()


def test_stage3_instances_equal_algorithm1_main_experiment():
    """Stage 3 must use exactly the instances of Algorithm 1's main experiment (same instances and references)."""
    a1 = io.read_json(os.path.join(paths.PROJECT_ROOT, "algo1_gats", "configs", "a1_exp_main.json"))["instances"]
    a2 = config.load("a2_stage3")["instances"]
    assert a2 == a1, (a2, a1)
    refs = io.read_json(paths.REFERENCES_FILE)["instances"]
    assert all(refs[k]["directly_comparable"] for k in a2)
    assert all(os.path.exists(paths.instance_file(k)) for k in a2)
