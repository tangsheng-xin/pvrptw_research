"""Stage-3 workflow on the LOCAL computer: rent one GPU on AutoDL, run experiments/stage3.py there, bring the data
back, power the instance off. Started by `run_all.py` (stage a2_stage3) or `experiments/run_experiment.py a2_stage3`.

Sequence (every step is logged to data/a2_stage3/a2_stage3__remote_events.jsonl; the instance id and progress are
kept in data/a2_stage3/a2_stage3__remote_state.json so that an interrupted run can be recovered):
  0. checks: Stage-2 frozen configuration exists; AUTODL_TOKEN and AUTODL_AUTHORISE_SPENDING=yes are set
     (algo2_difopt/.env, loaded by run_all.py); no earlier instance of this experiment is still on;
  1. bundle: code (algorithms/, experiments/, utils/, configs/, requirements.txt), the Stage-3 instances,
     reference values, dataset manifest and the frozen configuration -> one tar.gz (POSIX paths);
  2. create a pay-as-you-go instance (configs/a2_stage3.json 'platform'); an uncertain create is reconciled by
     instance name before anything else (never two billable instances);
  3. wait for status 'running', read SSH details from the snapshot (password never logged), connect;
  4. upload + unpack the bundle, start the spending watchdog (optional), set up Python + PyTorch, check the GPU;
  5. start Stage 3 as a detached job (survives SSH drops) and poll it until it ends or the rental cap minus the
     download reserve is reached (then the job is stopped and its partial data kept);
  6. ALWAYS (also after errors or Ctrl+C): pack the remote data + logs, download, verify SHA-256, unpack into
     data/a2_stage3/ -- BEFORE power off, because the AutoDL docs do not say whether files can be downloaded from a
     powered-off instance;
  7. ALWAYS: disarm the watchdog, delete the uploaded token, power_off, wait until the status reports off;
     release only if configured AND the download was verified (default: keep; a powered-off Pro instance keeps its
     disk for 60 days and is then released automatically).
"""
from __future__ import annotations

import hashlib
import io as stdio
import json
import os
import posixpath
import shlex
import shutil
import tarfile
import tempfile
import time

from utils import dotenv, io, paths
from utils.gpu_platform import AutoDLClient, AutoDLError, DryRunClient, is_off
from utils.keep_awake import keep_awake
from utils.remote_host import RemoteError, SSHHost

REMOTE_SCRIPT_DIR = os.path.join(paths.ALGO_ROOT, "utils", "remote")
CODE_DIRS = ["algorithms", "experiments", "utils", "configs"]
CODE_FILES = ["requirements.txt"]
SKIP_DIRS = {"__pycache__", "reports", ".pytest_cache", "tests"}  # the GPU machine needs no tests
SKIP_SUFFIX = (".pyc", ".pyo", ".tmp")


class Stage3Error(RuntimeError):
    pass


# ---------------------------------------------------------------- local helpers
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_source(cfg):
    src = cfg["frozen_config_from"]
    return paths.data_file(src, "tuning", "json")


def write_frozen_config(cfg):
    """Copy the configuration selected in Stage 2 into the Stage-3 data folder (provenance + input of stage3.py)."""
    src = frozen_source(cfg)
    if not os.path.exists(src):
        raise Stage3Error(f"{os.path.relpath(src, paths.ALGO_ROOT)} is missing: run {cfg['frozen_config_from']} first "
                          f"(run_all.py --only {cfg['frozen_config_from']})")
    tun = io.read_json(src)
    sel = tun.get("selected") or {}
    if not sel.get("config"):
        raise Stage3Error(f"{src}: no frozen configuration (Stage 2 did not finish its tuning phase)")
    doc = dict(schema_version="a2-frozen-config/1", source=os.path.relpath(src, paths.ALGO_ROOT).replace(os.sep, "/"),
               source_sha256=sha256_of(src), label=sel.get("label"), overrides=sel.get("overrides"), rule=sel.get("rule"),
               config={k: v for k, v in sel["config"].items() if not k.startswith("_")})
    io.atomic_json(paths.data_file(cfg["experiment_id"], "frozen_config", "json"), doc)
    return doc


def make_bundle(cfg, out_path):
    """tar.gz with POSIX member names pvrptw_research/... (independent of the local OS path separator)."""
    exp = cfg["experiment_id"]
    members = []
    for d in CODE_DIRS:
        root = os.path.join(paths.ALGO_ROOT, d)
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(x for x in dns if x not in SKIP_DIRS)
            for fn in sorted(fns):
                if fn.endswith(SKIP_SUFFIX):
                    continue
                full = os.path.join(dp, fn)
                members.append((full, "algo2_difopt/" + os.path.relpath(full, paths.ALGO_ROOT).replace(os.sep, "/")))
    for fn in CODE_FILES:
        members.append((os.path.join(paths.ALGO_ROOT, fn), "algo2_difopt/" + fn))
    for key in cfg["instances"]:
        p = paths.instance_file(key)
        if not os.path.exists(p):
            raise Stage3Error(f"benchmark instance {p} is missing (see benchmarks/README.md)")
        members.append((p, f"benchmarks/instances/cordeau2001_pvrptw/{key}.txt"))
    members.append((paths.REFERENCES_FILE, "benchmarks/references/pvrptw_references.json"))
    members.append((paths.DATASET_MANIFEST, "benchmarks/manifest.json"))
    fz = paths.data_file(exp, "frozen_config", "json")
    members.append((fz, f"algo2_difopt/data/{exp}/{exp}__frozen_config.json"))
    # the GPU machine must run exactly the configuration used here (comment/internal keys starting with '_' removed)
    cfg_arc = f"algo2_difopt/configs/{exp}.json"
    members = [m for m in members if m[1] != cfg_arc]
    cfg_bytes = (json.dumps(io.strip_comments({k: v for k, v in cfg.items() if not k.startswith("_")}), indent=1) + "\n").encode("utf-8")
    with tarfile.open(out_path, "w:gz", format=tarfile.PAX_FORMAT) as tar:
        def add(arc, data=None, full=None):
            ti = tarfile.TarInfo("pvrptw_research/" + arc) if data is not None else tar.gettarinfo(full, arcname="pvrptw_research/" + arc)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = "root"
            ti.mode = 0o644
            if data is not None:
                ti.size, ti.mtime = len(data), int(time.time())
                tar.addfile(ti, stdio.BytesIO(data))
            else:
                with open(full, "rb") as fh:
                    tar.addfile(ti, fh)
        for full, arc in members:
            add(arc, full=full)
        add(cfg_arc, data=cfg_bytes)
    return dict(path=out_path, files=len(members) + 1, bytes=os.path.getsize(out_path), sha256=sha256_of(out_path))



def safe_extract_results(tar_path, data_dir, exp):
    """Unpack the downloaded results: 'a2_stage3/...' -> data/a2_stage3/..., 'logs/...' -> data/a2_stage3/a2_stage3__remote_logs/.
    Rejects absolute paths, '..' components and links."""
    out_exp = os.path.join(data_dir, exp)
    n = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in tar.getmembers():
            name = m.name.replace("\\", "/").lstrip("./")
            parts = [p for p in name.split("/") if p not in ("", ".")]
            if not parts or name.startswith("/") or ".." in parts or m.issym() or m.islnk() or m.isdev():
                continue
            if parts[0] == exp:
                target = os.path.join(out_exp, *parts[1:]) if len(parts) > 1 else out_exp
            elif parts[0] == "logs":
                target = os.path.join(out_exp, f"{exp}__remote_logs", *parts[1:])
            else:
                continue
            if m.isdir():
                os.makedirs(target, exist_ok=True)
                continue
            if not m.isfile():
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            src = tar.extractfile(m)
            with open(target + ".part", "wb") as fh:
                shutil.copyfileobj(src, fh)
            os.replace(target + ".part", target)
            n += 1
    return n


# ---------------------------------------------------------------- workflow
class Stage3Remote:
    def __init__(self, cfg, client, host_factory, token=None):
        self.cfg, self.P, self.exp = cfg, cfg["platform"], cfg["experiment_id"]
        self.client, self.host_factory = client, host_factory
        self._token = token
        os.makedirs(paths.experiment_dir(self.exp), exist_ok=True)
        self.events = io.Events(self.f("remote_events", "jsonl"))
        self.state_path = self.f("remote_state", "json")
        self.state = io.read_json(self.state_path) if os.path.exists(self.state_path) else {}
        self.host = None
        rd = self.P["remote_dir"].rstrip("/")
        self.rd, self.proj = rd, posixpath.join(rd, "pvrptw_research")
        self.algo = posixpath.join(self.proj, "algo2_difopt")
        self.logs = posixpath.join(rd, "logs")
        self.py = posixpath.join(rd, "env", "bin", "python") if self.P["python_setup"] == "create" else self.P["python_executable"]

    def f(self, content, ext=None):
        return paths.data_file(self.exp, content, ext)

    def log(self, ev, echo=True, **kw):
        self.events.log(ev, **kw)
        if echo:
            short = {k: v for k, v in kw.items() if k not in ("tail",)}
            print(f"[stage3 {time.strftime('%H:%M:%S')}] {ev} {json.dumps(short, ensure_ascii=False, default=str)[:300]}", flush=True)

    def save_state(self, **kw):
        self.state.update(kw)
        self.state["updated_wall"] = time.time()
        io.atomic_json(self.state_path, self.state)

    # ---------------------------------------------- remote primitives
    def rq(self, s):
        return shlex.quote(s)

    def sha_cmd(self, remote_file):
        f = self.rq(remote_file)
        return f"(sha256sum {f} 2>/dev/null || shasum -a 256 {f}) | cut -d' ' -f1"

    def run(self, cmd, timeout_s=300.0, check=True):
        code, out, err = self.host.run(cmd, timeout_s=timeout_s)
        if check and code != 0:
            raise Stage3Error(f"remote command failed ({code}): {cmd[:120]} :: {(err or out).strip()[-600:]}")
        return code, out, err

    def start_job(self, name, command):
        job = posixpath.join(self.rd, "scripts", "job.sh")
        inner = f"bash {self.rq(job)} {self.rq(name)} {self.rq(self.logs)} {command}"
        launch = (f"mkdir -p {self.rq(self.logs)} && cd {self.rq(self.rd)} && "
                  f"if command -v setsid >/dev/null 2>&1; then S=setsid; else S=; fi; "
                  f"nohup $S {inner} > /dev/null 2>&1 < /dev/null & echo started")
        self.run(launch, timeout_s=60)
        self.log("job_started", name=name)

    def job_exit(self, name):
        code, out, _ = self.run(f"cat {self.rq(posixpath.join(self.logs, name + '.exit'))} 2>/dev/null || true", timeout_s=60, check=False)
        out = out.strip()
        return int(out) if out.lstrip("-").isdigit() else None

    def job_tail(self, name, n=40):
        _, out, _ = self.run(f"tail -n {n} {self.rq(posixpath.join(self.logs, name + '.log'))} 2>/dev/null || true", timeout_s=60, check=False)
        return out

    def job_running(self, name):
        """True if the job was started and its leader process is still alive."""
        pidf = self.rq(posixpath.join(self.logs, name + ".pid"))
        code, out, _ = self.run(f"P=$(cat {pidf} 2>/dev/null); [ -n \"$P\" ] && kill -0 $P 2>/dev/null && echo alive || true",
                                timeout_s=60, check=False)
        return out.strip() == "alive"

    def stop_job(self, name, grace_s=60):
        pidf = self.rq(posixpath.join(self.logs, name + ".pid"))
        if not self.job_running(name):
            self.log("job_not_running", name=name)
            return
        self.run(f"P=$(cat {pidf} 2>/dev/null); if [ -n \"$P\" ]; then kill -TERM -- -$P 2>/dev/null || pkill -TERM -P $P; kill -TERM $P 2>/dev/null; fi; true",
                 timeout_s=60, check=False)
        t_end = time.monotonic() + grace_s
        while time.monotonic() < t_end and self.job_exit(name) is None:
            time.sleep(5)
        if self.job_exit(name) is None:
            self.run(f"P=$(cat {pidf} 2>/dev/null); [ -n \"$P\" ] && (kill -KILL -- -$P 2>/dev/null || pkill -KILL -P $P; kill -KILL $P 2>/dev/null); true",
                     timeout_s=60, check=False)
        self.log("job_stopped", name=name)

    def wait_job(self, name, deadline_wall, poll_s, progress=None):
        while True:
            code = self.job_exit(name)
            if code is not None:
                return code
            if time.time() >= deadline_wall:
                return None
            if progress:
                progress()
            time.sleep(max(1.0, min(poll_s, deadline_wall - time.time())))

    # ---------------------------------------------- phases
    def preflight(self, fresh):
        st = self.state
        if st.get("instance_uuid") and not st.get("powered_off"):
            raise Stage3Error(f"an earlier Stage-3 instance ({st['instance_uuid']}) was not confirmed powered off: run "
                              f"`run_all.py --only a2_stage3 --recover` first (downloads its data and powers it off)")
        status_file = self.f("status", "json")
        if not fresh and os.path.exists(status_file) and io.read_json(status_file).get("final"):
            return "complete"
        if fresh:
            keep = {os.path.basename(self.f("remote_events", "jsonl"))}
            for name in os.listdir(paths.experiment_dir(self.exp)):
                if name in keep:
                    continue
                p = os.path.join(paths.experiment_dir(self.exp), name)
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
            self.state = {}
        return "go"

    def create_instance(self):
        P = self.P
        name = f"{P['instance_name_prefix']}-{time.strftime('%Y%m%d-%H%M%S')}"
        spec = dict(req_gpu_amount=P["req_gpu_amount"], expand_system_disk_by_gb=P["expand_system_disk_by_gb"],
                    gpu_spec_uuid=P["gpu_spec_uuid"], image_uuid=P["image_uuid"], cuda_v_from=P["cuda_v_from"], instance_name=name)
        if P.get("data_center_list"):
            spec["data_center_list"] = P["data_center_list"]
        self.save_state(instance_name=name, phase="creating", spec=spec, powered_off=False)
        self.log("create_request", spec=spec)
        try:
            uuid = self.client.create(spec)
        except ConnectionError as e:
            self.log("create_uncertain", error=str(e))
            time.sleep(20)
            found = self.client.find_by_name(name)
            if not found:
                raise Stage3Error(f"create: no response and no instance named {name} exists ({e})") from e
            uuid = found[0]["uuid"]
        created = time.time()
        cap = created + P["max_rental_hours"] * 3600
        self.save_state(instance_uuid=uuid, created_wall=created, cap_wall=cap, phase="created")
        self.log("instance_created", instance_uuid=uuid, name=name, cap_in_h=P["max_rental_hours"])
        return uuid

    def connect(self, uuid):
        P = self.P
        self.client.wait_status(uuid, lambda s: s == "running", P["boot_timeout_min"] * 60, P["status_poll_s"],
                                on_poll=lambda s: self.log("status", echo=False, status=s))
        snap = self.client.snapshot(uuid)
        self.save_state(phase="running", gpu=snap.get("snapshot_gpu_alias_name"), region=snap.get("region_sign"),
                        payg_price_raw=snap.get("payg_price"), origin_pay_price_raw=snap.get("origin_pay_price"))
        self.log("instance_running", gpu=snap.get("snapshot_gpu_alias_name"), region=snap.get("region_sign"),
                 payg_price_raw=snap.get("payg_price"), note="price unit is not documented by AutoDL")
        self.host = self.host_factory(snap)
        self.host.connect(timeout_s=P["ssh_timeout_min"] * 60)
        self.log("ssh_connected", target=self.host.describe())

    def upload(self, bundle):
        rb = posixpath.join(self.rd, "bundle.tar.gz")
        self.run(f"mkdir -p {self.rq(self.rd)}/scripts {self.rq(self.logs)}")
        t0 = time.monotonic()
        self.host.put(bundle["path"], rb)
        for fn in ("job.sh", "setup_env.sh", "watchdog.py"):
            self.host.put(os.path.join(REMOTE_SCRIPT_DIR, fn), posixpath.join(self.rd, "scripts", fn))
        _, out, _ = self.run(self.sha_cmd(rb))
        if out.strip() != bundle["sha256"]:
            raise Stage3Error("uploaded bundle checksum mismatch")
        self.run(f"rm -rf {self.rq(self.proj)} && tar xzf {self.rq(rb)} -C {self.rq(self.rd)}")
        self.log("bundle_uploaded", bytes=bundle["bytes"], files=bundle["files"], seconds=round(time.monotonic() - t0, 1))

    def arm_watchdog(self, uuid):
        if not self.P["remote_watchdog"] or not self._token:
            return
        secs = max(60.0, self.state["cap_wall"] - time.time())
        tok = posixpath.join(self.rd, ".autodl_token")
        wcfg = dict(api_host=self.P["api_host"], instance_uuid=uuid, seconds=secs, token_file=tok,
                    disarm_file=posixpath.join(self.rd, "watchdog.disarm"), poll_s=min(30.0, float(self.P["job_poll_s"])))
        with tempfile.TemporaryDirectory(prefix="a2s3_") as tmp:
            lt, lc = os.path.join(tmp, "t"), os.path.join(tmp, "w.json")
            with open(lt, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(self._token)
            with open(lc, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(wcfg, fh)
            self.run(f"umask 077 && rm -f {self.rq(wcfg['disarm_file'])} && touch {self.rq(tok)}")
            self.host.put(lt, tok)
            self.host.put(lc, posixpath.join(self.rd, "scripts", "watchdog.json"))
        self.run(f"chmod 600 {self.rq(tok)}")
        wd = self.rq(posixpath.join(self.rd, "scripts", "watchdog.py")) + " " + self.rq(posixpath.join(self.rd, "scripts", "watchdog.json"))
        self.start_job("watchdog", "bash -c " + self.rq(f'PY3=$(command -v python3 || echo /root/miniconda3/bin/python3); exec "$PY3" {wd}'))
        self.save_state(watchdog_armed_s=secs)

    def setup(self):
        P = self.P
        if P["python_setup"] != "create":
            self.log("setup_skipped", python=self.py)
            return
        args = [self.rd, P["python_version"], P.get("pip_index_url") or "-", P.get("torch_index_url") or "-",
                "1" if P.get("use_network_turbo") else "0", "1" if self.cfg["device"] == "cuda" else "0"]
        self.start_job("setup", "bash " + self.rq(posixpath.join(self.rd, "scripts", "setup_env.sh")) + " " + " ".join(self.rq(a) for a in args))
        code = self.wait_job("setup", time.time() + P["setup_timeout_min"] * 60, P["job_poll_s"])
        tail = self.job_tail("setup", 60)
        check = [ln for ln in tail.splitlines() if ln.startswith("CUDA_CHECK ")]
        if check:
            self.log("cuda_check", **json.loads(check[-1][len("CUDA_CHECK "):]))
        if code != 0:
            if code is None:
                self.stop_job("setup", grace_s=10)
            raise Stage3Error(f"environment setup {'timed out' if code is None else f'failed (exit {code})'}; last lines:\n{tail[-2000:]}")
        self.log("setup_done")

    def run_stage(self):
        P = self.P
        end = self.state["cap_wall"] - P["download_reserve_min"] * 60
        budget = min(self.cfg["stage_deadline_h"] * 3600, end - time.time() - 120)
        if budget < 300:
            raise Stage3Error(f"not enough time left before the rental cap ({budget:.0f} s)")
        cmd = (f"bash -c {self.rq(f'cd {shlex.quote(self.algo)} && PYTHONUNBUFFERED=1 {shlex.quote(self.py)} experiments/run_experiment.py {self.exp} --on-gpu-host --deadline-s {int(budget)}')}")
        self.save_state(phase="experiment", experiment_budget_s=int(budget))
        self.start_job("stage3", cmd)
        status_path = posixpath.join(self.algo, "data", self.exp, f"{self.exp}__status.json")
        last = {}

        def progress():
            _, out, _ = self.run(f"cat {self.rq(status_path)} 2>/dev/null || true", timeout_s=60, check=False)
            try:
                st = json.loads(out) if out.strip() else {}
            except ValueError:
                st = {}
            key = (st.get("trials_done"), tuple(st.get("instances_done") or []))
            if st and key != last.get("key"):
                last["key"] = key
                self.log("progress", trials_done=st.get("trials_done"), instances_done=st.get("instances_done"),
                         elapsed_s=round(st.get("elapsed_s") or 0))

        code = self.wait_job("stage3", end, P["job_poll_s"], progress)
        progress()
        if code is None:
            self.log("experiment_cap_reached", note="stopping the remote job; partial data is kept")
            self.stop_job("stage3", grace_s=120)
            code = self.job_exit("stage3")
            self.save_state(experiment_exit=code, experiment_stopped_at_cap=True)
            return False
        self.save_state(experiment_exit=code)
        if code != 0:
            raise Stage3Error(f"remote Stage 3 failed (exit {code}); last lines:\n{self.job_tail('stage3', 60)[-2000:]}")
        self.log("experiment_done")
        return True

    def download(self):
        """Pack remote data + logs, download, verify, unpack into data/a2_stage3/. Returns True if verified."""
        rt = posixpath.join(self.rd, "results.tar.gz")
        data = posixpath.join(self.algo, "data")
        self.run(f"mkdir -p {self.rq(posixpath.join(data, self.exp))} {self.rq(self.logs)} && "
                 f"tar czf {self.rq(rt)} -C {self.rq(data)} {self.rq(self.exp)} -C {self.rq(self.rd)} logs", timeout_s=900)
        _, out, _ = self.run(self.sha_cmd(rt))
        remote_sha = out.strip()
        local = self.f("remote_results", "tar.gz")
        t0 = time.monotonic()
        for attempt in range(3):
            try:
                self.host.get(rt, local + ".part")
                if sha256_of(local + ".part") == remote_sha:
                    break
                self.log("download_checksum_mismatch", attempt=attempt + 1)
            except Exception as e:  # noqa: BLE001
                self.log("download_retry", attempt=attempt + 1, error=f"{type(e).__name__}: {str(e)[:200]}")
                time.sleep(5)
        else:
            raise Stage3Error("results download failed 3 times (checksum or transport)")
        os.replace(local + ".part", local)
        n = safe_extract_results(local, paths.DATA_DIR, self.exp)
        self.save_state(downloaded=True, results_sha256=remote_sha, results_bytes=os.path.getsize(local))
        self.log("results_downloaded", files=n, bytes=os.path.getsize(local), seconds=round(time.monotonic() - t0, 1), sha256=remote_sha)
        return True

    def power_off(self, uuid):
        if self.host is not None:
            try:
                self.run(f"touch {self.rq(posixpath.join(self.rd, 'watchdog.disarm'))}; rm -f {self.rq(posixpath.join(self.rd, '.autodl_token'))}",
                         timeout_s=60, check=False)
                self.log("watchdog_disarmed_token_deleted")
            except Exception as e:  # noqa: BLE001
                self.log("watchdog_disarm_failed", error=str(e)[:200])
        self.client.power_off(uuid)
        self.log("power_off_requested", instance_uuid=uuid)
        try:
            st = self.client.wait_status(uuid, is_off, self.P["power_off_timeout_min"] * 60, self.P["status_poll_s"],
                                         on_poll=lambda s: self.log("status", echo=False, status=s))
            self.save_state(powered_off=True, final_status=st, phase="powered_off")
            self.log("powered_off", status=st)
        except TimeoutError as e:
            self.save_state(power_off_requested=True, final_status=str(e), phase="power_off_unconfirmed")
            self.log("power_off_unconfirmed", note="power_off was accepted but the status did not report off; check the AutoDL console",
                     error=str(e))

    def maybe_release(self, uuid, downloaded):
        if self.P["release_after_download"] and downloaded and self.state.get("powered_off"):
            self.client.release(uuid)
            self.save_state(released=True)
            self.log("released", instance_uuid=uuid)

    # ---------------------------------------------- entry points
    def execute(self, fresh=False):
        try:
            if self.preflight(fresh) == "complete":
                print("a2_stage3 is already complete (status final); use --fresh to rent a GPU and run it again", flush=True)
                self.events.close()
                return io.read_json(self.f("status", "json"))
            frozen = write_frozen_config(self.cfg)
            self.log("frozen_config", label=frozen["label"], source=frozen["source"])
        except BaseException:
            self.events.close()
            raise
        with tempfile.TemporaryDirectory(prefix="a2_stage3_bundle_") as tmp:
            try:
                bundle = make_bundle(self.cfg, os.path.join(tmp, "bundle.tar.gz"))
                self.log("bundle_built", files=bundle["files"], bytes=bundle["bytes"])
                uuid = self.create_instance()
            except BaseException:
                self.events.close()
                raise
            err, downloaded = None, False
            try:
                with keep_awake(lambda rec: self.log("keep_awake", echo=False, **rec)):
                    self.connect(uuid)
                    self.upload(bundle)
                    self.arm_watchdog(uuid)
                    self.setup()
                    self.run_stage()
            except BaseException as e:  # noqa: BLE001 - includes KeyboardInterrupt: cleanup below must run
                err = e
                self.log("error", error=f"{type(e).__name__}: {str(e)[:1500]}")
            finally:
                if self.host is not None:
                    try:
                        downloaded = self.download()
                    except BaseException as e:  # noqa: BLE001
                        self.log("download_failed", error=f"{type(e).__name__}: {str(e)[:500]}")
                        err = err or e
                try:
                    self.power_off(uuid)
                    self.maybe_release(uuid, downloaded)
                except BaseException as e:  # noqa: BLE001
                    self.log("power_off_failed", error=f"{type(e).__name__}: {str(e)[:500]}",
                             note="POWER THE INSTANCE OFF IN THE AUTODL CONSOLE; then run --recover")
                    err = err or e
                if self.host is not None:
                    self.host.close()
                self.events.close()
        if err is not None:
            raise Stage3Error(f"Stage 3 did not complete: {type(err).__name__}: {err}") from err
        st = io.read_json(self.f("status", "json"))
        print("stage 3 data in", os.path.relpath(paths.experiment_dir(self.exp), paths.ALGO_ROOT), "| final:", st.get("final"), flush=True)
        return st

    def recover(self, power_on=False):
        """Download the data of the recorded instance (stopping a still running job) and power it off."""
        try:
            uuid = self.state.get("instance_uuid")
            if not uuid:
                raise Stage3Error("no Stage-3 instance recorded in a2_stage3__remote_state.json")
            st = self.client.status(uuid)
            self.log("recover_status", instance_uuid=uuid, status=st)
            if st != "running":
                if is_off(st) and power_on:
                    self.client.power_on(uuid)
                    self.log("recover_power_on", instance_uuid=uuid)
                elif is_off(st):
                    self.save_state(powered_off=True, final_status=st)
                    msg = ("instance is off. Its data is kept for 60 days; to download it, run again with --recover --power-on "
                           "(powers on, downloads, powers off; billed while on)")
                    if self.state.get("downloaded"):
                        msg = "instance is off and its results were already downloaded; nothing to do"
                    print(msg, flush=True)
                    return self.state
                else:
                    raise Stage3Error(f"instance status {st!r}: neither running nor off; check the AutoDL console")
            downloaded = False
            try:
                self.connect(uuid)
                if self.job_running("stage3"):
                    self.log("recover_job_running", note="the remote Stage-3 job is still running; it is stopped to download its data")
                    self.stop_job("stage3", grace_s=120)
                downloaded = self.download()
            finally:
                self.power_off(uuid)
                self.maybe_release(uuid, downloaded)
                if self.host is not None:
                    self.host.close()
            return self.state
        finally:
            self.events.close()


def credentials():
    token = (os.environ.get("AUTODL_TOKEN") or "").strip()
    authorised = dotenv.truthy(os.environ.get("AUTODL_AUTHORISE_SPENDING"))
    return token, authorised


def ssh_factory(log):
    def make(snap):
        host, port, pw = snap.get("proxy_host"), snap.get("ssh_port"), snap.get("root_password")
        if not (host and port and pw):
            raise Stage3Error("snapshot has no SSH details (proxy_host / ssh_port / root_password)")
        return SSHHost(host, port, pw, user="root", log=log)
    return make


def plan(cfg):
    """Dry run: what would be sent (no network, nothing billable)."""
    calls = []
    c = DryRunClient(cfg["platform"]["api_host"], log=calls.append)
    P = cfg["platform"]
    c.create(dict(req_gpu_amount=P["req_gpu_amount"], expand_system_disk_by_gb=P["expand_system_disk_by_gb"], gpu_spec_uuid=P["gpu_spec_uuid"],
                  image_uuid=P["image_uuid"], cuda_v_from=P["cuda_v_from"], instance_name=P["instance_name_prefix"] + "-<timestamp>"))
    c.status("<uuid>"); c.snapshot("<uuid>"); c.power_off("<uuid>"); c.status("<uuid>")
    token, authorised = credentials()
    out = dict(experiment_id=cfg["experiment_id"], platform=P, api_calls=calls, frozen_config_present=os.path.exists(frozen_source(cfg)),
               token_present=bool(token), spending_authorised=authorised, instances=cfg["instances"],
               order=["create", "wait running", "ssh", "upload", "watchdog", "setup", "run", "download", "power_off"])
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def run(cfg, fresh=False, dry_run=False, recover=False, power_on=False):
    if dry_run:
        return plan(cfg)
    token, authorised = credentials()
    if not token:
        raise SystemExit("AUTODL_TOKEN is empty: put the AutoDL developer token into algo2_difopt/.env "
                         "(copy .env.example; AutoDL console -> 账号 -> 设置 -> 开发者Token)")
    if not authorised and (power_on or not recover):
        raise SystemExit("AUTODL_AUTHORISE_SPENDING is not 'yes' in algo2_difopt/.env: Stage 3 rents a billable GPU "
                         f"(at most {cfg['platform']['max_rental_hours']} h, configs/a2_stage3.json); set it to yes to allow this")
    client = AutoDLClient(token, cfg["platform"]["api_host"])
    wf = Stage3Remote(cfg, client, None, token=token)
    client.log = lambda rec: wf.events.log("api", **rec)
    wf.host_factory = ssh_factory(lambda rec: wf.events.log("ssh", **rec))
    try:
        return wf.recover(power_on=power_on) if recover else wf.execute(fresh=fresh)
    except (Stage3Error, AutoDLError) as e:
        raise SystemExit(str(e)) from e
