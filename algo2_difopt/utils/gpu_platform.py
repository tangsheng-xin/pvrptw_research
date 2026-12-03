"""Utility: connection to the GPU platform -- AutoDL "容器实例Pro" developer API client (stdlib only).

Documentation used (read 2026-12-03): https://www.autodl.com/docs/instance_pro_api/ (+ instance_pro_data, fs, ssh,
miniconda, network_turbo pages). Facts relied on:
  * host https://api.autodl.com, header "Authorization: <developer token>" (no "Bearer" prefix), JSON bodies;
  * every response is {"code", "data", "msg", "request_id"}; success <=> code == "Success";
  * POST /api/v1/dev/instance/pro/create    {data_center_list?, req_gpu_amount, expand_system_disk_by_gb,
                                             gpu_spec_uuid, image_uuid, cuda_v_from, instance_name?, start_command?}
                                             -> data = instance uuid ("pro-...")
  * GET  /api/v1/dev/instance/pro/snapshot  {instance_uuid} -> data with proxy_host, ssh_port, root_password,
                                             ssh_command, payg_price, origin_pay_price, ... (price unit not documented)
  * GET  /api/v1/dev/instance/pro/status    {instance_uuid} -> data = status string (only "running" is documented)
  * POST /api/v1/dev/instance/pro/list      {page_index, page_size} -> data.list[] with uuid, name, status, ...
  * POST /api/v1/dev/instance/pro/power_on  {instance_uuid, payload: "gpu"}
  * POST /api/v1/dev/instance/pro/power_off {instance_uuid}
  * POST /api/v1/dev/instance/pro/release   {instance_uuid}  (power off first, otherwise release may fail)
  * data on a Pro instance survives power off; an instance powered off for 60 consecutive days is released and its
    data erased. Whether files can be downloaded while powered off is NOT documented -> the workflow always
    downloads the results BEFORE calling power_off.
Not documented (handled conservatively): error codes, the full status list, price units, rate limits; the docs
show a JSON body on the GET endpoints, so the body is sent as documented and the same field is also put in the query
string.

Security: the token is only read from the environment (loaded from algo2_difopt/.env by run_all.py), sent only in
the Authorization header, and never logged; sensitive response fields are redacted in every log record.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

API_HOST = "https://api.autodl.com"
PRO = "/api/v1/dev/instance/pro/"
SENSITIVE = {"token", "authorization", "password", "root_password", "ssh_command", "ssh_password", "jupyter_token",
             "jupyter_domain", "service_6006_domain", "service_6008_domain"}
# Only "running" is documented; the off state is expected to be "shutdown" (as on ordinary AutoDL instances) but the
# check below also accepts a few obvious synonyms. Anything else is reported, never assumed to be off.
OFF_STATES = {"shutdown", "stopped", "power_off", "powered_off", "off"}


class AutoDLError(RuntimeError):
    def __init__(self, endpoint, code, msg, request_id=None, http_status=None):
        super().__init__(f"AutoDL {endpoint}: code={code!r} msg={msg!r} request_id={request_id!r} http={http_status}")
        self.endpoint, self.code, self.msg, self.request_id, self.http_status = endpoint, code, msg, request_id, http_status


def redact(obj, secrets=()):
    """Copy of obj with sensitive keys and any known secret value replaced by '<redacted>'."""
    if isinstance(obj, dict):
        return {k: ("<redacted>" if str(k).lower() in SENSITIVE else redact(v, secrets)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v, secrets) for v in obj]
    if isinstance(obj, str):
        for s in secrets:
            if s and s in obj:
                obj = obj.replace(s, "<redacted>")
    return obj


class AutoDLClient:
    """Real client. `log` receives one dict per request/response (already redacted)."""

    def __init__(self, token, api_host=API_HOST, log=None, timeout_s=30.0, transport_retries=4):
        if not token:
            raise ValueError("AutoDL developer token is empty (fill AUTODL_TOKEN in algo2_difopt/.env)")
        self._token = token
        self.api_host = api_host.rstrip("/")
        self.log = log or (lambda rec: None)
        self.timeout_s = timeout_s
        self.transport_retries = transport_retries

    # ---------------------------------------------------------------- transport
    def _request(self, method, endpoint, payload, *, retry_transport):
        url = self.api_host + PRO + endpoint
        if method == "GET" and payload:
            url += "?" + urllib.parse.urlencode(payload)
        body = json.dumps(payload or {}).encode("utf-8")
        headers = {"Authorization": self._token, "Content-Type": "application/json", "Accept": "application/json"}
        attempts = (self.transport_retries + 1) if retry_transport else 1
        last = None
        for attempt in range(attempts):
            req = urllib.request.Request(url, data=body, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    status, raw = r.status, r.read()
            except urllib.error.HTTPError as e:  # HTTP error with a body: report it, never retry blindly
                raw = e.read() if hasattr(e, "read") else b""
                status = e.code
                if 500 <= status < 600 and retry_transport and attempt + 1 < attempts:
                    last = e
                    self.log(dict(endpoint=endpoint, http_status=status, attempt=attempt, note="server error, retrying"))
                    time.sleep(min(30, 2 ** attempt))
                    continue
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = e
                self.log(dict(endpoint=endpoint, transport_error=redact(str(e), (self._token,)), attempt=attempt))
                if attempt + 1 < attempts:
                    time.sleep(min(30, 2 ** attempt))
                    continue
                raise ConnectionError(f"AutoDL {endpoint}: no response ({e})") from e
            try:
                out = json.loads(raw.decode("utf-8") or "{}")
            except ValueError:
                raise AutoDLError(endpoint, None, raw[:200].decode("utf-8", "replace"), http_status=status) from None
            self.log(dict(endpoint=endpoint, http_status=status, request=redact(payload or {}), response=redact(out, (self._token,))))
            if out.get("code") != "Success":
                raise AutoDLError(endpoint, out.get("code"), out.get("msg"), out.get("request_id"), status)
            return out.get("data")
        raise ConnectionError(f"AutoDL {endpoint}: no response ({last})")

    # ---------------------------------------------------------------- documented operations
    def create(self, spec: dict) -> str:
        """NOT retried on transport errors (a lost response may still have created a billable instance):
        the caller must reconcile with find_by_name() before trying again."""
        data = self._request("POST", "create", spec, retry_transport=False)
        if not isinstance(data, str) or not data:
            raise AutoDLError("create", "Success", f"unexpected data {data!r}")
        return data

    def snapshot(self, instance_uuid: str) -> dict:
        return self._request("GET", "snapshot", {"instance_uuid": instance_uuid}, retry_transport=True) or {}

    def status(self, instance_uuid: str) -> str:
        return str(self._request("GET", "status", {"instance_uuid": instance_uuid}, retry_transport=True))

    def list(self, page_index=1, page_size=50) -> dict:
        return self._request("POST", "list", {"page_index": page_index, "page_size": page_size}, retry_transport=True) or {}

    def power_on(self, instance_uuid: str, start_command=None):
        p = {"instance_uuid": instance_uuid, "payload": "gpu"}
        if start_command:
            p["start_command"] = start_command
        return self._request("POST", "power_on", p, retry_transport=False)

    def power_off(self, instance_uuid: str):
        return self._request("POST", "power_off", {"instance_uuid": instance_uuid}, retry_transport=True)

    def release(self, instance_uuid: str):
        return self._request("POST", "release", {"instance_uuid": instance_uuid}, retry_transport=False)

    # ---------------------------------------------------------------- helpers
    def find_by_name(self, name: str, max_pages=20) -> list:
        """Instances (list items) whose name equals `name` (used to reconcile an uncertain create)."""
        found, page = [], 1
        while page <= max_pages:
            d = self.list(page, 50)
            for it in d.get("list") or []:
                if it.get("name") == name:
                    found.append(it)
            if page >= int(d.get("max_page") or 1):
                break
            page += 1
        return found

    def wait_status(self, instance_uuid, accept, timeout_s, poll_s=10.0, on_poll=None):
        """Poll status until accept(status) is true; returns the last status (raises TimeoutError)."""
        t_end = time.monotonic() + timeout_s
        st = None
        while True:
            try:
                st = self.status(instance_uuid)
            except ConnectionError as e:
                st = f"<unreachable: {e}>"
            if on_poll:
                on_poll(st)
            if accept(st):
                return st
            if time.monotonic() >= t_end:
                raise TimeoutError(f"instance {instance_uuid}: status {st!r} after {timeout_s:.0f} s")
            time.sleep(poll_s)


class DryRunClient:
    """Same interface; records the requests that WOULD be sent and returns placeholders (no network access)."""

    def __init__(self, api_host=API_HOST, log=None):
        self.api_host = api_host.rstrip("/")
        self.log = log or (lambda rec: None)
        self.calls = []

    def _rec(self, method, endpoint, payload):
        rec = dict(dry_run=True, method=method, url=self.api_host + PRO + endpoint, payload=redact(payload),
                   headers={"Authorization": "<AUTODL_TOKEN from algo2_difopt/.env>", "Content-Type": "application/json"})
        self.calls.append(rec)
        self.log(rec)

    def create(self, spec):
        self._rec("POST", "create", spec)
        return "pro-dryrun0000"

    def snapshot(self, instance_uuid):
        self._rec("GET", "snapshot", {"instance_uuid": instance_uuid})
        return dict(proxy_host="<host>", ssh_port=0, root_password="<redacted>", payg_price=None)

    def status(self, instance_uuid):
        self._rec("GET", "status", {"instance_uuid": instance_uuid})
        return "running"

    def list(self, page_index=1, page_size=50):
        self._rec("POST", "list", {"page_index": page_index, "page_size": page_size})
        return dict(list=[], max_page=1)

    def power_on(self, instance_uuid, start_command=None):
        self._rec("POST", "power_on", {"instance_uuid": instance_uuid, "payload": "gpu"})

    def power_off(self, instance_uuid):
        self._rec("POST", "power_off", {"instance_uuid": instance_uuid})

    def release(self, instance_uuid):
        self._rec("POST", "release", {"instance_uuid": instance_uuid})

    def find_by_name(self, name, max_pages=20):
        self.list()
        return []


def is_off(status: str) -> bool:
    return (status or "").strip().lower() in OFF_STATES
