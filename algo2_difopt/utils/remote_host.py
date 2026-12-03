"""Utility: command execution and file transfer on the rented GPU machine.

SSHHost  -- the real connection: SSH + SFTP with paramiko (pure Python, works on Windows without an ssh/scp binary
            and with password login, which is what the AutoDL API returns: proxy_host, ssh_port, root_password).
            Host keys of the freshly created instance cannot be known in advance, so they are accepted on first
            use (paramiko AutoAddPolicy) for this one connection only; nothing is written to known_hosts.
LocalHost -- the same interface on the local machine (bash + file copies); used only by the tests to exercise the
            whole Stage-3 workflow without a cloud account.

Remote paths are always POSIX paths (the GPU machine runs Linux), independent of the local operating system.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time


class RemoteError(RuntimeError):
    pass


class SSHHost:
    def __init__(self, host, port, password, user="root", log=None):
        self.host, self.port, self.user = host, int(port), user
        self._password = password
        self.log = log or (lambda rec: None)
        self.client = None
        self._sftp = None

    def describe(self):
        return f"{self.user}@{self.host}:{self.port}"

    def connect(self, timeout_s=600.0, retry_s=10.0):
        try:
            import paramiko  # noqa: F401
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise RemoteError("paramiko is required for Stage 3 (pip install -r requirements.txt)") from e
        t_end = time.monotonic() + timeout_s
        attempt = 0
        while True:
            attempt += 1
            try:
                self._connect_once()
                self.log(dict(ssh="connected", target=self.describe(), attempt=attempt))
                return self
            except Exception as e:  # noqa: BLE001 - sshd may not be up yet right after boot
                self.log(dict(ssh="connect_failed", target=self.describe(), attempt=attempt, error=type(e).__name__ + ": " + str(e)[:200]))
                self.close()
                if time.monotonic() + retry_s > t_end:
                    raise RemoteError(f"SSH to {self.describe()} failed for {timeout_s:.0f} s: {e}") from e
                time.sleep(retry_s)

    def _connect_once(self):
        import paramiko
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        c.connect(self.host, port=self.port, username=self.user, password=self._password, timeout=30, banner_timeout=60,
                  auth_timeout=60, look_for_keys=False, allow_agent=False)
        c.get_transport().set_keepalive(30)
        self.client = c

    def _alive(self):
        t = self.client.get_transport() if self.client else None
        return bool(t and t.is_active())

    def _ensure(self):
        if not self._alive():
            self.close()
            self.connect(timeout_s=300.0)

    def run(self, cmd, timeout_s=300.0, check=False):
        """Run a shell command; returns (exit_code, stdout, stderr). Reconnects once if the connection dropped."""
        for attempt in (1, 2):
            try:
                self._ensure()
                stdin, stdout, stderr = self.client.exec_command(cmd, timeout=timeout_s)
                stdin.close()
                out = stdout.read().decode("utf-8", "replace")
                err = stderr.read().decode("utf-8", "replace")
                code = stdout.channel.recv_exit_status()
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    raise RemoteError(f"remote command failed: {type(e).__name__}: {e}") from e
                self.log(dict(ssh="command_retry", error=type(e).__name__ + ": " + str(e)[:200]))
                self.close()
        if check and code != 0:
            raise RemoteError(f"remote command exited with {code}: {err.strip()[-500:]}")
        return code, out, err

    def sftp(self):
        self._ensure()
        if self._sftp is None:
            self._sftp = self.client.open_sftp()
        return self._sftp

    def put(self, local_path, remote_path):
        self.sftp().put(local_path, remote_path)

    def get(self, remote_path, local_path):
        self.sftp().get(remote_path, local_path)

    def close(self):
        for obj in (self._sftp, self.client):
            try:
                if obj is not None:
                    obj.close()
            except Exception:  # noqa: BLE001
                pass
        self._sftp, self.client = None, None


class LocalHost:
    """Test double: 'remote' commands run locally with bash; transfers are file copies."""

    def __init__(self, log=None):
        self.log = log or (lambda rec: None)
        self.commands = []

    def describe(self):
        return "localhost (test)"

    def connect(self, timeout_s=0.0, retry_s=0.0):
        return self

    def run(self, cmd, timeout_s=300.0, check=False):
        self.commands.append(cmd)
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout_s)
        if check and p.returncode != 0:
            raise RemoteError(f"command exited with {p.returncode}: {p.stderr[-500:]}")
        return p.returncode, p.stdout, p.stderr

    def put(self, local_path, remote_path):
        os.makedirs(os.path.dirname(remote_path), exist_ok=True)
        shutil.copyfile(local_path, remote_path)

    def get(self, remote_path, local_path):
        shutil.copyfile(remote_path, local_path)

    def close(self):
        pass
