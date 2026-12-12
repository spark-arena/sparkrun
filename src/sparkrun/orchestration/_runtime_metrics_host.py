"""Bounded host-side metrics acquisition; sent to the workload host as Python."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error


class ReadFailure(Exception):
    def __init__(self, state, code):
        self.state, self.code = state, code


def acquire(settings):
    deadline = time.monotonic() + settings["timeout"]

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Metrics deadline exceeded")
        return left

    def run(argv):
        return subprocess.run(argv, capture_output=True, text=True, timeout=remaining(), stdin=subprocess.DEVNULL)

    host, port = settings["bind_host"], settings["port"]
    if host in {"0.0.0.0", "::", "[::]", ""}:
        host = "::1" if ":" in host else "127.0.0.1"

    if settings["kind"] == "docker":
        endpoint = os.environ.get("DOCKER_HOST")
        if not endpoint:
            result = run(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"])
            if result.returncode:
                raise ReadFailure("unavailable", "docker_context_unavailable")
            endpoint = result.stdout.strip()
        if not endpoint.startswith("unix://"):
            raise ReadFailure("unsupported", "remote_docker_endpoint")

    def identity():
        nonlocal host, port
        if settings["kind"] == "docker":
            result = run(["docker", "inspect", settings["container"]])
            if result.returncode:
                if "No such" in result.stderr:
                    raise ReadFailure("stopped", "workload_stopped")
                raise ReadFailure("unavailable", "container_inspection_failed")
            row = json.loads(result.stdout)[0]
            if row.get("Config", {}).get("Labels", {}).get("sparkrun.distribution") != settings["owner"]:
                raise ReadFailure("unavailable", "workload_owner_changed")
            if not row["State"]["Running"]:
                raise ReadFailure("stopped", "workload_stopped")
            if row["HostConfig"].get("NetworkMode") != "host":
                bindings = row.get("NetworkSettings", {}).get("Ports", {}).get(str(settings["port"]) + "/tcp") or []
                if len(bindings) != 1 or bindings[0].get("HostIp") not in {"", "0.0.0.0", "127.0.0.1", "::", "::1"}:
                    raise ReadFailure("unsupported", "unreachable_container_endpoint")
                host, port = "127.0.0.1", int(bindings[0]["HostPort"])
            process = run(
                [
                    "docker",
                    "exec",
                    row["Id"],
                    "sh",
                    "-c",
                    "p=$(cat /tmp/sparkrun_serve.pid) || exit 3; "
                    'case "$p" in *[!0-9]*|"") exit 3;; esac; '
                    'printf "%s\\n" "$p"; cat "/proc/$p/stat"',
                ]
            )
            generation = None
            if process.returncode == 0:
                lines = process.stdout.splitlines()
                fields = lines[1].rsplit(") ", 1)[1].split()
                if fields[0] == "Z":
                    raise ReadFailure("stopped", "serving_process_stopped")
                generation = row["Id"] + ":" + lines[0] + ":" + fields[19]
            elif process.returncode != 3:
                raise ReadFailure("unavailable", "serving_identity_unavailable")
            return row["Id"], generation
        path = Path(os.path.expandvars(os.path.expanduser(settings["pid_file"])))
        try:
            owner = path.with_name(path.name + ".owner").read_text().strip()
            if owner != settings["owner"]:
                raise ReadFailure("unavailable", "workload_owner_changed")
            pid = int(path.read_text().strip())
            if pid <= 1:
                raise ValueError("Invalid pid")
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
            if fields[0] == "Z":
                raise ReadFailure("stopped", "serving_process_stopped")
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            return str(path), f"{boot}:{pid}:{fields[19]}"
        except FileNotFoundError:
            raise ReadFailure("stopped", "workload_stopped") from None

    before = identity()

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    address = "[" + host.strip("[]") + "]" if ":" in host else host
    url = f"http://{address}:{port}{settings['path']}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    text_format = settings.get("format", "json") == "prometheus"
    accept = "text/plain; version=0.0.4" if text_format else "application/json"
    try:
        response = opener.open(urllib.request.Request(url, headers={"Accept": accept}), timeout=remaining())
    except urllib.error.HTTPError as error:
        # The server answered and has no such endpoint: retrying every interval
        # cannot help (e.g. SGLang without --enable-metrics).
        if error.code == 404:
            raise ReadFailure("unsupported", "metrics_endpoint_not_found") from None
        # The reader sends no credentials; an API key protecting the endpoint
        # (llama.cpp guards /metrics with --api-key) will not go away either.
        if error.code in (401, 403):
            raise ReadFailure("unsupported", "metrics_auth_required") from None
        raise
    with response:
        raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ReadFailure("invalid", "metrics_response_too_large")

        if text_format:
            # Parsed on the control machine; only the bytes travel back.
            payload = raw.decode("utf-8")
        else:

            def reject_constant(value):
                raise ValueError("Non-finite JSON constant")

            payload = json.loads(raw, parse_constant=reject_constant)
    if identity() != before:
        raise ReadFailure("unavailable", "serving_identity_changed")
    remaining()
    return {"payload": payload, "source_id": before[0], "generation": before[1], "observed_at": time.time()}


def main():
    if sys.platform != "linux":
        print(json.dumps({"error": {"state": "unsupported", "code": "linux_host_reader_required"}}))
        return

    def expired(signum, frame):
        raise TimeoutError("Metrics deadline exceeded")

    try:
        settings = json.loads(sys.argv[1])
        signal.signal(signal.SIGALRM, expired)
        # Bound the remote helper even if the controller disconnects or a body trickles forever.
        signal.setitimer(signal.ITIMER_REAL, settings["timeout"])
        result = acquire(settings)
    except ReadFailure as error:
        result = {"error": {"state": error.state, "code": error.code}}
    except (ValueError, KeyError, IndexError):
        result = {"error": {"state": "invalid", "code": "invalid_metrics_response"}}
    except urllib.error.HTTPError as error:
        result = {"error": {"state": "unavailable", "code": "metrics_http_" + str(error.code)}}
    except (OSError, subprocess.SubprocessError):
        result = {"error": {"state": "unavailable", "code": "metrics_transport_failed"}}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
