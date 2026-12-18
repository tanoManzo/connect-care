import os
import signal
import subprocess
import time
from pathlib import Path

import pytest


@pytest.mark.parametrize("subdomain", [None, "preferred-name"])
def test_tunnel_retries_and_passes_options(tmp_path, subdomain):
    log = tmp_path / "calls"
    npx = tmp_path / "npx"
    npx.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALL_LOG"\nexit 1\n')
    npx.chmod(0o755)
    sleep = tmp_path / "sleep"
    sleep.write_text("#!/bin/sh\nexec /bin/sleep 0.05\n")
    sleep.chmod(0o755)

    env = os.environ.copy()
    env.update(PATH=f"{tmp_path}:{env['PATH']}", CALL_LOG=str(log), GRADIO_SERVER_PORT="9876")
    env.pop("TUNNEL_SUBDOMAIN", None)
    if subdomain:
        env["TUNNEL_SUBDOMAIN"] = subdomain

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_public_tunnel.sh"
    process = subprocess.Popen(
        ["bash", str(script)], env=env, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 5
        calls = []
        while time.monotonic() < deadline:
            if log.exists():
                calls = log.read_text().splitlines()
                if len(calls) >= 2:
                    break
            time.sleep(0.05)
        expected = "--yes localtunnel@2.0.2 --port 9876 --local-host 127.0.0.1"
        if subdomain:
            expected += f" --subdomain {subdomain}"
        assert calls[:2] == [expected, expected]
    finally:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
