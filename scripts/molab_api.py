#!/usr/bin/env python3
"""Jembatan ke molab via marimo kernel execute API (execute-code.sh).
Dipakai ratchet_driver & evaluator GEPA: transfer file, jalankan perintah, poll."""
import base64
import re
import subprocess
import time

EXEC = "/home/z/my-project/skills/marimo-pair/skills/marimo-pair/scripts/execute-code.sh"
BASE = os.environ.get("MOLAB_URL", "https://sb-75dc6db45dfbe6d3.sb.molab.run").rstrip("/")
FILE = "/marimo/notebook.py"


def run_code(code: str, timeout: float = 300) -> str:
    """Eksekusi kode python di kernel molab, kembalikan stdout mentah."""
    p = subprocess.run(["bash", EXEC, "--url", BASE, "--file", FILE, "-c", code],
                       capture_output=True, timeout=timeout)
    return p.stdout.decode(errors="replace")


def put_text(remote_path: str, text: str, timeout: float = 300) -> bool:
    """Tulis file teks di molab via base64 (aman terhadap quoting)."""
    b = base64.b64encode(text.encode()).decode()
    out = run_code(
        "import base64\n"
        f"open({remote_path!r},'wb').write(base64.b64decode({b!r}))\n"
        "print('PUT_OK')", timeout=timeout)
    return "PUT_OK" in out


def remote_cmd(cmd: str, timeout: float = 300) -> str:
    """Jalankan bash command di molab, kembalikan stdout + RC."""
    code = ("import subprocess\n"
            f"r = subprocess.run(['bash','-c',{cmd!r}], capture_output=True, "
            f"text=True, timeout={int(timeout)})\n"
            "print(r.stdout)\n"
            "print('RC:'+str(r.returncode))")
    return run_code(code, timeout=timeout + 120)


def launch_training(tag: str, cfg_text: str) -> str:
    """Unggah config + luncurkan training detached. Return stdout (PID)."""
    assert put_text(f"/marimo/ratchet/{tag}.yaml", cfg_text)
    code = (
        "import subprocess\n"
        f"log = open('/marimo/ratchet/{tag}.log', 'w')\n"
        "cmd = ['/usr/local/bin/python3', '/marimo/train_sibi_v2.py', "
        f"'--config', '/marimo/ratchet/{tag}.yaml']\n"
        "p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, "
        "start_new_session=True, cwd='/marimo')\n"
        "print('LAUNCH_PID=' + str(p.pid))"
    )
    return run_code(code, timeout=120)


def poll_result(tag: str, timeout_s: float, interval: float = 45,
                grace_s: float = 180):
    """Poll log sampai POSE_MAP50 muncul / proses mati / timeout.
    Return (pose50, box50, tail_output)."""
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout_s:
        out = remote_cmd(
            f"grep -aE 'POSE_MAP50|BOX_MAP50|Traceback|Error|Killed|out of memory' "
            f"/marimo/ratchet/{tag}.log 2>/dev/null | tail -6; "
            f"echo ---; (pgrep -f train_sibi_v2 | head -2) 2>/dev/null || echo NO_PROCESS",
            timeout=60)
        last = out
        m = re.search(r"POSE_MAP50=([0-9.]+|NA)", out)
        if m:
            pose = None if m.group(1) == "NA" else float(m.group(1))
            mb = re.search(r"BOX_MAP50=([0-9.]+|NA)", out)
            box = None if (not mb or mb.group(1) == "NA") else float(mb.group(1))
            return pose, box, out
        if "NO_PROCESS" in out and (time.time() - t0) > grace_s:
            return None, None, out
        time.sleep(interval)
    return None, None, "TIMEOUT\n" + last
