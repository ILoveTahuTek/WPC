#!/usr/bin/env python3
"""Bootstrap sandbox molab BARU menjadi siap-ratchet.

Pemakaian:
  python3 bootstrap_molab.py <URL_MOLAB_BARU>

Tahapan (idempotent — aman diulang):
  0. probe healthz
  1. pip install ultralytics+torch (python sistem, detached)
  2. venv_conv: mediapipe + deps
  3. kagglehub: 2 dataset Kaggle (tanpa auth)
  4. Roboflow zip via app.roboflow.com + extract
  5. git clone WPC (skrip + config + weights handkp 50MB)
  6. konversi dataset v2 (12 worker, ~90 detik)
  7. smoke 1 epoch -> POSE_MAP50 -> READY utk ratchet
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

URL = None
TOKEN = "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"


def run_code(code, timeout=300):
    import subprocess
    p = subprocess.run(
        ["bash", "/home/z/my-project/skills/marimo-pair/skills/marimo-pair/scripts/execute-code.sh",
         "--url", URL, "--file", "/marimo/notebook.py", "-c", code],
        capture_output=True, timeout=timeout)
    return p.stdout.decode(errors="replace")


def remote_cmd(cmd, timeout=240):
    code = ("import subprocess\n"
            f"r = subprocess.run(['bash','-c',{cmd!r}], capture_output=True, "
            f"text=True, timeout={int(timeout)})\n"
            "print(r.stdout)\n"
            "print('RC:'+str(r.returncode))")
    return run_code(code, timeout=timeout + 120)


def wait_file_marker(path, marker, max_s=900, poll=25):
    t0 = time.time()
    while time.time() - t0 < max_s:
        out = remote_cmd(f"grep -a {marker!r} {path} 2>/dev/null | tail -2; "
                         f"echo ---; tail -c 300 {path} 2>/dev/null | tr '\\r' '\\n' | tail -3")
        if marker in out:
            return True, out
        time.sleep(poll)
    return False, out


def stage(name, fn):
    print(f"\n===== STAGE: {name} =====", flush=True)
    ok, info = fn()
    print(f"{'OK' if ok else 'FAIL'}: {str(info)[-400:]}", flush=True)
    if not ok:
        sys.exit(1)


def s0_probe():
    import subprocess
    p = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                        "--max-time", "20", URL + "/healthz"],
                       capture_output=True, text=True)
    return p.stdout == "200", f"healthz={p.stdout}"


def s1_install_ultralytics():
    code = (
        "import subprocess\n"
        "log = open('/marimo/boot_pip.log', 'w')\n"
        "p = subprocess.Popen(['/usr/local/bin/python3', '-m', 'pip', 'install', "
        "'ultralytics', 'kagglehub'], stdout=log, stderr=subprocess.STDOUT, "
        "start_new_session=True)\n"
        "print('PIP_PID=' + str(p.pid))")
    out = run_code(code, timeout=60)
    if "PIP_PID" not in out:
        return False, out[-300:]
    ok, tail = wait_file_marker("/marimo/boot_pip.log", "Successfully installed", max_s=720)
    if not ok:
        return False, tail[-300:]
    v = remote_cmd("/usr/local/bin/python3 -c \"import torch;print(torch.__version__, torch.cuda.is_available())\"")
    return ("True" in v), v[-200:]


def s2_venv_conv():
    out = remote_cmd(
        "python3 -m venv /marimo/venv_conv && "
        "/marimo/venv_conv/bin/pip install -q mediapipe opencv-python-headless pillow numpy pyyaml "
        "2>&1 | tail -2 && "
        "/marimo/venv_conv/bin/python -c \"import mediapipe, cv2, yaml; print('VENV_OK')\"",
        timeout=600)
    return ("VENV_OK" in out), out[-300:]


def s3_kagglehub():
    code = (
        "import subprocess\n"
        "log = open('/marimo/boot_kaggle.log', 'w')\n"
        "p = subprocess.Popen(['/usr/local/bin/python3', '-c', \""
        "import kagglehub\\n"
        "p1 = kagglehub.dataset_download('alfarizy29/combined-sibi-dataset')\\n"
        "p2 = kagglehub.dataset_download('mlanangafkaar/datasets-lemlitbang-sibi-alphabets')\\n"
        "print('KAGGLE_DONE', p1, p2)\"], stdout=log, stderr=subprocess.STDOUT, "
        "start_new_session=True)\n"
        "print('PID=' + str(p.pid))")
    out = run_code(code, timeout=60)
    if "PID=" not in out:
        return False, out[-300:]
    return wait_file_marker("/marimo/boot_kaggle.log", "KAGGLE_DONE", max_s=900, poll=30)


def s4_roboflow():
    out = remote_cmd(
        "cd /marimo && rm -rf roboflow.zip roboflow_extracted && "
        "curl -sL --max-time 300 -o roboflow.zip "
        "'https://app.roboflow.com/ds/q2ZqNwrvai?key=SP4bAgvhw3' "
        "-w 'HTTP:%{http_code} SIZE:%{size_download}\\n' && "
        "python3 -m zipfile -e roboflow.zip roboflow_extracted && "
        "echo RF_IMG=$(ls roboflow_extracted/train/images | wc -l)",
        timeout=360)
    return re.search(r"RF_IMG=\d{3,}", out) is not None, out[-200:]


def s5_clone_wpc():
    out = remote_cmd(
        f"cd /marimo && rm -rf WPC && git clone -q https://{TOKEN}@github.com/ILoveTahuTek/WPC.git "
        "&& cp WPC/weights/yolo26m_pose_handkp_best.pt /marimo/yolo26m_pose_handkp_best.pt "
        "&& md5sum /marimo/yolo26m_pose_handkp_best.pt && "
        "cp WPC/scripts/convert_sibi_v2.py WPC/scripts/train_sibi_v2.py /marimo/ && echo CLONE_OK",
        timeout=600)
    return ("CLONE_OK" in out and "8040c5ef369a2c3787cc34dc1b535fc5" in out), out[-200:]


def s6_convert():
    cmd = ("/marimo/venv_conv/bin/python /marimo/convert_sibi_v2.py "
           "--rf /marimo/roboflow_extracted "
           "--root combined=/home/marimo/.cache/kagglehub/datasets/alfarizy29/combined-sibi-dataset/versions/2 "
           "--root raw=/home/marimo/.cache/kagglehub/datasets/mlanangafkaar/datasets-lemlitbang-sibi-alphabets/versions/2/SIBI_datasets_LEMLITBANG_SIBI_R_90.10_RAW "
           "--root v02=/home/marimo/.cache/kagglehub/datasets/mlanangafkaar/datasets-lemlitbang-sibi-alphabets/versions/2/SIBI_datasets_LEMLITBANG_SIBI_R_90.10_V02 "
           "--out /marimo/sibi_v2_49cls --workers 12 --verify-flip "
           "--model-path /marimo/hand_landmarker.task")
    code = ("import subprocess\n"
            "log = open('/marimo/conv_boot.log', 'w')\n"
            f"p = subprocess.Popen({cmd!r}, stdout=log, stderr=subprocess.STDOUT, "
            "start_new_session=True, shell=True)\n"
            "print('PID=' + str(p.pid))")
    out = run_code(code, timeout=60)
    if "PID=" not in out:
        return False, out[-300:]
    ok, tail = wait_file_marker("/marimo/conv_boot.log", "SELESAI", max_s=600)
    if not ok:
        return False, tail[-400:]
    n = remote_cmd("ls /marimo/sibi_v2_49cls/images/train | wc -l")
    m = re.search(r"(\d{4,5})", n)
    return (m and int(m.group(1)) > 5000), f"train img: {m.group(1) if m else '?'}"


def s7_smoke():
    code = ("import subprocess\n"
            "cmd = ['/usr/local/bin/python3', '/marimo/train_sibi_v2.py', "
            "'--config', '/marimo/ratchet/boot_smoke.yaml']\n"
            "log = open('/marimo/ratchet/boot_smoke.log', 'w')\n"
            "p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, "
            "start_new_session=True, cwd='/marimo')\n"
            "print('SMOKE_PID=' + str(p.pid))")
    remote_cmd("mkdir -p /marimo/ratchet && printf 'name: boot_smoke\\nepochs: 1\\n"
               "imgsz: 640\\nbatch: 96\\npatience: 1\\ncache: ram\\nworkers: 8\\nseed: 42\\n'"
               " > /marimo/ratchet/boot_smoke.yaml")
    out = run_code(code, timeout=60)
    if "SMOKE_PID" not in out:
        return False, out[-300:]
    ok, tail = wait_file_marker("/marimo/ratchet/boot_smoke.log", "POSE_MAP50=", max_s=900)
    if not ok:
        return False, tail[-400:]
    m = re.search(r"POSE_MAP50=([0-9.]+|NA)", tail)
    return bool(m), tail[-200:]


def main():
    global URL
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    URL = sys.argv[1].rstrip('/')
    stages = [("0 probe", s0_probe), ("1 pip ultralytics+torch", s1_install_ultralytics),
              ("2 venv_conv mediapipe", s2_venv_conv), ("3 kagglehub 2 dataset", s3_kagglehub),
              ("4 roboflow", s4_roboflow), ("5 clone WPC + model", s5_clone_wpc),
              ("6 konversi dataset v2", s6_convert), ("7 smoke 1-epoch", s7_smoke)]
    for name, fn in stages:
        stage(name, fn)
    print("\n*** MOLAB SIAP RATCHET ***")
    print("Jalankan: MOLAB_URL=" + URL + " python3 ratchet_driver.py 9   (lanjut dari exp01)")


if __name__ == "__main__":
    main()
