"""Kernel Kaggle (2x Tesla T4): generate gambar skema dengan Qwen-Image-2.1 NF4.

Satu pipeline NF4 (~11 GiB) per GPU; dua T4 tidak berbagi VRAM, jadi job dibagi
round-robin dan kedua GPU bekerja paralel. Jalur muat mengikuti notebook validasi
Qwen-Image-2.1 Jalur A (FP16 murni tidak muat: text encoder 17,5 GiB > 14,6 GiB).

run_kaggle.py mengganti marker JOBS di bawah dengan spesifikasi job (base64 JSON).
Output: /kaggle/working/schematics/<name>.png + manifest.json.
"""
import base64
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

SPEC = json.loads(base64.b64decode('__JOBS_B64__').decode())
MODEL_ID = 'Qwen/Qwen-Image-2.1'
OUT = '/kaggle/working/schematics'
os.makedirs(OUT, exist_ok=True)
MANIFEST = {'model': MODEL_ID, 'format': 'NF4 (TE + DiT), VAE FP16',
            'license': 'Qwen Research License (riset/evaluasi, bukan komersial)',
            'spec': SPEC, 'gpus': [], 'load': {}, 'jobs': [], 'status': 'RUNNING'}
_lock = threading.Lock()


def save_manifest():
    with _lock:
        json.dump(MANIFEST, open(f'{OUT}/manifest.json', 'w'), indent=1,
                  ensure_ascii=False)


def pip(*args):
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', *args],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise RuntimeError('pip gagal: ' + ' '.join(args))


import torch  # noqa: E402

if not torch.cuda.is_available():
    raise SystemExit('CUDA tidak tersedia: jalankan dengan accelerator NvidiaTeslaT4')
torch_ver = torch.__version__
MANIFEST['gpus'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print('GPU:', MANIFEST['gpus'], '| torch', torch_ver, flush=True)

# torch bawaan Kaggle dipin agar resolver pip tidak menggantinya;
# QwenImage21Pipeline baru ada di diffusers git main.
pip('transformers>=5.17', 'accelerate', 'bitsandbytes', 'hf_transfer', 'torchao',
    'torch==' + torch_ver.split('+')[0])
pip('git+https://github.com/huggingface/diffusers')
assert torch.__version__ == torch_ver, 'torch berubah setelah pip install'

from diffusers import BitsAndBytesConfig as DiffBnb  # noqa: E402
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel  # noqa: E402
from transformers import BitsAndBytesConfig as TfBnb  # noqa: E402
from transformers import Qwen3VLForConditionalGeneration  # noqa: E402

NF4 = dict(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
           bnb_4bit_quant_type='nf4')


def load_pipe(gpu):
    torch.cuda.set_device(gpu)
    t0 = time.perf_counter()
    te = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, subfolder='text_encoder', dtype=torch.float16,
        quantization_config=TfBnb(**NF4), device_map={'': gpu})
    dit = QwenImage21Transformer2DModel.from_pretrained(
        MODEL_ID, subfolder='transformer', dtype=torch.float16,
        quantization_config=DiffBnb(**NF4), device_map={'': gpu})
    pipe = QwenImage21Pipeline.from_pretrained(
        MODEL_ID, text_encoder=te, transformer=dit, dtype=torch.float16)
    pipe.vae.to(f'cuda:{gpu}')
    pipe.set_progress_bar_config(disable=True)
    MANIFEST['load'][f'cuda:{gpu}'] = round(time.perf_counter() - t0, 1)
    print(f'pipeline cuda:{gpu} siap ({MANIFEST["load"][f"cuda:{gpu}"]} s)', flush=True)
    return pipe


def generate(pipe, job):
    return pipe(prompt=job['prompt'], width=job['width'], height=job['height'],
                num_inference_steps=job['steps'],
                generator=torch.Generator('cpu').manual_seed(job['seed'])).images[0]


def run_jobs(gpu, pipe, jobs):
    torch.cuda.set_device(gpu)          # current device per-thread (bitsandbytes)
    for job in jobs:
        rec = {'name': job['name'], 'gpu': gpu, 'seed': job['seed'],
               'width': job['width'], 'height': job['height'], 'steps': job['steps']}
        torch.cuda.reset_peak_memory_stats(gpu)
        t0 = time.perf_counter()
        try:
            try:
                img = generate(pipe, job)
            except torch.cuda.OutOfMemoryError:
                # tiling VAE meninggalkan garis sambungan tile; dipakai hanya saat OOM
                torch.cuda.empty_cache()
                pipe.vae.enable_tiling()
                img = generate(pipe, job)
            rec['vae_tiling'] = bool(getattr(pipe.vae, 'use_tiling', False))
            img.convert('RGB').save(f'{OUT}/{job["name"]}.png')
            rec['status'] = 'OK'
            rec['file'] = f'{job["name"]}.png'
        except Exception as e:
            rec['status'] = 'OOM' if 'out of memory' in str(e).lower() else 'ERROR'
            rec['error'] = repr(e)[:400]
            traceback.print_exc()
            torch.cuda.empty_cache()
        rec['seconds'] = round(time.perf_counter() - t0, 1)
        rec['peak_vram_gib'] = round(torch.cuda.max_memory_allocated(gpu) / 2**30, 2)
        with _lock:
            MANIFEST['jobs'].append(rec)
        save_manifest()
        print(f'[cuda:{gpu}] {rec["name"]}: {rec["status"]} {rec["seconds"]} s', flush=True)


save_manifest()
n_gpu = min(torch.cuda.device_count(), len(SPEC['jobs']))
# muat berurutan: dua from_pretrained paralel berisiko melewati RAM host ~31 GiB
pipes = [load_pipe(g) for g in range(n_gpu)]
with ThreadPoolExecutor(n_gpu) as ex:
    for f in [ex.submit(run_jobs, g, pipes[g], SPEC['jobs'][g::n_gpu]) for g in range(n_gpu)]:
        f.result()
ok = sum(j['status'] == 'OK' for j in MANIFEST['jobs'])
MANIFEST['status'] = 'DONE' if ok == len(SPEC['jobs']) else f'PARTIAL {ok}/{len(SPEC["jobs"])}'
save_manifest()
print('SELESAI:', MANIFEST['status'], flush=True)
