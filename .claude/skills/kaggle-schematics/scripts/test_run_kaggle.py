"""Self-test load_spec dan csv_rows: python test_run_kaggle.py (tanpa jaringan, tanpa token)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_kaggle import csv_rows, load_spec  # noqa: E402

PROMPT = 'Clean flowchart on white background, two boxes labeled exactly "A" and "B".'


def spec_of(obj):
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8') as f:
        json.dump(obj, f)
    try:
        return load_spec(f.name)
    finally:
        os.remove(f.name)


def rejected(obj):
    try:
        spec_of(obj)
    except SystemExit as e:
        return e.code != 0
    return False


ok = spec_of({'width': 1280, 'jobs': [{'name': 'a', 'prompt': PROMPT}, {'name': 'b-2', 'prompt': PROMPT, 'seed': 7}]})
assert ok['jobs'][0] == {'name': 'a', 'prompt': PROMPT, 'width': 1280, 'height': 768, 'steps': 30, 'seed': 42}
assert ok['jobs'][1]['seed'] == 7 and ok['jobs'][1]['width'] == 1280, 'per-job seed menang, default global dipakai'
assert set(ok) == {'jobs'}, 'hanya field yang dikenal yang dikirim ke kernel'

assert rejected({'jobs': []}), 'jobs kosong'
assert rejected({'jobs': [{'name': 'a', 'prompt': PROMPT}] * 41}), 'lebih dari 40 job'
assert rejected({'jobs': [{'name': 'Bad Name', 'prompt': PROMPT}]}), 'nama berhuruf besar/spasi'
assert rejected({'jobs': [{'name': '../x', 'prompt': PROMPT}]}), 'nama berisi path'
assert rejected({'jobs': [{'name': 'a', 'prompt': PROMPT}, {'name': 'a', 'prompt': PROMPT}]}), 'nama ganda'
assert rejected({'jobs': [{'name': 'a', 'prompt': 'pendek'}]}), 'prompt terlalu pendek'
assert rejected({'jobs': [{'name': 'a', 'prompt': PROMPT, 'width': 1000}]}), 'lebar bukan kelipatan 16'
assert rejected({'jobs': [{'name': 'a', 'prompt': PROMPT, 'height': 4096}]}), 'tinggi di atas 2048'
assert rejected({'jobs': [{'name': 'a', 'prompt': PROMPT, 'steps': 0}]}), 'steps di bawah 1'
assert rejected({'jobs': [{'name': 'a', 'prompt': PROMPT, 'width': '1280'}]}), 'lebar berupa string'

# bentuk output `kaggle kernels list -v` CLI 2.2.5 (baris kosong di antara baris CSV); isi kolom diringkas
cli = 'ref,title,author,lastRunTime,totalVotes\n\nrezal69/drama3-env-probe,drama3-env-probe,X,2026-10-18,0\n\n'
assert csv_rows(cli) == ['rezal69/drama3-env-probe,drama3-env-probe,X,2026-10-18,0']
assert csv_rows('ref,title\n') == [], 'hanya header'
assert csv_rows('') == []

print('OK: load_spec + csv_rows')
