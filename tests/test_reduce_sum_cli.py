#!/usr/bin/env python3
"""The opt-in CLI provisions one worker team per chain and preserves CSV output."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

binary = str(Path(sys.argv[1]).resolve())
repo = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'data.json'
    n = 32768
    path.write_text(json.dumps(dict(N=n, P=3, active_slice=0, kind=1,
                                   chunk=0, start=1, end=n,
                                   x=[.1]*n, y=[.3]*n)))
    command = [binary, str(repo/'tests/fixtures/reduce_sum_parallel_probe.stan'),
               str(path), '--seed', '1', '--chains', '2', '--threads-per-chain', '4',
               '--warmup', '5', '--samples', '5', '--max-depth', '3']
    def run(threads):
        return subprocess.run(command + ['--num-threads', str(threads)],
                              capture_output=True, text=True, check=True, timeout=60)
    serial, parallel = run(1), run(2)
    assert serial.stdout == parallel.stdout, 'chain scheduling changed draws'
    one = subprocess.run(command + ['--num-threads', '2', '--threads-per-chain', '1'],
                         capture_output=True, text=True, check=True, timeout=60)
    assert 'on one thread' in one.stderr, 'the later --threads-per-chain wins'
    assert one.stdout == parallel.stdout, 'threads_per_chain changed draws'
    assert len(parallel.stdout.strip().splitlines()) == 11, 'missing header/draws'
    assert '1 retained reductions, 0 chunked row kernels; up to 8 active sampling threads' in parallel.stderr
    invalid = subprocess.run(command + ['--threads-per-chain', '-1'],
                             capture_output=True, text=True, timeout=60)
    assert invalid.returncode == 2 and 'must be positive' in invalid.stderr
    auto = subprocess.run(command + ['--num-threads', '2', '--threads-per-chain', '0'],
                          capture_output=True, text=True, check=True, timeout=60)
    assert auto.stdout == parallel.stdout, 'threads_per_chain auto changed draws'
    def single(n):
        path.write_text(json.dumps(dict(N=n, P=3, active_slice=0, kind=1,
                                       chunk=0, start=1, end=n,
                                       x=[.1]*n, y=[.3]*n)))
        return subprocess.run(
            [binary, str(repo/'tests/fixtures/reduce_sum_parallel_probe.stan'),
             str(path), '--warmup', '2', '--samples', '2', '--max-depth', '3'],
            capture_output=True, text=True, check=True, timeout=60).stderr
    # The hint needs twice the smallest chunk worth splitting off. With
    # elementwise ops kept canonical through High-IR and fused into the inlined
    # student_t loop, the estimated work stays below 9 chunks at N=32768 so
    # parfor_partition hits its 4096-element chunk-length floor (8 chunks),
    # while staying below the threshold at N=64.
    hint = single(n)
    assert ('reduce_sum over 32768 elements runs its 8 chunks on one thread'
            in hint), f'unexpected reduce_sum hint: {hint!r}'
    assert 'on one thread' not in single(64)
print('PASS: within-chain CLI teams, sampling, CSV, and validation')
