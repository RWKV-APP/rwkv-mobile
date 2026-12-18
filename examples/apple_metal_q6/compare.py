"""Check a complete paired bench log and report median throughput for each input."""
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def check(lines):
    samples = defaultdict(list)
    seen = {}
    active = False
    completed = 0
    parity = None
    for line in lines:
        items = line.split()
        if not items:
            continue
        kind = items[0]
        if kind in ('START', 'PARITY') and not active:
            if parity is None:
                parity = kind == 'PARITY'
            if parity != (kind == 'PARITY'):
                raise ValueError('use separate parity and timing logs')
            loaded = set()
        if kind == 'PARITY' and not active:
            mode, *lengths = map(int, items[1:])
            if (mode not in (0, 1) or len(lengths) != 64 or lengths != sorted(set(lengths))
                    or lengths[0] != 1 or lengths[-1] != 4096 or 2048 not in lengths):
                raise ValueError('invalid parity grid')
            steps = 3
            expected = {(mode, n, 0) for n in lengths}
            active = True
        elif kind == 'START' and not active:
            mode, rounds, steps = map(int, items[1:])
            if mode not in (0, 1, 2) or not (0 < rounds <= 100 and 0 < steps <= 1024):
                raise ValueError('invalid session parameters')
            active = True
            expected = {(arm, n, i) for arm in ([1, 0] if mode == 2 else [mode])
                        for n in (7, 16, 32, 64, 116, 512) for i in range(-1, rounds)}
        elif active and kind == 'LOAD' and len(items) == 4:
            arm, seconds, footprint = int(items[1]), float(items[2]), int(items[3])
            if (arm not in (0, 1) or arm in loaded or mode not in (arm, 2)
                    or not 0 < seconds < 300 or footprint <= 0):
                raise ValueError('invalid load')
            loaded.add(arm)
        elif active and kind == 'ROW' and len(items) == 12:
            arm, n, trial = map(int, items[1:4])
            key = arm, n, trial
            if arm not in loaded or key not in expected:
                raise ValueError(f'unexpected sample {key}')
            expected.remove(key)
            if not all(re.fullmatch('[0-9a-f]{64}', word) for word in items[8:11]):
                raise ValueError('invalid digest')
            ids = items[11].removesuffix(',').split(',')
            if any(not t.isdecimal() or not 0 <= int(t) < 65536 for t in ids):
                raise ValueError('invalid token ID')
            if len(ids) != (2 if trial == -1 else steps):
                raise ValueError(f'incomplete decode {key}')
            result = tuple(items[8:])
            if result != seen.setdefault((n, len(ids)), result):
                raise ValueError(f'logits, state, continuation or token mismatch {key}')
            if trial >= 0:
                pair = tuple(map(float, items[4:6]))
                if not all(math.isfinite(rate) and rate > 0 for rate in pair):
                    raise ValueError('invalid timing')
                samples[n, arm].append(pair)
        elif items == ['DONE'] and active and not expected:
            active = False
            completed += 1
        else:
            raise ValueError(f'unexpected or incomplete record {kind}')
    if active or not completed:
        raise ValueError('incomplete log')
    for n in sorted({key[0] for key in samples}):
        a, b = samples[n, 0], samples[n, 1]
        if not a or len(a) != len(b):
            raise ValueError(f'unpaired measurements for {n}')
        if parity:
            continue
        for i, label in enumerate(('prefill', 'decode')):
            x, y = (median(row[i] for row in group) for group in (a, b))
            yield f'{n:4} {label:7} MLX {x:8.2f} Metal {y:8.2f} {100*(y/x-1):+6.2f}% (n={len(a)})'

    if parity:
        yield f'{len(samples)//2} prefix lengths matched IDs, logits, recurrent state and continuation logits'


if __name__ == '__main__':
    print(*check(Path(sys.argv[1]).read_text().splitlines()), sep='\n')
