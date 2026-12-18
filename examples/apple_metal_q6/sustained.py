"""Validate Apple engine traces and separate throughput, thermal drift and host cost."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median


def need(test, why):
    if not test:
        raise ValueError(why)


def summarize(lines):
    runs, scores, sequences, raw = [], {}, {}, []
    active = None
    last_end = 0
    for no, line in enumerate(lines, 1):
        fields = line.split()
        loc = f"line {no}"
        need(fields and fields[0] != "ERROR", f"{loc}: {line}")
        expected_fields = {"BEGIN": 6, "OPEN": 5, "SEG": 15, "PPHASH": 5, "OUTPUT": 6, "CLOSE": 3}
        need(len(fields) == expected_fields.get(fields[0]), loc)
        kind, run = fields[0], int(fields[1])
        if kind == "BEGIN":
            need(active is None and run == len(runs), loc)
            idx, mode, passes, steps = map(int, fields[1:5])
            need(0 <= mode <= 1 and 0 < passes <= 8 and 0 < steps <= 1024, loc)
            begin = float(fields[5])
            need(math.isfinite(begin) and begin > last_end, loc)
            active = {"id": idx, "mode": mode, "begin": begin, "break_s": begin-last_end if runs else None}
            segments, digests, completions = {}, set(), set()
            last_elapsed = 0
            continue
        need(active is not None and run == active["id"], loc)
        if kind == "OPEN":
            need(int(fields[2]) == mode and "load_s" not in active, loc)
            active["load_s"] = float(fields[3])
            need(0 < active["load_s"] < 300 and 0 < int(fields[4]) < 131072, loc)
            active["open_mib"] = int(fields[4])
            continue
        need("load_s" in active, loc)
        if kind == "SEG":
            need(len(fields) == 15 and int(fields[2]) == mode, loc)
            trial, phase, count, offset = int(fields[3]), fields[4], int(fields[5]), int(fields[6])
            elapsed, duration, gpu, encode, submit, cpu, mib, thermal = map(float, fields[7:])
            need(all(math.isfinite(x) and x >= 0 for x in (gpu, encode, submit, cpu, thermal)), loc)
            need(last_elapsed < elapsed < 7200 and 0 < mib < 131072, loc)
            need(0 < duration <= elapsed - last_elapsed + 1e-4 and gpu <= duration + 1e-4, loc)
            need(thermal in (0, 1, 2, 3), loc)
            need(mode != 0 or gpu == encode == submit == 0, loc)
            need(phase in ("dc", "pp") and -1 <= trial < passes and 0 < count <= 512, loc)
            last_elapsed = elapsed
            need(trial not in completions, loc)
            key = (trial, phase, offset)
            need(key not in segments, loc)
            segments[key] = (count, duration, gpu, encode, submit, cpu, mib, thermal)
            raw.append([idx, mode, trial, phase, offset, count, elapsed, duration, gpu, encode, submit, cpu, mib, thermal])
        elif kind in ("PPHASH", "OUTPUT"):
            trial = int(fields[2])
            n = steps if trial >= 0 else 8
            need(-1 <= trial < passes, loc)
            if kind == "PPHASH":
                size = int(fields[3])
                need(len(fields) == 5 and (trial, size) not in digests, loc)
                need(re.fullmatch("[0-9a-f]{64}", fields[4]), loc)
                need(scores.setdefault(size, fields[4]) == fields[4], f"{loc}: mismatched prefill logits")
                key = next(reversed(segments), None)
                need(key is not None and key[:2] == (trial, "pp") and segments[key][0] == size, loc)
                digests.add((trial, size))
            else:
                need(len(fields) == 6 and trial not in completions, loc)
                need(all(re.fullmatch("[0-9a-f]{64}", h) for h in fields[3:5]), loc)
                ids = list(map(int, fields[5].rstrip(",").split(",")))
                need(len(ids) == n and all(0 <= i < 65536 for i in ids), loc)
                need(sequences.setdefault(n, fields[3:]) == fields[3:], f"{loc}: mismatched token, logits or state")
                need(next(reversed(segments), None) == (trial, "dc", ((n-1)//32)*32), loc)
                completions.add(trial)
        elif kind == "CLOSE":
            last_end = float(fields[2])
            need(begin < last_end < begin + 7200, loc)
            need(last_end - begin + 1e-3 >= active["load_s"] + last_elapsed, loc)
            active["end"] = last_end
            lanes = []
            expected = {}
            for trial in range(-1, passes):
                need(trial in completions, loc)
                for j in range(4):
                    size = 116 if j == 3 else (32, 64, 512)[(j+trial+1) % 3]
                    expected[trial, "pp", j] = size
                    need((trial, size) in digests, loc)
                n = steps if trial >= 0 else 8
                for k in range(0, n, 32):
                    expected[trial, "dc", k] = min(32, n-k)
            need(list(segments) == list(expected), f"{loc}: missing or reordered segments")
            need(all(segments[k][0] == n for k, n in expected.items()), loc)
            need(len(digests) == 4 * (passes+1), loc)
            def stats(group):
                total, wall, gpu, encode, submit, cpu = (sum(s[i] for s in group) for i in range(6))
                return dict(tokens=total, seconds=wall, rate=total/wall, gpu_ms=gpu*1000/total if gpu else None,
                            encode_ms=encode*1000/total if encode else None, submit_ms=submit*1000/total,
                            cpu_ms=cpu*1000/total, sample_mib=median(s[6] for s in group),
                            max_thermal=max(s[7] for s in group))
            def dc(t):
                return [v for (p, ph, off), v in sorted(segments.items()) if p == t and ph == "dc"]
            for t in range(passes):
                d = dc(t)
                lanes.append(dict(decode=stats(d), first=stats(d[:3]), last=stats(d[-3:]),
                                  pp={size: stats([v for (p, ph, _), v in segments.items()
                                                  if p == t and ph == "pp" and v[0] == size])
                                      for size in [32,64,116,512]}))
            active["passes"] = lanes
            active["decode"] = stats(sum((dc(t) for t in range(passes)), []))
            active["prefill"] = stats([s for (t, ph, _), s in segments.items() if t >= 0 and ph=="pp"])
            runs.append(active)
            active = None
        else:
            raise ValueError(loc)
    need(runs and active is None, "partial run")
    need(len({(len(r["passes"]), r["decode"]["tokens"]) for r in runs})==1, "different workload")
    return dict(runs=runs, prefill_hashes=scores, outputs=sequences, segments=raw)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("log", type=Path)
    cli.add_argument("summary", type=Path)
    cli.add_argument("--order", default="0110")
    args = cli.parse_args()
    result = summarize(args.log.read_text().splitlines())
    need("".join(str(r["mode"]) for r in result["runs"]) == args.order, "unexpected or incomplete order")
    for r in result["runs"]:
        a, b = r["passes"][0]["first"], r["passes"][-1]["last"]
        print(r["id"], r["mode"], *[round(s["rate"], 2) for s in
              [a,b,r["decode"],r["prefill"]]], "gpu ms", a["gpu_ms"], b["gpu_ms"])
    args.summary.write_text(json.dumps(result, indent=1, allow_nan=False))

