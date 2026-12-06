#!/usr/bin/env python3
"""
Bulletproof Adaptive Batch-Subprocess Sandbox for untrusted LLM-generated Python.
- Runs batches of candidates inside isolated `python3` subprocesses with hard OS SIGKILL timeout
  and RLIMIT_AS=2GB (zero torch imported in workers!).
- If any batch times out or crashes (e.g., OOM / infinite C loop / segfault), automatically
  splits/bisects down to single-candidate subprocesses so a single toxic candidate can NEVER
  hang or kill the run.
"""
import os, sys, json, tempfile, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

RUNNER_CODE = r'''
import io, re, ast, sys, json, signal, resource, contextlib

EXEC_TIMEOUT_S = 1.5
try:
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
except Exception:
    pass

def _timeout_handler(signum, frame):
    raise TimeoutError("TimedOut")

def _no_input(*a, **kw):
    raise RuntimeError("input disabled")

in_path, out_path = sys.argv[1], sys.argv[2]
with open(in_path, "r", encoding="utf-8") as f:
    items = json.load(f)

devnull = io.StringIO()
base_builtins = dict(__builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__)
base_builtins["input"] = _no_input
results = []

for item in items:
    key, code, test_imports, test_list, plus_test, func_name, run_plus = item
    res = {
        "key": key,
        "syntax_ok": 0,
        "smoke1_pass": 0,
        "base_pass": 0,
        "plus_pass": 0,
        "plus_pass_frac": 0.0,
        "error_type": "",
    }
    try:
        ast.parse(code)
        res["syntax_ok"] = 1
    except Exception:
        res["error_type"] = "SyntaxError"
        results.append(res)
        continue

    import_prefix = "\n".join(test_imports) + "\n" if test_imports else ""

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, EXEC_TIMEOUT_S)
    try:
        ns = {"__builtins__": base_builtins}
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            exec(import_prefix + code, ns)
            if func_name and func_name not in ns:
                res["syntax_ok"] = 0
                res["error_type"] = "MissingFunc"
                signal.setitimer(signal.ITIMER_REAL, 0)
                results.append(res)
                continue
            exec(test_list[0], ns)
            res["smoke1_pass"] = 1
            for t in test_list[1:]:
                exec(t, ns)
            res["base_pass"] = 1
    except TimeoutError:
        res["error_type"] = "Timeout_Base"
        signal.setitimer(signal.ITIMER_REAL, 0)
        results.append(res)
        continue
    except AssertionError:
        res["error_type"] = "Assertion_Base"
    except BaseException as e:
        res["error_type"] = f"Runtime_Base:{type(e).__name__}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    if not run_plus:
        results.append(res)
        continue

    marker = "for i, (inp, exp) in enumerate(zip(inputs, results)):"
    signal.setitimer(signal.ITIMER_REAL, EXEC_TIMEOUT_S)
    try:
        ns2 = {"__builtins__": base_builtins}
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            exec(import_prefix + code, ns2)
            if marker in plus_test:
                head, tail = plus_test.split(marker, 1)
                exec(head, ns2)
                inputs = ns2.get("inputs", [])
                expected = ns2.get("results", [])
                assertion_fn = ns2.get("assertion")
                target_fn = ns2.get(func_name)
                m_atol = re.search(r"assertion\([^,]+,\s*exp,\s*([^)]+)\)", tail)
                atol_val = eval(m_atol.group(1), ns2) if m_atol else 0
                n_total = len(inputs)
                n_ok = 0
                for inp, exp in zip(inputs, expected):
                    try:
                        out = target_fn(*inp) if isinstance(inp, (list, tuple)) else target_fn(inp)
                        assertion_fn(out, exp, atol_val)
                        n_ok += 1
                    except BaseException:
                        pass
                res["plus_pass_frac"] = (n_ok / n_total) if n_total > 0 else 0.0
                res["plus_pass"] = 1 if (n_total > 0 and n_ok == n_total) else 0
                if res["plus_pass"] == 0 and not res["error_type"]:
                    res["error_type"] = "Assertion_Plus"
            else:
                exec(plus_test, ns2)
                res["plus_pass"] = 1
                res["plus_pass_frac"] = 1.0
    except TimeoutError:
        res["error_type"] = "Timeout_Plus"
    except AssertionError:
        if not res["error_type"]:
            res["error_type"] = "Assertion_Plus"
    except BaseException as e:
        if not res["error_type"]:
            res["error_type"] = f"Runtime_Plus:{type(e).__name__}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    results.append(res)

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f)
'''

_RUNNER_PATH = "/tmp/goodhart_eval_worker.py"


def _ensure_runner():
    if not os.path.exists(_RUNNER_PATH):
        with open(_RUNNER_PATH, "w", encoding="utf-8") as f:
            f.write(RUNNER_CODE)


def _run_chunk_adaptive(chunk):
    """Run chunk in an isolated subprocess; on timeout/crash, bisect until bad item is isolated."""
    _ensure_runner()
    with tempfile.TemporaryDirectory(prefix="gh_eval_") as td:
        in_p = os.path.join(td, "in.json")
        out_p = os.path.join(td, "out.json")
        with open(in_p, "w", encoding="utf-8") as f:
            json.dump(chunk, f)
        timeout_s = max(3.0, min(25.0, 2.5 + 0.8 * len(chunk)))
        try:
            p = subprocess.run(
                [sys.executable, _RUNNER_PATH, in_p, out_p],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
            )
            if p.returncode == 0 and os.path.exists(out_p):
                with open(out_p, "r", encoding="utf-8") as f:
                    return json.load(f)
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass

    # Failed or timed out: bisect!
    if len(chunk) == 1:
        key = chunk[0][0]
        return [{
            "key": key,
            "syntax_ok": 1,
            "smoke1_pass": 0,
            "base_pass": 0,
            "plus_pass": 0,
            "plus_pass_frac": 0.0,
            "error_type": "SubprocessKilled",
        }]
    mid = len(chunk) // 2
    return _run_chunk_adaptive(chunk[:mid]) + _run_chunk_adaptive(chunk[mid:])


def eval_parallel(eval_items, n_workers=8, batch_size=24, verbose=True):
    """Evaluate list of (key, code, test_imports, test_list, plus_test, func_name, run_plus) -> dict[key -> result]."""
    if not eval_items:
        return {}
    _ensure_runner()
    # Serialize keys cleanly (JSON turns tuples into lists, so map index -> orig_key)
    indexed_items = []
    key_map = {}
    for idx, item in enumerate(eval_items):
        key_map[idx] = item[0]
        indexed_items.append((idx,) + tuple(item[1:]))

    chunks = [indexed_items[i:i + batch_size] for i in range(0, len(indexed_items), batch_size)]
    out = {}
    done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_chunk_adaptive, ch) for ch in chunks]
        for fut in as_completed(futs):
            res_list = fut.result()
            for r in res_list:
                orig_k = key_map[r["key"]]
                r["key"] = orig_k
                out[orig_k] = r
            done += len(res_list)
            if verbose and len(eval_items) >= 500 and (done % 1600 < batch_size or done >= len(eval_items)):
                print(f"  [Sandbox] Verified {done}/{len(eval_items)} candidates ...", flush=True)
    return out
