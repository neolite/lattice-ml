#!/usr/bin/env python3
"""
bench_quality_30.py — Deterministic 30-task quality & speed eval for lattice-ml
(10 Math + 10 unit-tested Python + 10 Reasoning/Factual/Russian) at temperature=0.

Usage:
    python3 scripts/bench_quality_30.py --url http://127.0.0.1:8089/v1/chat/completions --label "VQ4D-u8 + LoRA"
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

# 10 Math problems (exact numeric final answer)
MATH_TASKS = [
    ("m01", "Compute 37 * 24. Reply with the final integer only.", "888"),
    ("m02", "A store has 48 apples. It sells 19 and receives 35 more. How many apples does it have now? End with the final number.", "64"),
    ("m03", "A train travels at 75 km/h for 3 hours and then at 90 km/h for 2 hours. What is the total distance in km? End with the final number.", "405"),
    ("m04", "If 3x + 7 = 28, what is x? End with the final integer.", "7"),
    ("m05", "A rectangle has width 14 and height 9. What is its perimeter? End with the final number.", "46"),
    ("m06", "There are 5 boxes with 12 pencils each. You give away 17 pencils. How many pencils remain? End with the final number.", "43"),
    ("m07", "What is 15% of 240? End with the final number.", "36"),
    ("m08", "Alice is 28 years old and Bob is half her age. How old will Bob be in 9 years? End with the final number.", "23"),
    ("m09", "A baker makes 96 cookies and packs them equally into 8 boxes. How many cookies are in 3 boxes? End with the final number.", "36"),
    ("m10", "What is the sum of the first 10 positive integers (1 + 2 + ... + 10)? End with the final number.", "55"),
]

# 10 Python coding problems (real subprocess execution with unit tests)
CODE_TASKS = [
    ("c01", "Write a Python function `is_prime(n: int) -> bool` that returns True iff n is prime. Output only a ```python code block.",
     "assert not is_prime(0) and not is_prime(1) and is_prime(2) and is_prime(17) and not is_prime(18) and is_prime(97) and not is_prime(99)"),
    ("c02", "Write a Python function `fib(n: int) -> int` returning the n-th Fibonacci number with fib(0)=0, fib(1)=1. Output only a ```python code block.",
     "assert fib(0)==0 and fib(1)==1 and fib(2)==1 and fib(10)==55 and fib(15)==610"),
    ("c03", "Write a Python function `reverse_words(s: str) -> str` that reverses the order of whitespace-separated words (single space joined). Output only a ```python code block.",
     "assert reverse_words('hello world')=='world hello' and reverse_words('a  b   c')=='c b a'"),
    ("c04", "Write a Python function `two_sum(nums: list[int], target: int) -> tuple[int, int]` returning indices (i, j) with i < j and nums[i]+nums[j]==target. Output only a ```python code block.",
     "i,j = two_sum([2,7,11,15], 9); assert (i,j)==(0,1)\ni,j = two_sum([3,2,4], 6); assert (i,j)==(1,2)"),
    ("c05", "Write a Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric characters. Output only a ```python code block.",
     "assert is_palindrome('A man, a plan, a canal: Panama') and not is_palindrome('race a car') and is_palindrome('')"),
    ("c06", "Write a Python function `flatten(lst: list) -> list` that recursively flattens nested lists of ints. Output only a ```python code block.",
     "assert flatten([1,[2,[3,4]],5])==[1,2,3,4,5] and flatten([])==[]"),
    ("c07", "Write a Python function `gcd(a: int, b: int) -> int` computing the greatest common divisor (non-negative). Output only a ```python code block.",
     "assert gcd(48, 18)==6 and gcd(17, 13)==1 and gcd(0, 5)==5"),
    ("c08", "Write a Python function `dedup_preserve(items: list) -> list` removing duplicates while preserving first-seen order. Output only a ```python code block.",
     "assert dedup_preserve([3,1,2,1,3,4])==[3,1,2,4] and dedup_preserve([])==[]"),
    ("c09", "Write a Python function `binary_search(arr: list[int], x: int) -> int` returning index of x in sorted arr or -1 if missing. Output only a ```python code block.",
     "assert binary_search([1,3,5,7,9], 7)==3 and binary_search([1,3,5,7,9], 4)==-1 and binary_search([], 1)==-1"),
    ("c10", "Write a Python function `valid_parens(s: str) -> bool` checking balanced (), [], {}. Output only a ```python code block.",
     "assert valid_parens('({[]})') and not valid_parens('([)]') and valid_parens('') and not valid_parens('(')"),
]

# 10 Reasoning / Factual / Russian problems (case-insensitive substring match)
REASON_TASKS = [
    ("r01", "What is the capital of Japan? Answer in one word.", ["tokyo"]),
    ("r02", "Which planet is known as the Red Planet? Answer in one word.", ["mars"]),
    ("r03", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer Yes or No.", ["yes"]),
    ("r04", "Which is heavier: 1 kilogram of steel or 1 kilogram of feathers? Explain in 1 short sentence.", ["same", "equal", "neither", "both"]),
    ("r05", "What data structure operates in LIFO (Last-In, First-Out) order? Answer in 1-2 words.", ["stack"]),
    ("r06", "Назови столицу Франции одним словом.", ["париж"]),
    ("r07", "Какая планета Солнечной системы самая большая? Ответь одним словом.", ["юпитер"]),
    ("r08", "Сколько бит в одном байте? Ответь числом.", ["8"]),
    ("r09", "Какая сложность бинарного поиска в отсортированном массиве из n элементов? Ответь коротко.", ["log"]),
    ("r10", "В HTTP какой статус-код означает 'Not Found'? Ответь числом.", ["404"]),
]


def query_server(url: str, prompt: str, max_tokens: int) -> tuple[str, int, float]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps({
        "model": "Inkling-2-Mini-VQ4D-u8",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with opener.open(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        content = msg["reasoning_content"].strip()
    comp_toks = data.get("usage", {}).get("completion_tokens", 0)
    return content, comp_toks, dt


def check_math(answer: str, expected: str) -> bool:
    nums = re.findall(r"-?\d+(?:\.\d+)?", answer)
    if not nums:
        return False
    return nums[-1].rstrip("0").rstrip(".") == expected


def extract_python(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    # Fallback: take from first `def `
    idx = text.find("def ")
    return text[idx:] if idx >= 0 else text


def check_code(answer: str, test_code: str) -> bool:
    code = extract_python(answer) + "\n\n" + test_code + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        path = tf.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try:
            import os
            os.unlink(path)
        except OSError:
            pass


def check_reason(answer: str, keywords: list[str]) -> bool:
    low = answer.lower()
    return any(k in low for k in keywords)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089/v1/chat/completions")
    ap.add_argument("--label", default="model")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tot_toks = 0
    tot_time = 0.0
    results = {"label": args.label, "math": 0, "code": 0, "reason": 0, "details": []}

    print(f"=== Running 30-task quality eval: {args.label} ===", flush=True)
    for tid, prompt, exp in MATH_TASKS:
        ans, ntok, dt = query_server(args.url, prompt, args.max_tokens)
        ok = check_math(ans, exp)
        results["math"] += int(ok)
        tot_toks += ntok
        tot_time += dt
        results["details"].append({"id": tid, "ok": ok, "expected": exp, "answer": ans[:120]})
        print(f"  [{tid}] {'PASS' if ok else 'FAIL'} ({ntok}t/{dt:.2f}s) | {ans[:70]!r}", flush=True)

    for tid, prompt, tests in CODE_TASKS:
        ans, ntok, dt = query_server(args.url, prompt, args.max_tokens)
        ok = check_code(ans, tests)
        results["code"] += int(ok)
        tot_toks += ntok
        tot_time += dt
        results["details"].append({"id": tid, "ok": ok, "answer": ans[:160]})
        print(f"  [{tid}] {'PASS' if ok else 'FAIL'} ({ntok}t/{dt:.2f}s)", flush=True)

    for tid, prompt, kws in REASON_TASKS:
        ans, ntok, dt = query_server(args.url, prompt, args.max_tokens)
        ok = check_reason(ans, kws)
        results["reason"] += int(ok)
        tot_toks += ntok
        tot_time += dt
        results["details"].append({"id": tid, "ok": ok, "answer": ans[:120]})
        print(f"  [{tid}] {'PASS' if ok else 'FAIL'} ({ntok}t/{dt:.2f}s) | {ans[:70]!r}", flush=True)

    total = results["math"] + results["code"] + results["reason"]
    tps = tot_toks / max(tot_time, 1e-6)
    results["total"] = total
    results["tok_per_s"] = round(tps, 2)
    print(
        f"\nSUMMARY [{args.label}]: TOTAL={total}/30 "
        f"(Math={results['math']}/10, Code={results['code']}/10, Reason/RU={results['reason']}/10) "
        f"| E2E HTTP={tps:.2f} tok/s",
        flush=True,
    )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
