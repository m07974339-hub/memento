#!/usr/bin/env python3
"""Cached, concurrent single-GPT judge for the memory-drift analyses.

Uses the existing Azure GPT-4o judge (judge/gpt_extra_managers.GPT4oManager),
which auto-loads judge/.env. Every call is disk-cached keyed by a hash of the
(system_prompt, user_prompt) so partial progress is never lost and reruns cost $0.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
# The judge harness has been moved between judge/ and judge/ by a
# concurrent process; accept whichever currently exists.
JUDGE_DIR = next(
    (PROJECT / d for d in ("judge", "judge") if (PROJECT / d / "gpt_extra_managers.py").exists()),
    PROJECT / "judge",
)
for p in (str(PROJECT), str(JUDGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# GPT4oManager constructs LLMClient which reads .env from cwd; ensure the judge .env
# is discoverable regardless of where this is launched from by loading it explicitly.
def _preload_env(env_path: Path):
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_preload_env(JUDGE_DIR / ".env")
from gpt_extra_managers import GPT4oManager  # noqa: E402

_CACHE_LOCK = threading.Lock()


def _strip_fences(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    return t.strip()


def parse_json(text: str):
    """Best-effort JSON extraction from a judge response."""
    t = _strip_fences(text)
    try:
        return json.loads(t)
    except Exception:
        pass
    # find first {...} or [...] span
    for open_c, close_c in (("{", "}"), ("[", "]")):
        s = t.find(open_c)
        e = t.rfind(close_c)
        if s != -1 and e > s:
            try:
                return json.loads(t[s:e + 1])
            except Exception:
                continue
    return None


class Judge:
    def __init__(self, cache_dir: Path, system_prompt: str = "You are a meticulous, strict evaluator. Output ONLY valid JSON.", max_workers: int = 12):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.system_prompt = system_prompt
        self.max_workers = max_workers
        self._mgr = GPT4oManager(system_prompt=system_prompt)

    def _cache_path(self, key: str) -> Path:
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{h}.json"

    def call_json(self, user_prompt: str, retries: int = 3):
        """Return parsed JSON (dict/list) or None. Cached by prompt hash."""
        key = self.system_prompt + "\x00" + user_prompt
        cp = self._cache_path(key)
        if cp.exists():
            try:
                return json.load(open(cp))["parsed"]
            except Exception:
                pass
        parsed = None
        raw = None
        for _ in range(retries):
            out = self._mgr.call(
                messages=[{"role": "user", "content": user_prompt}],
                system_prompt=self.system_prompt, thinking=False, timeout=120,
            )
            raw = out["message"] if isinstance(out, dict) else out
            parsed = parse_json(raw)
            if parsed is not None:
                break
        with _CACHE_LOCK:
            json.dump({"parsed": parsed, "raw": raw}, open(cp, "w"))
        return parsed

    def map(self, prompts: list[str], desc: str = ""):
        """Judge many prompts concurrently; returns list aligned to input order."""
        results = [None] * len(prompts)
        done = [0]

        def _one(i):
            results[i] = self.call_json(prompts[i])
            with _CACHE_LOCK:
                done[0] += 1
                if done[0] % 20 == 0 or done[0] == len(prompts):
                    print(f"  [{desc}] {done[0]}/{len(prompts)}", flush=True)

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = [ex.submit(_one, i) for i in range(len(prompts))]
            for _ in as_completed(futs):
                pass
        return results
