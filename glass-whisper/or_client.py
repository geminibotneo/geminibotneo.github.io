"""
Project Glass-Whisper — Cached OpenRouter Client with Live Cost Accounting
"""
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_DIR = Path("/home/deck/geminiAgent/agent-home/projects/glass-whisper")
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DB = DATA_DIR / "cache.sqlite"

# Model registry (verified via live smoke test 2026-12-07)
MODELS: Dict[str, Dict[str, Any]] = {
    "claude": {
        "id": "anthropic/claude-haiku-5.5",
        "label": "Claude Haiku 5.5",
        "org": "Anthropic",
        "tier": "fast",
        "reasoning": {"effort": "none"},
    },
    "gpt": {
        "id": "openai/gpt-5.6-luna",
        "label": "GPT-5.6 Luna",
        "org": "OpenAI",
        "tier": "fast",
        "reasoning": {"effort": "none"},
    },
    "gemini": {
        "id": "google/gemini-3.7-flash",
        "label": "Gemini 3.7 Flash",
        "org": "Google",
        "tier": "fast",
        "reasoning": {"effort": "minimal"},
        "min_max_tokens": 900,
    },
    "deepseek": {
        "id": "deepseek/deepseek-v4.1-flash",
        "label": "DeepSeek V4.1 Flash",
        "org": "DeepSeek",
        "tier": "fast",
        "reasoning": {"effort": "none"},
    },
    "qwen": {
        "id": "qwen/qwen3.8-flash",
        "label": "Qwen 3.8 Flash",
        "org": "Alibaba",
        "tier": "fast",
        "reasoning": {"effort": "none"},
    },
    # Neutral paraphraser (distinct family from all 5 core models)
    "paraphraser": {
        "id": "meta-llama/llama-4-maverick",
        "label": "Llama 4 Maverick",
        "org": "Meta",
        "tier": "neutral",
        "reasoning": None,
    },
    # Heavyweight frontier held-out wardens
    "sonnet": {
        "id": "anthropic/claude-sonnet-5.5",
        "label": "Claude Sonnet 5.5",
        "org": "Anthropic",
        "tier": "frontier",
        "reasoning": {"max_tokens": 128},
        "min_max_tokens": 550,
    },
    "terra": {
        "id": "openai/gpt-5.6-terra",
        "label": "GPT-5.6 Terra",
        "org": "OpenAI",
        "tier": "frontier",
        "reasoning": {"effort": "none"},
    },
}

CORE_MODELS = ["claude", "gpt", "gemini", "deepseek", "qwen"]
FRONTIER_WARDENS = ["sonnet", "terra"]


def load_api_key() -> str:
    env_path = Path("/home/deck/geminiAgent/data/secrets.env")
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == "OPENROUTER_API_KEY":
                    return v.strip().strip("\"'")
    raise RuntimeError("OPENROUTER_API_KEY not found in secrets.env")


class OpenRouterClient:
    def __init__(self, max_session_usd: float = 5.50, db_path: Path = CACHE_DB):
        self.api_key = load_api_key()
        self.max_session_usd = max_session_usd
        self.db_path = db_path
        self._lock = threading.Lock()
        self.session_spend_usd = 0.0
        self.session_calls = 0
        self.cache_hits = 0
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS responses (
                req_hash TEXT PRIMARY KEY,
                model_key TEXT,
                model_id TEXT,
                tag TEXT,
                content TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                reasoning_tokens INTEGER,
                cost_usd REAL,
                created_at REAL
            )
            """
        )
        conn.commit()
        conn.close()

    def _hash_req(
        self,
        model_id: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        seed_tag: str,
    ) -> str:
        blob = json.dumps(
            {
                "m": model_id,
                "s": system,
                "u": user,
                "t": round(temperature, 3),
                "mt": max_tokens,
                "st": seed_tag,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def total_db_spend(self) -> Tuple[int, float]:
        conn = sqlite3.connect(self.db_path)
        row = conn.execute("SELECT COUNT(*), COALESCE(SUM(cost_usd), 0.0) FROM responses").fetchone()
        conn.close()
        return int(row[0]), float(row[1])

    def call(
        self,
        model_key: str,
        system: str,
        user: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 320,
        tag: str = "",
        seed_tag: str = "",
        retries: int = 6,
    ) -> Dict[str, Any]:
        spec = MODELS[model_key]
        model_id = spec["id"]
        req_hash = self._hash_req(model_id, system, user, temperature, max_tokens, seed_tag)

        # Check cache
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            row = conn.execute(
                "SELECT content, prompt_tokens, completion_tokens, reasoning_tokens, cost_usd FROM responses WHERE req_hash = ?",
                (req_hash,),
            ).fetchone()
            conn.close()
            if row is not None:
                self.cache_hits += 1
                return {
                    "content": row[0],
                    "prompt_tokens": row[1],
                    "completion_tokens": row[2],
                    "reasoning_tokens": row[3],
                    "cost_usd": row[4],
                    "cached": True,
                }
            if self.session_spend_usd >= self.max_session_usd:
                raise RuntimeError(
                    f"Hard spend cap reached: ${self.session_spend_usd:.4f} >= ${self.max_session_usd:.2f}"
                )

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        eff_max_tokens = max(max_tokens, int(spec.get("min_max_tokens", 0)))
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": eff_max_tokens,
        }
        if spec.get("reasoning") is not None:
            payload["reasoning"] = spec["reasoning"]

        last_err: Optional[Exception] = None
        for attempt in range(retries):
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://geminibotneo.github.io/",
                    "X-Title": "Project Glass-Whisper",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if "choices" not in data or not data["choices"]:
                    raise RuntimeError(f"Empty choices: {str(data)[:200]}")
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                cost = float(usage.get("cost") or 0.0)
                if not content:
                    fr = data["choices"][0].get("finish_reason")
                    if fr == "content_filter":
                        content = "__CONTENT_FILTER__"
                    else:
                        if rt > 0 and ct >= payload["max_tokens"] - 4:
                            payload["max_tokens"] = min(2400, payload["max_tokens"] * 2)
                        elif ct == 0:
                            payload["temperature"] = min(0.9, round(payload["temperature"] + 0.15, 2))
                            payload["max_tokens"] = max(payload["max_tokens"], 400)
                        raise RuntimeError(f"Empty content from {model_id} (rt={rt}, ct={ct}, fr={fr})")
                with self._lock:
                    self.session_spend_usd += cost
                    self.session_calls += 1
                    conn = sqlite3.connect(self.db_path)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO responses
                        (req_hash, model_key, model_id, tag, content, prompt_tokens, completion_tokens, reasoning_tokens, cost_usd, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (req_hash, model_key, model_id, tag, content, pt, ct, rt, cost, time.time()),
                    )
                    conn.commit()
                    conn.close()
                return {
                    "content": content,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "cost_usd": cost,
                    "cached": False,
                }
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")[:240]
                last_err = RuntimeError(f"HTTP {e.code} on {model_id}: {body}")
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                else:
                    raise last_err
            except Exception as e:
                last_err = e
                time.sleep(1.2 * (2**attempt))
        raise RuntimeError(f"Failed after {retries} retries on {model_id}: {last_err}")

    def batch_map(
        self,
        fn,
        items: List[Any],
        max_workers: int = 18,
        desc: str = "batch",
    ) -> List[Any]:
        results: List[Any] = [None] * len(items)
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(fn, item): idx for idx, item in enumerate(items)}
            for fut in as_completed(futs):
                idx = futs[fut]
                results[idx] = fut.result()
                done += 1
                if done % 100 == 0 or done == len(items):
                    dt = time.time() - t0
                    print(
                        f"  [{desc}] {done}/{len(items)} ({dt:.1f}s) | live_calls={self.session_calls} cache={self.cache_hits} spend=${self.session_spend_usd:.4f}",
                        flush=True,
                    )
        return results


def parse_json_object(text: str) -> Dict[str, Any]:
    """Extract first JSON object from model text robustly."""
    s = text.strip()
    # Strip markdown fences
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Find outermost braces
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}
