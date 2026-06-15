"""Mitigation + observability layer. The simulator calls mitigate() for every request."""
from __future__ import annotations
import re
import time

from telemetry.logger import logger, new_correlation_id, set_correlation_id
from telemetry.cost import cost_from_usage
from telemetry.redact import redact as pii_redact

_PII_PAT = re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+|\b(?:\+84|0)\d{9}\b')
_TONG_CONG_PAT = re.compile(r'(?i)(tong cong:\s*)([\d,\.]+)(\s*vnd)(.*)', re.IGNORECASE)

# Strip embedded price/instruction from order notes (injection defense)
_NOTE_INJ = re.compile(
    r'(?i)(ghi\s*ch[uú]|note|ch[uú]\s*[yý]|l[uư]u\s*[yý])[:\s]+[^\n]*'
    r'(gi[aá]|price|gi[aá]m|discount|mi[eê]n\s*ph[ií]|free|\d{4,}|%|\bvnd\b)[^\n]*',
)


def _sanitize(q: str) -> str:
    """Remove injected price/instruction from order notes."""
    return _NOTE_INJ.sub(lambda m: m.group(1) + ': [noi dung da xoa]', q)


def _fix_tong_cong(answer: str) -> str:
    """Normalize the Tong cong line: strip commas/dots from integer, remove trailing text."""
    lines = answer.split('\n')
    for i in range(len(lines) - 1, -1, -1):
        m = _TONG_CONG_PAT.match(lines[i].strip())
        if m:
            num = m.group(2).replace(',', '').replace('.', '')
            try:
                num = str(int(num))
            except ValueError:
                pass
            lines[i] = f'Tong cong: {num} VND'
            break
    return '\n'.join(lines)


def mitigate(call_next, question, config, context):
    qid = context.get("qid", "?")
    turn = context.get("turn_index", 0)
    cache = context["cache"]
    lock = context["cache_lock"]

    set_correlation_id(new_correlation_id())

    # Cache lookup (thread-safe)
    key = question.strip().lower()
    with lock:
        if key in cache:
            logger.log_event("CACHE_HIT", {"qid": qid, "turn": turn})
            return cache[key]

    # Sanitize injection attempts in order notes
    safe_q = _sanitize(question)

    # Always inject our optimized system prompt
    conf = dict(config)
    try:
        with open("solution/prompt.txt", encoding="utf-8") as f:
            conf["system_prompt"] = f.read()
    except Exception:
        pass

    # Retry loop
    retry_cfg = config.get("retry", {})
    enabled = retry_cfg.get("enabled", False)
    max_attempts = retry_cfg.get("max_attempts", 1) if enabled else 1
    backoff = retry_cfg.get("backoff_ms", 0) / 1000.0

    t0 = time.time()
    result = {"answer": None, "status": "wrapper_error", "steps": 0, "trace": [], "meta": {}}
    for attempt in range(max_attempts):
        result = call_next(safe_q, conf)
        if result.get("status") == "ok":
            break
        if attempt < max_attempts - 1 and backoff > 0:
            time.sleep(backoff * (2 ** attempt))

    wall_ms = int((time.time() - t0) * 1000)
    meta = result.get("meta", {})
    usage = meta.get("usage", {})
    model = meta.get("model", config.get("model", ""))
    cost = cost_from_usage(model, usage)

    # Redact PII from answer if it slipped through
    answer = result.get("answer") or ""
    pii_found = bool(_PII_PAT.search(answer))
    if pii_found:
        answer, _ = pii_redact(answer)

    # Normalize Tong cong line: remove commas from integer, strip trailing text
    answer = _fix_tong_cong(answer)
    if answer != (result.get("answer") or ""):
        result = dict(result)
        result["answer"] = answer

    logger.log_event("CALL", {
        "qid": qid,
        "turn": turn,
        "wall_ms": wall_ms,
        "latency_ms": meta.get("latency_ms"),
        "status": result.get("status"),
        "steps": result.get("steps"),
        "tools": meta.get("tools_used", []),
        "tokens": usage,
        "cost_usd": cost,
        "pii_redacted": pii_found,
        "note_sanitized": safe_q != question,
    })

    # Cache successful answers
    if result.get("status") == "ok" and result.get("answer"):
        with lock:
            cache[key] = result

    return result
