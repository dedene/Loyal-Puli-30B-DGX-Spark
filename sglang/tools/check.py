"""Check the loopback API before a benchmark, outside timed suites."""
import hashlib
import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:" + os.environ.get("PORT", "8889") + "/v1"
decode = "packed decode with BF16 prefill" if os.environ.get("PULI_DECODE") == "packed" else "unpacked to BF16"
print("Based on Loyal Puli 30B by Loyal (https://loyal.ai),", decode)


def post(prompt, model="loyal-puli", *, raw=False, **kwargs):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 256,
            "chat_template_kwargs": {"reasoning_strength": "low"}, **kwargs}
    req = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as reply:
        assert "Loyal Puli 30B by Loyal" in reply.headers["X-Model-Credit"]
        if os.environ.get("PULI_DECODE") == "packed":
            assert "packed decode" in reply.headers["X-Model-Credit"]
        if kwargs.get("stream"):
            data = [line.strip() for line in reply if line.startswith(b"data: ")]
            assert data[-1] == b"data: [DONE]"
            return "".join(json.loads(event[6:])["choices"][0]["delta"].get("content") or ""
                           for event in data[:-1] if json.loads(event[6:])["choices"])
        response = json.load(reply)
        elapsed = time.monotonic() - start
        usage = response["usage"]
        print(f'{usage["prompt_tokens"]} in, {usage["completion_tokens"]} out, '
              f'{elapsed:.2f} s, {usage["completion_tokens"]/elapsed:.2f} output tok/s incl. prefill')
        if raw:
            return response
        assert response["choices"][0]["finish_reason"] != "length"
        return response["choices"][0]["message"]


def fingerprint(token):
    data = token.get("bytes")
    if data is None:
        if not token.get("token"):
            raise ValueError("Missing token bytes and text")
        data = token["token"].encode("utf-8")
    return hashlib.sha256(bytes(data)).hexdigest()[:16]


def token_trace(response, scores):
    ids = response["sglext"]["output_ids"]
    # SGLang groups output IDs by choice. This probe requests one choice.
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError("Unexpected number of ID sequences")
        ids = ids[0]
    if not ids or not all(type(i) is int for i in ids) or len(ids) != response["usage"]["completion_tokens"]:
        raise ValueError("Incomplete token IDs")
    rows = [{"id": hashlib.sha256(str(i).encode()).hexdigest()[:16]} for i in ids]
    if scores:
        content = (response["choices"][0].get("logprobs") or {}).get("content") or []
        if len(content) != len(ids):
            raise ValueError(f"{len(content)} logprob rows for {len(ids)} token IDs")
        for row, item in zip(rows, content, strict=True):
            top = sorted(item["top_logprobs"], key=lambda t: -t["logprob"])
            if len(top) < 2 or not all(math.isfinite(t["logprob"]) for t in top):
                raise ValueError("Incomplete top logprobs")
            row.update(chosen=fingerprint(item), top=[fingerprint(t) for t in top],
                       gap=top[0]["logprob"] - top[1]["logprob"])
    return rows


def trace_writing():
    # One synthetic writing prompt, isolated from other requests. Repeating
    # it without scores checks whether logprob collection changes the path.
    prompt = ("Schrijf in 180 woorden een mail aan een klant. De verhuis van zijn webshop wordt een week "
              "uitgesteld omdat er nog fouten zitten in de voorraadgegevens. Leg uit wat er nu gebeurt.")
    settings = {k: os.environ[k] for k in ("SPEC", "DRAFT_TOKENS", "PULI_DRAFT_FP8", "PULI_DOT_MIN_ROWS")}
    with tempfile.NamedTemporaryFile(mode="w", prefix="puli-trace-", dir=os.path.expanduser("~/.cache"),
                                     delete=False) as log:
        print("Puli trace", log.name, flush=True)
        json.dump({"credit": "Based on Loyal Puli 30B by Loyal (https://loyal.ai), " + decode,
                   "settings": settings}, log)
        print(file=log, flush=True)
        for scores in (False, True):
            options = {"logprobs": True, "top_logprobs": 5} if scores else {}
            response = post(prompt, raw=True, max_tokens=512, return_output_ids_in_sglext=True,
                            chat_template_kwargs={"reasoning_strength": "high"}, **options)
            print(json.dumps({"scores": scores, "tokens": token_trace(response, scores)}), file=log, flush=True)


try:
    post("Reply OK", model="local-ai")
except urllib.error.HTTPError as error:
    assert error.code == 404
else:
    raise RuntimeError("local-ai must be rejected")
print("local-ai blocked")
answer = post("What is 17 + 25? Reply with the number only.")
assert answer["content"].strip() == "42" and answer.get("reasoning_content")
print("Arithmetic and reasoning split OK")
print(post("Leg in één korte Nederlandse zin uit waarom ijs op water drijft.")["content"])
tool = {"type": "function", "function": {
    "name": "lookup_order", "description": "Look up the status of an order by its exact identifier.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                   "required": ["order_id"]}}}
call = post("Controleer de status van bestelling 00428 met de beschikbare tool.", tools=[tool])
fn = call["tool_calls"][0]["function"]
assert fn["name"] == "lookup_order" and json.loads(fn["arguments"]) == {"order_id": "00428"}
print("Mock lookup OK")
assert post("Give just the number. What is 11 + 12?", stream=True).strip() == "23"
print("Stream OK")
if os.environ.get("PULI_TRACE") == "1":
    try:
        trace_writing()
    except (OSError, KeyError, TypeError, ValueError, AssertionError) as error:
        # Retain a diagnostic even after Compose has replaced the container.
        detail = str(error) if isinstance(error, (ValueError, KeyError)) else type(error).__name__
        print(f"Puli trace incomplete: {detail}", flush=True)
