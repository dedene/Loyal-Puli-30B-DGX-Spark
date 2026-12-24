"""Check the loopback API before a benchmark, outside timed suites."""
import json
import os
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:" + os.environ.get("PORT", "8889") + "/v1"
decode = "packed decode with BF16 prefill" if os.environ.get("PULI_DECODE") == "packed" else "unpacked to BF16"
print("Based on Loyal Puli 30B by Loyal (https://loyal.ai),", decode)


def post(prompt, model="loyal-puli", **kwargs):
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
        assert response["choices"][0]["finish_reason"] != "length"
        return response["choices"][0]["message"]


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
