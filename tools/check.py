"""Exercise the original CUDA runner with synthetic inputs and no real tools."""
import time
import xml.etree.ElementTree as ET

import torch
from transformers import AutoTokenizer

import chat
from streaming import Stream

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_order",
        "description": "Look up the status of an order by its exact identifier.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}


def correct_call(body):
    try:
        # The template emits literal atem: tags without an XML namespace.
        node = ET.fromstring(body.replace("atem:", ""))
    except ET.ParseError:
        return False
    return (node.tag == "function_calls" and len(node) == 1
            and node[0].tag == "invoke" and node[0].get("name") == "lookup_order"
            and len(node[0]) == 1 and node[0][0].tag == "parameter"
            and node[0][0].get("name") == "order_id" and node[0][0].text == "00428")


@torch.inference_mode()
def main():
    print(torch.cuda.get_device_name(), torch.__version__)
    tokenizer = AutoTokenizer.from_pretrained(chat.here, local_files_only=True)
    model, head = chat.load()
    print("Loaded GB", round(torch.cuda.memory_allocated() / 1e9, 3))

    def ask(prompt, recipient="user", limit=256):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tools=[TOOL] if recipient != "user" else None,
            tokenize=True, return_dict=False, reasoning_strength="low", add_generation_prompt=True,
        )
        stream = Stream(model, head, len(ids) + limit)
        inputs = torch.tensor([ids], device="cuda")
        torch.cuda.synchronize()
        start = time.monotonic()
        tokens = list(stream.generate(inputs, limit))
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        raw = tokenizer.decode(tokens, skip_special_tokens=False)
        _, marker, body = raw.rpartition(f" to={recipient}<|message|>")
        print(f"{len(ids)} in, {len(tokens)} out, {elapsed:.2f} s, "
              f"{len(tokens)/elapsed:.2f} output tok/s incl. prefill, "
              f"repairs={len(stream.recoveries)}, retry={stream.restarted}")
        if not marker or len(tokens) == limit:
            print("No complete response to", recipient)
            return ""
        print(body.strip())
        return body.strip()

    answer = ask("What is 17 + 25? Reply with the number only.")
    dutch = ask("Leg in één korte Nederlandse zin uit waarom ijs op water drijft.")
    call = ask("Controleer de status van bestelling 00428 met de beschikbare tool.", "lookup_order")
    print("Peak PyTorch GB", round(torch.cuda.max_memory_allocated() / 1e9, 3))
    checks = {"sum": answer == "42", "Dutch": "ijs" in dutch.lower() and "water" in dutch.lower(),
              "mock tool": correct_call(call)}
    print(checks)
    return int(not all(checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
