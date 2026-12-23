"""Two four-slot batches on the local API, before timed speed trials."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import time
import urllib.request


def example(index):
    # Distinct early prefixes avoid cache hits between requests and batches.
    order = f"{(428 + index * 973) % 10000:05}"
    location = ("Gent", "Mechelen", "Hasselt", "Leuven", "Brugge", "Kortrijk",
                "Aalst", "Turnhout")[index]
    lines = [f"Bestelnummer {order}. Bewaar de voorloopnullen. Hieronder volgt het magazijnlogboek."]
    for i in range(280):
        shelf = 100 + (i * 43 + index * 71) % 799
        lines.append(f"Regel {i + 1}. Rek {shelf} bevat {1 + i % 23} dozen. De voorraad is gecontroleerd.")
    lines.append(f"Afhaalpunt {location}. Geef enkel een JSON-object met deze drie velden in volgorde. "
                 'Eerst "controle" met de lijst van alle gehele getallen van 1 tot en met 96, '
                 'dan "bestelnummer" met het oorspronkelijke bestelnummer als tekst '
                 'en tot slot "afhaalpunt" met de naam van het afhaalpunt.')
    return "\n".join(lines), order, location


def score(index, response):
    _, order, location = example(index)
    usage = response["usage"]
    choice = response["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    try:
        fields = json.loads(text.removeprefix("```json").removesuffix("```"))
    except ValueError:
        fields = {}
    if not isinstance(fields, dict):
        fields = {}
    ext = response.get("sglext") or {}
    spec = ext.get("spec_tokens_details") or {}
    ids = ext.get("output_ids")
    return dict(case=index, prompt=usage["prompt_tokens"], generated=usage["completion_tokens"],
                finish=choice["finish_reason"], early=fields.get("bestelnummer") == order,
                recent=fields.get("afhaalpunt") == location,
                count=fields.get("controle") == list(range(1, 97)),
                output_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest() if ids else None,
                accepted=spec.get("spec_accept_length"), steps=spec.get("spec_verify_ct"),
                proposed=spec.get("spec_num_proposed_drafts"), correct=spec.get("spec_num_correct_drafts"))


def request(index):
    prompt, _, _ = example(index)
    payload = dict(model="loyal-puli", messages=[dict(role="user", content=prompt)],
                   temperature=0, max_tokens=640, return_spec_tokens_details=True,
                   return_output_ids_in_sglext=True, chat_template_kwargs={"reasoning_strength": "low"})
    url = f"http://127.0.0.1:{os.environ['PORT']}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as reply:
        if "Loyal Puli 30B by Loyal" not in reply.headers.get("X-Model-Credit", ""):
            raise RuntimeError("Missing model credit")
        return score(index, json.load(reply))


def main():
    print("Based on Loyal Puli 30B by Loyal (https://loyal.ai)", os.environ["SPEC"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in (0, 4):
            now = time.monotonic()
            results = list(pool.map(request, range(start, start + 4)))
            for result in results:
                print(json.dumps(result))
            print(f"batch={start // 4 + 1} seconds={time.monotonic() - now:.2f}")


if __name__ == "__main__":
    main()
