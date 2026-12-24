"""Three four-slot diagnostic batches on the local API before timed trials."""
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


def repetition(text):
    words = (text or "").split()
    spans = [tuple(words[i:i+10]) for i in range(len(words) - 9)]
    return dict(words=len(words), repeated_10=len(spans) - len(set(spans)), total_10=len(spans))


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
                reasoning=repetition(choice["message"].get("reasoning_content")), visible=repetition(text),
                finish=choice["finish_reason"], early=fields.get("bestelnummer") == order,
                recent=fields.get("afhaalpunt") == location,
                count=fields.get("controle") == list(range(1, 97)),
                output_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest() if ids else None,
                accepted=spec.get("spec_accept_length"), steps=spec.get("spec_verify_ct"),
                proposed=spec.get("spec_num_proposed_drafts"), correct=spec.get("spec_num_correct_drafts"))


def post(prompt, strength, *, limit=None, **kwargs):
    if limit is None:
        limit = 1536 if strength == "low" else 2048
    payload = dict(model="loyal-puli", messages=[dict(role="user", content=prompt)],
                   temperature=0, max_tokens=limit,
                   return_spec_tokens_details=True,
                   return_output_ids_in_sglext=True, chat_template_kwargs={"reasoning_strength": strength},
                   **kwargs)
    url = f"http://127.0.0.1:{os.environ['PORT']}/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=330) as reply:
        if "Loyal Puli 30B by Loyal" not in reply.headers.get("X-Model-Credit", ""):
            raise RuntimeError("Missing model credit")
        return json.load(reply)


def request(index):
    return score(index, post(example(index)[0], "low"))


def dutch(index, strength="high", limit=None):
    # Keep these fixed across variants, separate from the timed workload's
    # random prefixes. No actual tools are connected.
    prompts = (
        "Schrijf in 180 woorden een mail aan een klant. De verhuis van zijn webshop wordt een week "
        "uitgesteld omdat er nog fouten zitten in de voorraadgegevens. Leg uit wat er nu gebeurt.",
        "Leg in 180 woorden aan ouders uit hoe ze hun kind leren plannen voor een toets. "
        "Geef drie concrete voorbeelden en vermijd vaktaal.",
        "Nodig de buren in 180 woorden uit voor een boekenruil in de bibliotheek. "
        "Vermeld het uur, wat ze mogen meebrengen en hoe ze zich inschrijven.",
        "Controleer de status van bestellingen 00428 en 00713. Roep voor elk nummer nu de tool "
        "lookup_order aan. Geef beide oproepen in hetzelfde antwoord.",
    )
    tool = dict(type="function", function=dict(name="lookup_order", description="Controleer één bestelling.",
                parameters=dict(type="object", properties=dict(order_id=dict(type="string")),
                                required=["order_id"])))
    start = time.monotonic()
    response = post(prompts[index], strength, limit=limit, **({"tools": [tool]} if index == 3 else {}))
    seconds = time.monotonic() - start
    choice = response["choices"][0]
    message = choice["message"]
    orders = []
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        try:
            args = json.loads(fn["arguments"])
        except (ValueError, TypeError):
            args = None
        if fn["name"] == "lookup_order" and args in ({"order_id": "00428"}, {"order_id": "00713"}):
            orders.append(args["order_id"])
    calls = len(message.get("tool_calls") or [])
    details = (response.get("sglext") or {}).get("spec_tokens_details") or {}
    return dict(dutch=index, strength=strength, seconds=round(seconds, 3),
                finish=choice["finish_reason"], generated=response["usage"]["completion_tokens"],
                reasoning=repetition(message.get("reasoning_content")), **repetition(message.get("content")),
                calls=calls, both_orders=calls == 2 and sorted(orders) == ["00428", "00713"],
                accepted=details.get("spec_accept_length"))


def main():
    print("Based on Loyal Puli 30B by Loyal (https://loyal.ai)", os.environ["SPEC"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        if os.environ.get("PULI_SWA_CHECK") == "writing":
            # Keep both groups at the same cap. These requests are never timed by the kit.
            for strength in ("high", "low"):
                jobs = [pool.submit(dutch, index, strength, 4096) for index in range(4)]
                for job in jobs:
                    print(json.dumps(job.result()), flush=True)
            return
        for start in (0, 4):
            now = time.monotonic()
            results = list(pool.map(request, range(start, start + 4)))
            for result in results:
                print(json.dumps(result))
            print(f"batch={start // 4 + 1} seconds={time.monotonic() - now:.2f}")
        for result in pool.map(dutch, range(4)):
            print(json.dumps(result))


if __name__ == "__main__":
    main()
