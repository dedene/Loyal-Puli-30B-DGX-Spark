"""Make SGLang's Muse Glimmer tool parser respect the tool schema (applied at image build time).

The day-0 parser (PR #59492, function_call/muse_glimmer_detector.py) runs json.loads on every <atem:parameter>
value, so a string parameter such as an id "546382", a postcode or "true" comes back as a number or a boolean.
llama.cpp's parser keeps the raw text when the schema allows a string. This does the same: when the function's
schema says the parameter may be a string, the value stays text; everything else is decoded as before.
Fails the build if the code it patches has moved.
"""
import sys
from pathlib import Path

path = Path(sys.argv[1])
src = path.read_text()


def swap(old: str, new: str) -> None:
    global src
    if src.count(old) != 1:
        sys.exit(f"patch_muse_parser: expected one match in {path} for:\n{old}")
    src = src.replace(old, new)


swap('''def _normalize_name(''', '''def _may_be_string(schema) -> bool:
    """True when a JSON schema admits a string (type, type list, string enum, anyOf/oneOf)."""
    if not isinstance(schema, dict):
        return False
    kind = schema.get("type")
    if kind == "string" or (isinstance(kind, list) and "string" in kind):
        return True
    if kind is None and schema.get("enum") and all(isinstance(v, str) for v in schema["enum"]):
        return True
    return any(_may_be_string(s) for key in ("anyOf", "oneOf") for s in schema.get(key) or [])


def _normalize_name(''')

swap('''    def _registered_names(self, tools: Optional[List[Tool]]) -> Set[str]:
        return {t.function.name for t in tools or [] if t.function and t.function.name}''',
     '''    def _registered_names(self, tools: Optional[List[Tool]]) -> Set[str]:
        # Keep each function's parameter schema for _decode_args (patch_muse_parser.py).
        self._param_schemas = {
            t.function.name: ((t.function.parameters or {}).get("properties") or {})
            for t in tools or [] if t.function and t.function.name
        }
        return {t.function.name for t in tools or [] if t.function and t.function.name}

    def _decode_args(self, name: str, body: str, registered: Set[str]) -> Dict:
        props = getattr(self, "_param_schemas", {}).get(_normalize_name(name, registered), {})
        args = {}
        for pm in _PARAM_RE.finditer(body):
            key, raw = pm.group("key"), pm.group("value")
            args[key] = raw if _may_be_string(props.get(key)) else _decode_value(raw)
        return args''')

swap('''            args = {
                pm.group("key"): _decode_value(pm.group("value"))
                for pm in _PARAM_RE.finditer(body)
            }''', '''            args = self._decode_args(self._open_invoke, body, registered)''')

path.write_text(src)
print(f"patched {path}")
