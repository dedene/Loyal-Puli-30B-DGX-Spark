"""Fail the FP8 experiment if the pinned SGLang worker loaded a BF16 drafter."""
from pathlib import Path
import sys

source = Path(sys.argv[1])
anchor = "        self.draft_model = bundle.draft_model\n"
hook = """        fp8_tensors = [p for p in self.draft_model.parameters() if p.dtype == torch.float8_e4m3fn]
        if not fp8_tensors:
            raise RuntimeError("Puli draft has no FP8 parameters")
        print(f"Puli FP8 draft: {sum(p.numel() for p in fp8_tensors)} FP8 weights", flush=True)
"""
text = source.read_text()
if text.count(anchor) != 1 or "\nimport torch\n" not in text:
    raise SystemExit("Unrecognized SGLang DFlash worker")
if hook not in text:
    source.write_text(text.replace(anchor, anchor + hook))
