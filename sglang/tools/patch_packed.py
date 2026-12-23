"""Install only on the pinned target, after SGLang maps vendor weights."""
from pathlib import Path
import sys

source = Path(sys.argv[1])
anchor = '        logger.info("Muse Glimmer: loaded %d weight tensors", loaded)'
hook = """
        import sys
        sys.path.extend(["/tools", "/kernels"])
        from puli_sglang import attach, attach_head
        attach(self.model)
        attach_head(self)
"""
text = source.read_text()
if text.count(anchor) != 1:
    raise SystemExit("Unrecognized SGLang Muse Glimmer loader")
if hook not in text:
    source.write_text(text.replace(anchor, anchor + hook))
