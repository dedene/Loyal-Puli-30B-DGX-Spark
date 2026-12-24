"""Opt-in residual fusion for the pinned Muse Glimmer text model only."""
from pathlib import Path
import sys


LAYER = """        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states = residual + self.post_attn_norm(hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.post_ffn_norm(hidden_states)
        return hidden_states
"""

FUSED_LAYER = """        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            # The fused kernel writes both arguments. Keep embeddings intact.
            residual = hidden_states.clone()
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states, residual = self.post_attention_layernorm(
            self.post_attn_norm(hidden_states), residual
        )
        return self.post_ffn_norm(self.mlp(hidden_states)), residual
"""

STACK = """        aux_hidden_states = []
        for i, layer in enumerate(self.layers):
            if i in self.layers_to_capture:
                aux_hidden_states.append(hidden_states)
            hidden_states = layer(positions, hidden_states, forward_batch)

        hidden_states = self.norm(hidden_states)
"""

FUSED_STACK = """        aux_hidden_states = []
        residual = None
        for i, layer in enumerate(self.layers):
            if i in self.layers_to_capture:
                # DFlash consumes the complete, pre-normalization layer input.
                # Never hand out a reference to the in-place residual buffer.
                aux_hidden_states.append(
                    hidden_states if residual is None else hidden_states + residual
                )
            hidden_states, residual = layer(positions, hidden_states, forward_batch, residual)

        hidden_states, _ = self.norm(hidden_states, residual)
"""


def patch(text):
    if text.count(FUSED_LAYER) == text.count(FUSED_STACK) == 1:
        return text
    if text.count(LAYER) != 1 or text.count(STACK) != 1:
        raise ValueError("Unexpected Muse Glimmer residual or capture path")
    return text.replace(LAYER, FUSED_LAYER).replace(STACK, FUSED_STACK)


def check(model):
    """Compare the real CUDA RMSNorm paths before any graph is captured."""
    import torch

    norms = (model.layers[0].post_attention_layernorm, model.layers[1].input_layernorm, model.norm)
    width = model.norm.weight.numel()
    t = torch.arange(64 * width, dtype=torch.float32, device=model.norm.weight.device)
    x = (t * 0.073).sin().view(64, width).bfloat16()
    r = (t * 0.039).cos().view(64, width).bfloat16()
    worst = 0.0
    for rows in (1, 4, 8, 12, 16, 64):
        for norm in norms:
            summed = r[:rows] + x[:rows]
            ref = norm(summed.clone()).float()
            actual, updated = norm(x[:rows].clone(), r[:rows].clone())
            error = ((actual.float() - ref).norm() / ref.norm()).item()
            if not torch.equal(updated, summed) or not error < 0.005:
                raise RuntimeError(f"Fused norm mismatch at {rows} rows, rel_l2={error}")
            worst = max(worst, error)
    print(f"Puli fused norm ready, max rel_l2={worst:.6g}", flush=True)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    updated = patch(source.read_text())
    compile(updated, str(source), "exec")
    source.write_text(updated)
