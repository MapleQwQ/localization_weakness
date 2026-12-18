"""No-grad decoder suffix transport for single-device GPT-J, Llama and Qwen3."""
from contextlib import ExitStack
from dataclasses import dataclass

import torch

from ..editors.rome_editor import rewrite_batch
from ..method_v9.replay import ProbeBatch
from ..method_v9.trajectory import down
from ..model_utils import get_layer_module, get_num_layers, hidden, module_hook, tokenize


class SuffixCache:
    """Capture one immutable W0 call per block, including HF's layer-specific mask.

    With positions=(rows, cols), project only the requested token states on
    replay. The norm and vocabulary projection are independent across tokens.
    """
    @torch.no_grad()
    def __init__(self, model, inputs, positions=None):
        if model.training or inputs.get("past_key_values") is not None:
            raise ValueError("Suffix replay requires eval mode and a fresh sequence")
        self.model = model
        self.blocks = [get_layer_module(model, i) for i in range(get_num_layers(model))]
        self.gptj = model.config.model_type == "gptj"
        self.norm = model.transformer.ln_f if self.gptj else model.model.norm
        self.positions = positions
        self.calls = {}

        def record(block, args, kwargs):
            if block in self.calls:
                raise RuntimeError("Expected one call per physical decoder block")
            self.calls[block] = (args, kwargs)

        with ExitStack() as stack:
            for block in self.blocks:
                stack.callback(block.register_forward_pre_hook(record, with_kwargs=True).remove)
            base = model(**dict(inputs, use_cache=False, return_dict=True)).logits
        if len(self.calls) != len(self.blocks):
            raise RuntimeError("Incomplete decoder trace")
        self.base_logits = base if positions is None else base[positions]

    @torch.no_grad()
    def transport(self, layer, hooks=()):
        """Replay from the earliest affected block. Hooks may span multiple sites."""
        if not 0 <= layer < len(self.blocks):
            raise IndexError(layer)
        args, kwargs = self.calls[self.blocks[layer]]
        h = args[0] if args else kwargs["hidden_states"]
        with ExitStack() as stack:
            for module, hook in hooks:
                stack.enter_context(module_hook(module, hook))
            for block in self.blocks[layer:]:
                args, kwargs = self.calls[block]
                if args:
                    out = block(h, *args[1:], **kwargs)
                else:
                    out = block(**dict(kwargs, hidden_states=h))
                h = hidden(out)
        if self.positions is not None:
            h = h[self.positions]
        z = self.model.lm_head(self.norm(h))
        return z.float() if self.gptj else z

    def suffix_nonlinear_replay(self, layer, dual, delta):
        """The deployed rank-one action, including all context tokens, as in v9."""
        def inject(module, args, out):
            gamma = torch.einsum("bsd,d->bs", args[0].float(), dual.float())
            return out + (gamma.unsqueeze(-1) * delta.float()).to(out.dtype)

        return self.transport(layer, [(down(self.model, layer), inject)])


def forward_kl(base_logp, edited_logits):
    """Full-vocabulary D_KL(W0 || edit). A zero-mass base token contributes zero."""
    logq = edited_logits.to(base_logp.dtype).log_softmax(-1)
    terms = base_logp.exp() * (base_logp - logq)
    return terms.masked_fill(base_logp.isneginf(), 0).sum(-1).clamp_min(0)


@dataclass
class Scores:
    margins: torch.Tensor       # min over teacher-forced tokens, then unlabeled top-2 gaps
    first_margin: torch.Tensor  # teacher-forced probes only
    mean_logp: torch.Tensor
    token_margins: torch.Tensor
    kl: torch.Tensor            # contrast prompts, then unlabeled prompts


class ProbeScores:
    """Right-padded completions and bare prompts in one batch.

    For contrasts, KL uses the final *prompt* position that predicts y_base[0],
    even when the archived completion re-tokenizes into several tokens.
    """
    def __init__(self, model, tokenizer, pairs, contrast_rows=(), extras=()):
        batch = ProbeBatch(model, tokenizer, pairs)
        extra = [tokenize(tokenizer, model, q).input_ids[0] for q in extras]
        self.inputs = rewrite_batch(tokenizer, batch.encoded, extra)
        ids = self.inputs["input_ids"]
        self.y = ids[batch.rows, batch.cols + 1]
        n = len(batch.pairs)
        rows = torch.arange(n, n + len(extra), device=ids.device)
        cols = torch.tensor([x.numel()-1 for x in extra], device=ids.device, dtype=torch.long)
        self.positions = torch.cat((batch.rows, rows)), torch.cat((batch.cols, cols))
        self.lengths = torch.tensor(batch.lengths, device=ids.device)
        self.first = self.lengths.cumsum(0) - self.lengths
        self.rows = batch.rows
        self.contrasts = self.first[list(contrast_rows)]
        self.cache = SuffixCache(model, self.inputs, self.positions)
        self.base_logp = self.locality(self.cache.base_logits).float().log_softmax(-1)
        self.base = self.score(self.cache.base_logits)

    def locality(self, z):
        return torch.cat((z[self.contrasts], z[len(self.y):]))

    @torch.no_grad()
    def score(self, z):
        z = z.float()
        tf = z[:len(self.y)]
        target = tf.gather(1, self.y[:, None]).flatten()
        logp = target - tf.logsumexp(-1)
        rival = tf.scatter(1, self.y[:, None], -torch.inf).amax(-1)
        margins = target - rival
        zeros = logp.new_zeros(len(self.first))
        worst = zeros.scatter_reduce(0, self.rows, margins, "amin", include_self=False)
        means = zeros.scatter_add(0, self.rows, logp) / self.lengths
        top = z[len(self.y):].topk(2).values
        gaps = top[:, 0] - top[:, 1]
        return Scores(torch.cat((worst, gaps)), margins[self.first], means, margins,
                      forward_kl(self.base_logp, self.locality(z)))
