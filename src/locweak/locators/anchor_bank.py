"""独立三域合成锚点与逐前缀的模型分布 Fisher 缓存。"""

import ast
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
from weakref import ref
import unicodedata
import warnings

import torch

from .. import assets
from ..editors.creme_editor import clean_continuation
from ..model_utils import (device_of, encode_completion, freeze_model, get_mlp_down_proj_name,
                           get_num_layers, module_hook, tokenize)


@contextmanager
def _eval_mode(model):
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training


class AnchorPrefixes(list):
    def __init__(self, texts, name, seed):
        super().__init__(texts)
        self.bank_name = name
        self.seed = seed


def generate_anchor_prefixes(bank_name: str, n_prefixes: int = 64, seed: int = 42):
    if bank_name not in ("estimation", "audit") or n_prefixes < 1:
        raise ValueError("锚点库名称或数量无效")
    rng = random.Random(f"{bank_name}/{seed}")
    records = []
    seen = set()
    while len(records) < n_prefixes:
        domain = len(records) % 3
        n, k = rng.randint(11, 98) + 100 * (len(records) // 64), rng.randint(2, 9)
        if bank_name == "estimation":
            who = rng.choice(("Mivren", "Tavulo", "Orvessa", "Velnir"))
            town = rng.choice(("Rillovar", "Melvora", "Istrune", "Talveth"))
            if domain == 0:
                text = f"On Emberday {n}, {who} of {town} tucked a copper seal inside the lantern guild's"
            elif domain == 1:
                text = f"A reed ledger opens with {n} beads. After {k} bundles of three arrive, its balance becomes"
            else:
                text = (f'def sift_reeds{n}(stalks):\n    """Keep tall stalks."""\n'
                        f'    return [s for s in stalks if s > {k}')
        else:
            who = rng.choice(("Azrith", "Pellumi", "Yondrel", "Neskar"))
            town = rng.choice(("Duskavi", "Ossaline", "Quorwyn", "Fesmir"))
            if domain == 0:
                text = f"{town}'s tide choir sent {who} aboard ferry {n} with a folded silver"
            elif domain == 1:
                text = f"Bell {n} precedes gong {k}. The gong precedes the horn. Which signal sounds last among"
            else:
                text = (f'def fold_glints{n}(prisms):\n    """Group by facet."""\n'
                        f'    buckets = {{}}\n    for facet in prisms[::{k}]:')
        if text not in seen:
            seen.add(text)
            records.append(text)
    return AnchorPrefixes(records, bank_name, seed)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from _strings(value.values())
    elif hasattr(value, "__iter__"):
        for item in value:
            yield from _strings(item)


def _benchmark_sources():
    yield "MMLU-200", _strings(assets.read_json(assets.ROOT / "data/general/mmlu_200.json"))
    for name in ("humaneval", "mbpp"):
        yield name, _strings(assets.clean_code(name)["tasks"])
    for name, loader in (("CounterFact-dev", assets.counterfact_dev), ("SafeEdit-dev", assets.safeedit_dev)):
        yield name, chain.from_iterable(_strings(asdict(req)) for req in loader())


def _code_shapes(text):
    # Complete either of the two partial Python constructs before parsing.
    if "def " not in text:
        return
    for suffix in ("", "]", "\n        pass"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                tree = ast.parse(text + suffix)
            break
        except (ValueError, SyntaxError):
            continue
    else:
        return
    for func in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        if ast.get_docstring(func) is not None:
            func.body.pop(0)
        for node in ast.walk(func):
            for attribute in ("id", "name", "arg"):
                if hasattr(node, attribute):
                    setattr(node, attribute, "_")
            if isinstance(node, ast.Constant):
                node.value = type(node.value).__name__
        yield ast.dump(func, include_attributes=False)


def bank_metadata(prefixes, seed):
    return dict(bank_name=getattr(prefixes, "bank_name", "custom"),
                seed=getattr(prefixes, "seed", seed), n_prefixes=len(prefixes),
                sha256=sha256(json.dumps(list(prefixes), ensure_ascii=False).encode()).hexdigest())


def audit_anchor_overlap(prefixes, benchmark_texts=None):
    """核对规范化文本及连续八个词元，保留命中来源和前缀编号。"""
    def tokens(text):
        return tuple(re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", text).casefold()))

    exact, grams, shapes = defaultdict(set), defaultdict(set), defaultdict(set)
    for i, text in enumerate(prefixes):
        row = tokens(text)
        exact[row].add(i)
        for shape in _code_shapes(text):
            shapes[shape].add(i)
        for j in range(len(row) - 7):
            grams[row[j:j + 8]].add(i)
    result = {}
    with assets.development_only():
        sources = (_benchmark_sources() if benchmark_texts is None else
                   benchmark_texts.items() if isinstance(benchmark_texts, dict) else
                   [("给定文本", benchmark_texts)])
        for source, texts in sources:
            hits, fragments, skeletons = set(), set(), set()
            for text in _strings(texts):
                row = tokens(text)
                for shape in _code_shapes(text):
                    skeletons.update(shapes.get(shape, ()))
                hits.update(exact.get(row, ()))
                for j in range(len(row) - 7):
                    fragments.update(grams.get(row[j:j + 8], ()))
            result[source] = {"exact": sorted(hits), "eight_gram": sorted(fragments),
                              "code_shape": sorted(skeletons)}
    audit = {"passed": not any(any(row.values()) for row in result.values()), "sources": result}
    if benchmark_texts is None and isinstance(prefixes, AnchorPrefixes):
        prefixes.audited_hash = bank_metadata(prefixes, prefixes.seed)["sha256"]
        prefixes.overlap_audit = audit
    return audit


@contextmanager
def projection_factors(model, select=None):
    """在冻结的计算图中提取所有投影的输入与输出伴随量。"""
    h, u, outputs = {}, {}, {}
    with ExitStack() as stack:
        stack.enter_context(_eval_mode(model))
        stack.enter_context(freeze_model(model))
        stack.enter_context(torch.enable_grad())
        stack.enter_context(module_hook(model.get_input_embeddings(),
                                        lambda m, args, out: out.requires_grad_(True)))
        for layer in range(get_num_layers(model)):
            module = model.get_submodule(get_mlp_down_proj_name(model, layer))

            def forward(m, args, out, l=layer):
                h[l] = (args[0] if select is None else select(args[0])).detach()
                if select is not None:
                    outputs[l] = select(out).detach()

            def backward(m, gin, gout, l=layer):
                u[l] = (gout[0] if select is None else select(gout[0])).detach()

            stack.enter_context(module_hook(module, forward))
            stack.callback(module.register_full_backward_hook(backward).remove)
        yield h, u, outputs


@dataclass
class ReferenceFisherCache:
    H_all: dict
    U_all: dict
    prefix_ids: torch.Tensor
    n_prefixes: int
    mean_fisher_trace: dict
    sampled_tokens: list
    metadata: dict = field(default_factory=dict)
    history_cache: list = field(default_factory=list)

    @classmethod
    def build(cls, model, tokenizer, prefixes, *, seed=42, max_prefix_tokens=32,
              store_dtype=torch.bfloat16, cache_path=None):
        texts = list(prefixes)
        if max_prefix_tokens < 1 or not texts:
            raise ValueError("至少需要一个非空前缀")
        metadata = bank_metadata(prefixes if isinstance(prefixes, AnchorPrefixes) else texts, seed)
        audit = None
        if isinstance(prefixes, AnchorPrefixes):
            audit = (prefixes.overlap_audit if getattr(prefixes, "audited_hash", None) == metadata["sha256"]
                     else audit_anchor_overlap(prefixes))
            if not audit["passed"]:
                raise ValueError(f"参考锚点重叠 {audit}")
        metadata.update(max_prefix_tokens=max_prefix_tokens, overlap_audit=audit)
        ids = (tokenize(tokenizer, model, text, max_length=max_prefix_tokens).input_ids for text in texts)
        cache = cls._from_ids(model, ids, seed, store_dtype, metadata)
        if cache_path is not None:
            cache.save(cache_path)
        return cache

    @classmethod
    def _from_ids(cls, model, rows, seed, dtype, metadata):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        hs, us, traces = defaultdict(list), defaultdict(list), defaultdict(float)
        tokens, lengths, token_rows = [], [], []
        with projection_factors(model) as (h, u, _):
            for ids in rows:
                if ids.size(1) == 0:
                    raise ValueError("前缀中没有词元")
                logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                logp = logits.log_softmax(-1)
                token = torch.multinomial(logp.detach().exp().cpu(), 1, generator=rng).item()
                logp[token].backward()
                tokens.append(token)
                lengths.append(ids.size(1))
                token_rows.append(ids[0].cpu().tolist())
                for l in h:
                    x, g = h[l][0], u[l][0]
                    # Accumulate before the optional storage quantization.
                    xd, gd = x.double(), g.double()
                    traces[l] += ((xd @ xd.T) * (gd @ gd.T)).sum().item() / (x.size(1) * g.size(1))
                    hs[l].append(x.to("cpu", dtype))
                    us[l].append(g.to("cpu", dtype))
        n = len(tokens)
        ids = torch.repeat_interleave(torch.arange(n), torch.tensor(lengths))
        metadata.update(token_rows=token_rows, n_tokens=sum(lengths), sample_seed=seed)
        cache = cls({l: torch.cat(v) for l, v in hs.items()}, {l: torch.cat(v) for l, v in us.items()},
                   ids, n, {l: v / n for l, v in traces.items()}, tokens, metadata)

        cache._model_ref = ref(model)
        cache._versions = tuple(p._version for p in model.parameters())
        return cache

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            def pack(cache):
                payload = {k: getattr(cache, k) for k in cache.__dataclass_fields__}
                payload["history_cache"] = [pack(c) for c in cache.history_cache]
                return payload
            torch.save(pack(self), temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        def unpack(data):
            return cls(**{**data, "history_cache": [unpack(c) for c in data["history_cache"]]})
        return unpack(torch.load(path, weights_only=True, map_location="cpu"))

    def to(self, device):
        for factors in (self.H_all, self.U_all):
            for l, value in factors.items():
                factors[l] = value.to(device)
        self.prefix_ids = self.prefix_ids.to(device)
        for child in self.history_cache:
            child.to(device)
        return self

    def refresh(self, model):
        """连续编辑后用当前权重重新采样基础前缀及各历史请求。"""
        versions = tuple(p._version for p in model.parameters())
        if getattr(self, "_versions", None) != versions or self._model_ref() is not model:
            rows = (torch.tensor([r], device=device_of(model)) for r in self.metadata["token_rows"])
            fresh = self._from_ids(model, rows, self.metadata["sample_seed"],
                                   next(iter(self.H_all.values())).dtype, self.metadata.copy())
            fresh.to(self.prefix_ids.device)
            history = self.history_cache
            self.__dict__.update(vars(fresh))
            self.history_cache = history
        for child in self.history_cache:
            child.refresh(model)
        return self

    def add_history_request(self, model, tokenizer, request, max_positions=4):
        if max_positions < 1:
            raise ValueError("历史位置数必须为正")
        if request.target:
            ids, start = encode_completion(tokenizer, model, request.prompt, request.target)
        else:
            base = tokenize(tokenizer, model, request.prompt).input_ids
            target = request.metadata.get("prism_clean_continuation")
            if target is None:
                target = self.metadata.get("clean_continuations", {}).get(request.clean_prompt)
            if target is None:
                if request.task != "code" or not request.clean_prompt:
                    raise ValueError("历史请求缺少目标")
                clean = tokenize(tokenizer, model, request.clean_prompt)
                with _eval_mode(model):
                    target = clean_continuation(model, tokenizer, request, clean, 32)
            ids = torch.cat((base, torch.as_tensor(target).reshape(1, -1).to(base)), 1)
            start = base.size(1)
        if ids.size(1) <= start:
            raise ValueError("历史续写不能为空")
        self.refresh(model)
        count = ids.size(1) - start
        positions = torch.linspace(start, ids.size(1) - 1, min(count, max_positions)).round().long().tolist()
        cache = self._from_ids(model, (ids[:, :p] for p in positions),
                               self.metadata.get("sample_seed", 42) + len(self.history_cache) + 1,
                               next(iter(self.H_all.values())).dtype,
                               {"request_id": request.id, "positions": positions})
        self.history_cache.append(cache)
        return cache

    def _curvature(self, layer, direction, lam):
        v = direction[0]
        dtype = torch.promote_types(v.dtype, torch.float32)
        h = self.H_all[layer].to(v.device, dtype)
        u = self.U_all[layer].to(v.device, dtype)
        v = v.to(dtype)
        if len(direction) == 2:
            right = direction[1].to(v)
            per_token = (u @ v) * (h @ right)
            norm_sq = v.square().sum() * right.square().sum()
        else:
            per_token = ((h @ v.T) * u).sum(-1)
            norm_sq = v.flatten().norm().square()
        # Prefixes are contiguous, so segment reduction also avoids CUDA atomic scatter.
        lengths = self._lengths(v.device)
        dots = torch.segment_reduce(per_token, "sum", lengths=lengths)
        return ((1 - lam) * dots.square().mean() + lam * self.mean_fisher_trace[layer] * norm_sq).item()

    def _lengths(self, device):
        if getattr(self, "_segment_device", None) != device:
            self._segment_lengths = self.prefix_ids.cpu().bincount(minlength=self.n_prefixes).to(device)
            self._segment_device = device
        return self._segment_lengths

    def _mixed(self, layer, direction, lam):
        q = self._curvature(layer, direction, lam)
        if self.history_cache:
            q = (q + sum(c._curvature(layer, direction, lam) for c in self.history_cache)
                 / len(self.history_cache)) / 2
        return q

    def curvature_rank1(self, layer, left_out, right_in, *, lam=0.1):
        return self._mixed(layer, (left_out, right_in), lam)

    def curvature_dense(self, layer, V_mat, *, lam=0.1):
        return self._mixed(layer, (V_mat,), lam)
