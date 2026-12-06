"""双独立三域参考序列与全词表条件分布缓存。"""

from dataclasses import dataclass, replace
import math
import random
from time import perf_counter

import torch

from ..model_utils import device_of
from .anchor_bank import AnchorPrefixes, _eval_mode, audit_anchor_overlap, bank_metadata


# 每行是一个模板族；同族的两个实例使用不同的名称与数值。
_FAMILIES = {
    "estimation_r2": (
        ("{w} pinned the amber timetable beside kiln {n}.",
         "Before sunrise, a cart from {w} delivered {n} porcelain bells.",
         "The harbor clerk entered {w} under berth {n} in violet ink.",
         "Inside locker {n} lay a faded sketch signed by {w}."),
        ("A spool holds {n} coils. Unwind {k} coils. How many remain?",
         "Ticket {n} precedes the brass ticket by {k} places. Find its successor's number.",
         "Each tray carries {k} pears. Count the pears across {n} trays.",
         "A dial repeats every {k} ticks. Find the phase at tick {n}."),
        ("def etch_{w}(mica):\n    return mica.bit_length() + {n}",
         "def braid_{w}(twine):\n    yield from twine[{k}::-1]",
         "def tint_{w}(umber):\n    umber.setdefault({n}, []).append({k})",
         "def notch_{w}(cedar):\n    while cedar & {k}:\n        cedar >>= 1\n    return cedar"),
    ),
    "audit_r2": (
        ("On platform {n}, {w} waited for a shipment of indigo.",
         "Rain erased {n} chalk figures from the observatory at {w}.",
         "A note addressed to {w} requested {n} lengths of linen.",
         "When the curtain rose, {w} counted {n} carved masks."),
        ("Two ropes measure {n} and {k} cubits. Find their combined reach.",
         "If lamp {n} is lit then gate {k} opens. The gate stays shut. Infer the lamp state.",
         "A parcel weighs twice {k} stones plus {n} ounces. Identify the doubled unit.",
         "Between mileposts {k} and {n}, how far does the scout travel?"),
        ("def veil_{w}(gauze):\n    return divmod({n}, abs(gauze) + 1)",
         "def chime_{w}(pewter):\n    assert pewter != {k}\n    return -pewter",
         "def ferry_{w}(agate):\n    try:\n        return agate.pop()\n    except IndexError:\n        return {n}",
         "def mark_{w}(sable):\n    match sable:\n        case [{k}, *quills]:\n            return quills"),
    ),
}
_NAMES = {"estimation_r2": ("Ovrel", "Kethra", "Sindal", "Ymber", "Javra", "Feln", "Gorim", "Cevra"),
          "audit_r2": ("Paldor", "Xirune", "Heska", "Belvor", "Nymet", "Ussil", "Torvi", "Dazek")}


def generate_r2_reference_bank(bank_name: str, seed: int = 42):
    if bank_name not in _FAMILIES:
        raise ValueError(f"未知参考库 {bank_name}")
    rng = random.Random(f"{bank_name}/{seed}")
    bank = AnchorPrefixes([], bank_name, seed)
    bank.domains, bank.families = [], []
    for domain, templates in enumerate(_FAMILIES[bank_name]):
        names = rng.sample(_NAMES[bank_name], 8)
        numbers = rng.sample(range(12, 98), 8)
        for i, name in enumerate(names):
            bank.append(templates[i // 2].format(w=name, n=numbers[i], k=rng.randrange(2, 9)))
            bank.domains.append(domain)
            bank.families.append((bank_name, domain, i // 2))
    return bank


def audit_r2_banks(est_bank, aud_bank):
    inter = audit_anchor_overlap(est_bank, {"audit_r2": aud_bank})
    assets = {bank.bank_name: audit_anchor_overlap(bank) for bank in (est_bank, aud_bank)}
    result = dict(passed=inter["passed"] and all(row["passed"] for row in assets.values()),
                  inter_bank=inter, benchmarks=assets,
                  hashes={b.bank_name: bank_metadata(b, b.seed)["sha256"] for b in (est_bank, aud_bank)})
    for bank in (est_bank, aud_bank):
        bank.r2_audit = result
        bank.r2_hash = bank_metadata(bank, bank.seed)["sha256"]
    return result


@dataclass
class ExactReferenceKLCache:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    domains: tuple
    base_log_probs: list
    cache_bytes: int
    build_time_s: float
    metadata: dict
    peak_cache_bytes: int = 0
    on_device: bool = False
    blocks: tuple = ()

    @classmethod
    @torch.no_grad()
    def build(cls, model, tokenizer, bank, *, max_length=32, batch_size=8, keep_on_device: bool = False):
        start = perf_counter()
        if not 2 <= max_length <= 32 or batch_size < 1:
            raise ValueError("参考长度须在 2 至 32 之间，批大小须为正")
        meta = bank_metadata(bank, bank.seed)
        if getattr(bank, "r2_hash", None) != meta["sha256"]:
            other = generate_r2_reference_bank(
                "audit_r2" if bank.bank_name == "estimation_r2" else "estimation_r2", bank.seed)
            pair = (bank, other) if bank.bank_name == "estimation_r2" else (other, bank)
            audit_r2_banks(*pair)
        if not bank.r2_audit["passed"]:
            raise ValueError(f"参考库重叠：{bank.r2_audit}")
        encoded = tokenizer(list(bank), padding=True, padding_side="right", truncation=True,
                            max_length=max_length, add_special_tokens=True, return_tensors="pt")
        ids, mask = encoded.input_ids.cpu(), encoded.attention_mask.bool().cpu()
        if (mask.sum(1) < 2).any() or (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("每条参考序列至少需要一个有效预测位置，并须右填充")
        domains = tuple(bank.domains)
        if len(domains) != len(ids) or set(domains) != {0, 1, 2}:
            raise ValueError("每条参考序列须属于三个指定域之一")
        meta.update(overlap_audit=bank.r2_audit, max_length=max_length, padding_side="right",
                    add_special_tokens=True, bos_token_id=tokenizer.bos_token_id,
                    eos_token_id=tokenizer.eos_token_id, truncation_side=tokenizer.truncation_side)
        cache = cls(ids, mask, domains, [], 0, 0., meta)
        if keep_on_device:
            cache.input_ids = ids.to(device_of(model))
            cache.attention_mask = mask.to(device_of(model))
        with _eval_mode(model):
            for i in range(0, len(ids), batch_size):
                packed = cache._log_probs(model, i, batch_size)
                if not keep_on_device:
                    packed = packed.cpu()
                if not packed.isfinite().all():
                    raise FloatingPointError("基线参考分布含非有限值")
                lengths = cache._valid(i, batch_size).sum(1).tolist()
                cache.base_log_probs.extend(packed.split(lengths))
        cache.cache_bytes = sum(t.numel() * t.element_size() for t in [ids, mask, *cache.base_log_probs])
        cache.peak_cache_bytes = cache.cache_bytes
        if keep_on_device:
            cache = cache.to_device(device_of(model))
        cache.metadata.update(peak_cache_bytes=cache.peak_cache_bytes, on_device=cache.on_device)
        cache.build_time_s = perf_counter() - start
        return cache

    def to_device(self, device):
        """返回设备端分块副本；每条序列是对应预置块的视图。"""
        device = torch.device(device)
        if self.on_device and self.input_ids.device == device:
            return self
        blocks, rows = [], []
        # 统计快照、预置块与拼接暂存同时占用的张量字节数，不含模型前向工作区。
        resident = peak = self.cache_bytes
        for i in range(0, len(self.domains), 4):
            part = self.base_log_probs[i:i + 4]
            joined = torch.cat(part)
            block = joined.to(device)
            size = block.numel() * block.element_size()
            resident += size
            peak = max(peak, resident + (size if joined.device != block.device else 0))
            blocks.append(block)
            rows.extend(block.split([len(row) for row in part]))
            del joined
        ids, mask = self.input_ids.to(device), self.attention_mask.to(device)
        if ids.device != self.input_ids.device:
            resident += ids.numel() * ids.element_size() + mask.numel() * mask.element_size()
        peak = max(resident, peak)
        return replace(self, input_ids=ids, attention_mask=mask, base_log_probs=rows, blocks=tuple(blocks),
                       on_device=True, peak_cache_bytes=peak,
                       metadata={**self.metadata, "on_device": True, "peak_cache_bytes": peak})

    def _valid(self, i, n):
        mask = self.attention_mask[i:i+n]
        return mask[:, :-1] & mask[:, 1:]

    def _log_probs(self, model, i, n):
        device = device_of(model)
        logits = model(input_ids=self.input_ids[i:i+n].to(device),
                       attention_mask=self.attention_mask[i:i+n].to(device), use_cache=False).logits
        return logits[:, :-1][self._valid(i, n).to(device)].float().log_softmax(-1)

    @torch.no_grad()
    def compute_kl(self, model, *, chunk_size=4) -> float:
        if chunk_size < 1:
            raise ValueError("参考分块大小须为正")
        start = perf_counter()
        means = [[], [], []]
        with _eval_mode(model):
            blocks = None
            if self.on_device and device_of(model) == self.input_ids.device:
                if chunk_size == 4:
                    blocks = self.blocks
                else:
                    cache_map = getattr(self, "_chunk_blocks", None)
                    if cache_map is None:
                        cache_map = {}
                        self._chunk_blocks = cache_map
                    blocks = cache_map.get(chunk_size)
                    if blocks is None:
                        blocks = tuple(torch.cat(self.base_log_probs[j:j + chunk_size]).to(self.input_ids.device)
                                       for j in range(0, len(self.domains), chunk_size))
                        cache_map[chunk_size] = blocks
            for idx, i in enumerate(range(0, len(self.domains), chunk_size)):
                current = self._log_probs(model, i, chunk_size)
                rows = self.base_log_probs[i:i + chunk_size]
                if blocks is not None and current.device == self.input_ids.device:
                    base = blocks[idx]
                else:
                    base = torch.cat(rows).to(current.device)
                position_kl = ((base - current) * base.exp()).sum(-1)
                # 只同步一次整块的序列均值；不让长序列获得更高权重。
                seq_kl = torch.stack([t.mean() for t in position_kl.split([len(r) for r in rows])])
                for domain, value in zip(self.domains[i:i + chunk_size], seq_kl.tolist(), strict=True):
                    if not math.isfinite(value):
                        raise FloatingPointError("参考 KL 含非有限值")
                    means[domain].append(value)
                del base, current, position_kl
        self.metadata["last_kl_time_s"] = perf_counter() - start
        return max(0., sum(sum(domain) / len(domain) for domain in means) / 3)
