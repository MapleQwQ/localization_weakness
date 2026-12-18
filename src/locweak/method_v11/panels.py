"""Frozen development panels. Strip evaluator fields at the data boundary."""
from dataclasses import dataclass
from types import MappingProxyType

from ..method_v9 import data

FRESH_20_EMP10 = ["4593", "1756", "14270", "13365", "7623", "18049", "8528", "13634", "18521", "6834"]
FRESH_20_HIST10 = ["21791", "9626", "20345", "15883", "9902", "20711", "9613", "9352", "18955", "5189"]
FRESH_20_IDS = FRESH_20_EMP10 + FRESH_20_HIST10
PILOT_20_IDS = list(data.PILOT_20_IDS)
# Distinct Pmin negative source IDs in the frozen Phase 10 bank, excluding CAL20.
ROUND2_DONOR_IDS = [
    "84", "517", "846", "1059", "1061", "1422", "1676", "2467", "3171", "3753", "3881",
    "4397", "6129", "8213", "8996", "10443", "10771", "13213", "14922", "16571", "17945", "21411",
]


@dataclass(frozen=True)
class Fact:
    id: str
    subject: str
    relation_id: str
    prompt: str
    target: str
    original_target: str


def _authorized():
    splits = data.load_splits()
    groups = [{r["id"] for r in splits[k]} for k in data.SOURCES]
    facts = {r["id"]: Fact(r["id"], r["subject"], r["metadata"]["relation_id"],
                           r["prompt"], r["target"], r["original_target"])
             for k in data.SOURCES for r in splits[k]}
    if (list(map(len, groups)) != [20, 50, 50] or len(facts) != 120
            or len({r.subject.casefold() for r in facts.values()}) != 120):
        raise ValueError("Expected 120 distinct authorized subjects")
    return MappingProxyType(facts), *groups


FACTS, _cal, _emp, _hist = _authorized()
CAL_20_IDS = sorted(_cal, key=int)
DEV_80_IDS = sorted((_emp | _hist) - set(PILOT_20_IDS), key=int)
REP_60_IDS = sorted(set(DEV_80_IDS) - set(FRESH_20_IDS), key=int)
REP_38_NON_DONOR_IDS = sorted(set(REP_60_IDS) - set(ROUND2_DONOR_IDS), key=int)
if not (len(DEV_80_IDS) == 80 and len(REP_60_IDS) == 60 and len(REP_38_NON_DONOR_IDS) == 38
        and set(FRESH_20_EMP10) <= _emp and set(FRESH_20_HIST10) <= _hist
        and set(FRESH_20_IDS) <= set(DEV_80_IDS)
        and set(FRESH_20_IDS).isdisjoint(_cal | set(PILOT_20_IDS) | set(ROUND2_DONOR_IDS))
        and len(set(ROUND2_DONOR_IDS)) == 22 and set(ROUND2_DONOR_IDS) <= set(REP_60_IDS)):
    raise ValueError("Invalid frozen panel or donor overlap")

PANELS = dict(fresh20=FRESH_20_IDS, rep60=REP_60_IDS, dev80=DEV_80_IDS, pilot20=PILOT_20_IDS)
