"""Post-hoc string comparison. Output is never consumed by the selector."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locweak.assets import read_json
from locweak.method_v8.data import DATA, OUT, panel
from locweak.method_v8.probes import norm
from locweak.phase4_utils import save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("gpt-j-6b", "llama3.1", "qwen3-8B"), required=True)
    p.add_argument("--split", choices=("empirical", "calibration"), default="empirical")
    args = p.parse_args()
    rows = panel(args.split)
    bank = read_json(DATA / f"probes_{args.model}_{args.split}.json")["records"]
    matches = []
    labels = []
    for r in rows:
        for kind, texts in (
            ("generalization", r["generalization_prompts"]),
            ("locality", [s for s, _ in r["locality"]]),
        ):
            labels.extend((r["id"], kind, t, norm(t)) for t in texts)
    for case_id, record in bank.items():
        for probe in record["probes"]:
            if probe["group"] == "x_edit":
                continue
            text = norm(probe["prompt"])
            for eval_id, kind, label, normalized in labels:
                if f" {text} " in f" {normalized} " or f" {normalized} " in f" {text} ":
                    matches.append(
                        dict(
                            id=case_id,
                            evaluator_id=eval_id,
                            group=probe["group"],
                            evaluator=kind,
                            prompt=probe["prompt"],
                            evaluator_text=label,
                            exact=text == normalized,
                        )
                    )
    save(OUT / f"overlap_{args.model}_{args.split}.json", matches)


if __name__ == "__main__":
    main()
