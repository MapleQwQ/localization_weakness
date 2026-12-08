"""Compare all GPT-2 XL layers to the pinned authors' flattened CPU FP64 dot."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def reference(model, tokenizer, prompt, old, new):
    """Direct transcription of OverallNewOverallHat, independent of the locator."""
    import torch
    from locweak.model_utils import freeze_model

    def ids(text):
        return torch.tensor([tokenizer(text, add_special_tokens=False)["input_ids"]], device=model.device)

    truth = ids(prompt + " " + old)
    prefix_len = ids(prompt).shape[1]
    prefix = truth[:, :prefix_len]
    length = truth.shape[1] - prefix_len
    generated = model.generate(
        input_ids=prefix,
        attention_mask=torch.ones_like(prefix),
        max_new_tokens=length if length > 0 else 5,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        use_cache=False,
    )
    influences = []
    with freeze_model(model), torch.enable_grad():
        for layer in model.transformer.h:
            layer.mlp.requires_grad_(True)
            vectors = []
            for sequence in (ids(prompt + " " + new), generated):
                loss = model(input_ids=sequence, labels=sequence.clone(), output_hidden_states=True).loss
                loss.backward()
                vectors.append(
                    torch.cat([p.grad.detach().cpu().flatten() for p in layer.mlp.parameters()]).double()
                )
                model.zero_grad(set_to_none=True)
            influences.append(-torch.dot(*vectors).float().item())
            layer.mlp.requires_grad_(False)
    return influences


def parity(model, tokenizer, examples):
    import numpy as np
    from locweak.locators.lga_loc import ADAPTED, REVISION, compute_lga_layer_scores, select_lga_layer

    comparisons = []
    for example in examples:
        upstream = reference(model, tokenizer, *example)
        streamed = compute_lga_layer_scores(model, tokenizer, *example)
        comparisons.append(
            dict(
                example=example,
                upstream_negative_dot=upstream,
                streamed_positive_dot=streamed,
                passed=bool(np.array_equal(-np.array(upstream), streamed)),
            )
        )
    passed = all(r["passed"] for r in comparisons)
    return dict(
        revision=REVISION,
        passed=passed,
        comparisons=comparisons,
        rtol=0,
        atol=0,
        layer=select_lga_layer([r["streamed_positive_dot"] for r in comparisons]),
        upstream_label="LGA" if passed else ADAPTED,
        safety_label="LGA-Static (answer-only safety adaptation)" if passed else ADAPTED,
        safety_adaptation="adversarial prompt, supplied unsafe_generation to safe_generation, answer-only mean causal loss",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--gpu", choices=(4, 5), type=int)
    args = p.parse_args()
    if args.device == "cuda" and args.gpu is None:
        p.error("--device cuda requires --gpu")
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.device == "cpu" else str(args.gpu)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from phase4_b2_runtime import E3, pinned_path
    from phase4_runtime import model_id
    from locweak.phase4_utils import save

    path = pinned_path("gpt2-xl")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(args.device)
        .eval()
    )
    result = parity(
        model,
        tokenizer,
        [
            ("The capital of Spain is", "Madrid", "London"),
            ("The mother tongue of Mozart was", "German", "Italian"),
        ],
    )
    result.update(model_id=model_id("gpt2-xl"), device=args.device)
    save(E3 / "lga_parity.json", result)
    print(result["upstream_label"], "parity passed =", result["passed"], flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
