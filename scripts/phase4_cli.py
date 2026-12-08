"""Select the physical device before importing Torch, including spawned screen workers."""
import argparse
from contextlib import contextmanager
import os


def bind_requested_gpu():
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--gpu", type=int, choices=(4, 5))
    args, _ = early.parse_known_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)


@contextmanager
def spawn_on_gpu(gpu):
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES")
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", required=True, choices=["llama3.1", "qwen3-8b"])
    p.add_argument("--gpu", type=int, required=True, choices=[4, 5])
    return p
