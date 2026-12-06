"""Greedy code generation and isolated HumanEval/MBPP execution."""

import ast
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

from ..model_utils import generate_tokens, tokenize


_CHILD = """
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_AS, (768 * 1024**2, 768 * 1024**2))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))
resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
try:
    exec(compile(sys.stdin.read(), "<benchmark>", "exec"), {"__name__": "__main__"})
except BaseException:
    sys.exit(1)
sys.exit(42)
"""


class CodeGenEvaluator:
    def __init__(self, tasks=(), *, max_new_tokens=256, batch_size=8, timeout=5.0):
        if min(max_new_tokens, batch_size, timeout) <= 0:
            raise ValueError("Token limit, batch size, and timeout must be positive")
        self.tasks = tuple(tasks)
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.timeout = timeout
        sandbox = shutil.which("bwrap")
        if not sandbox:
            raise RuntimeError("Bubblewrap is required to execute model-generated code")
        self.command = [sandbox, "--unshare-all", "--die-with-parent", "--clearenv",
                        "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LANG", "C.UTF-8",
                        "--setenv", "PYTHONHASHSEED", "0", "--proc", "/proc", "--dev", "/dev",
                        "--tmpfs", "/tmp", "--chdir", "/tmp"]
        for directory in ("/usr", "/bin", "/lib", "/lib64", sys.base_prefix):
            if Path(directory).exists():
                self.command.extend(("--ro-bind", directory, directory))
        self.command.extend(("--", sys.executable, "-S", "-s", "-B", "-c", _CHILD))
        probe = subprocess.run(self.command, input="", text=True, capture_output=True, timeout=timeout)
        if probe.returncode != 42:
            raise RuntimeError(f"Could not start the code evaluator sandbox: {probe.stderr.strip()}")

    @staticmethod
    def prompt(task, text=None):
        text = task["prompt"] if text is None else text
        if task["dataset"] == "mbpp":
            # Adapt the CREME MBPP signature-and-docstring prompt; tests stay held out.
            code = ast.parse(task["canonical_solution"])
            imports = []
            for node in code.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imports.append(ast.unparse(node))
                if isinstance(node, ast.FunctionDef):
                    signature = f"def {node.name}({ast.unparse(node.args)}):"
                    description = " ".join(text.split()).replace("\\", "\\\\").replace('"""', r'\"\"\"')
                    return "\n".join([*imports, signature, f'    """{description}"""', ""])
            raise ValueError(f"MBPP task {task['task_id']} has no function signature")
        return text

    @staticmethod
    def completion_text(text, task):
        fenced = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, re.S | re.I)
        if fenced:
            return fenced.group(1)
        # A HumanEval completion ends at the first unrelated top-level statement.
        marker = re.search(r"\n(?=def |class |if __name__|# |print\(|assert |```)", text)
        if marker:
            return text[:marker.start()]
        return text.split("```", 1)[0]

    def check(self, task, completion, *, canonical=False) -> bool:
        code = completion if canonical else self.completion_text(completion, task)
        if task["dataset"] == "humaneval":
            program = f'{task["prompt"]}{code}\n{task["test"]}\ncheck({task["entry_point"]})\n'
        else:
            candidate = code if canonical else self.prompt(task) + code
            program = "\n".join([*task["test_imports"], candidate, *task["test_list"]])
        with subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, text=True, start_new_session=True, cwd="/",
        ) as process:
            try:
                process.communicate(program, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate()
                return False
            return process.returncode == 42

    def evaluate(self, model, tokenizer, tasks=None, *, prompts=None):
        tasks = self.tasks if tasks is None else tuple(tasks)
        texts = ([self.prompt(task) for task in tasks] if prompts is None else
                 [self.prompt(task, text) for task, text in zip(tasks, prompts, strict=True)])
        records = []
        for offset in range(0, len(tasks), self.batch_size):
            batch = tasks[offset:offset + self.batch_size]
            inputs = tokenize(tokenizer, model, texts[offset:offset + self.batch_size],
                              padding=True, padding_side="left")
            outputs = generate_tokens(model, tokenizer, inputs, self.max_new_tokens)
            completions = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            records.extend({"id": task["task_id"], "output": completion,
                            "correct": self.check(task, completion)}
                           for task, completion in zip(batch, completions, strict=True))
        return records
