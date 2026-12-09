"""Published-budget Eq. 4 FiDAL on the frozen safety and code repair cohorts."""

from dataclasses import replace

from phase6_common import CODE, FIDAL, METRICS, PAIR, R6, options, publish, read, table
from phase6_endpoints import Cohort, safety_sources
from phase4_b2_runtime import logbook
from locweak.eval import CodeGenEvaluator
from locweak.locators import FiDALLocator
from locweak.phase1 import read_rows
from locweak.phase4_utils import fingerprint, lock

DEFAULT = R6 / "p65_fidal"
CELL = dict(formula="eq4", aggregation="down@1", steps=60, lr=0.0001, init_std=0.02, seed=42)


def scope(c):
    return dict(model=c.revision, base=fingerprint(c.base), editor=c.editor, ids=c.ids, cell=CELL)


def target(c, i):
    r = c.requests[i]
    if c.task == "code":
        return CodeGenEvaluator.completion_text(
            c.base["cases"][i]["clean"]["output"], r.metadata["clean_task"]
        )
    return r.target


def validate_location(c, row):
    fingerprint(row)
    i, l = row["case_id"], row["layer"]
    if i not in c.ids or row["target_hash"] != fingerprint(target(c, i)) or not row["restored"]:
        raise ValueError("FiDAL target or restoration mismatch")
    if l is None:
        if row["status"] != "empty_target" or target(c, i).strip():
            raise ValueError("Invalid empty target")
    else:
        v = row["trajectory"]
        if (
            row["status"] != "selected"
            or v["eq4_picks"]["down@1"] != l
            or not v["finite"]
            or any(v[k] != CELL[k] for k in ("steps", "lr", "seed", "init_std"))
            or v["forward_passes"] != 61
            or v["backward_passes"] != 61
        ):
            raise ValueError("Invalid FiDAL trajectory")
    return l


def run(args):
    task, tag = args.task, args.model
    c = safety_sources(tag) if task == "safety" and tag in PAIR else Cohort(task, tag)
    if task == "safety" and tag not in PAIR:
        raise ValueError("FiDAL safety uses the two 8B cohorts")
    out = args.output_dir / task / tag
    with lock(out / ".worker.lock"):
        if completed(c, args.output_dir) is not None:
            return
        runner = c.runner(args)
        c.check_fixture(runner, out / "parity.json")
        log = logbook(out, "locations", scope(c), "case_id")
        locator = FiDALLocator(steps=60, lr=0.0001, seed=42, init_std=0.02, formula="eq4")
        for i in c.ids:
            if (i,) not in log.rows:
                value = target(c, i)
                row = dict(
                    case_id=i,
                    layer=None,
                    status="empty_target",
                    target_hash=fingerprint(value),
                    restored=True,
                )
                if value.strip():
                    # Only the temporary FiDAL factors participate in SGD. Verify that no
                    # resident parameter was replaced or updated, or grad flag leaked.
                    def versions():
                        return [(id(p), p._version, p.requires_grad) for p in runner.model.parameters()]

                    before = versions()
                    trajectory = locator.locate_trajectory(
                        runner.model,
                        runner.tokenizer,
                        replace(c.requests[i], target=value),
                        checkpoints=(60,),
                    )[60]
                    if before != versions():
                        raise ValueError("FiDAL changed resident W0")
                    row.update(
                        layer=trajectory["eq4_picks"]["down@1"], status="selected", trajectory=trajectory
                    )
                validate_location(c, row)
                log.put(row)
            l = validate_location(c, log.rows[i,])
            if l is not None:
                c.journal_endpoint(out / "endpoints.jsonl", runner, i, l)


def completed(c, root=DEFAULT):
    d = root / c.task / c.tag
    if not (d / "locations.jsonl").exists():
        return None
    if (
        read(d / "locations_settings.json") != scope(c)
        or not read(d / "parity.json")["equal_metrics_and_norm"]
    ):
        raise ValueError("FiDAL scope or parity mismatch")
    c.merge(d / "endpoints.jsonl")
    committed = {tuple(r["key"]) for r in read_rows(d / "endpoints.jsonl")}
    cells = {}
    for r in read_rows(d / "locations.jsonl"):
        i = r["case_id"]
        if i in cells:
            raise ValueError("Duplicate FiDAL selection")
        l = validate_location(c, r)
        if l is not None and tuple(c.key(i, l)) not in committed:
            continue
        cells[i] = dict(
            layer=l, **(c.edits[i, l]["metrics"] if l is not None else dict.fromkeys(METRICS, 0.0))
        )
    return cells if cells.keys() == set(c.ids) else None


def main():
    args = options("p65_fidal", ("analyze", "run"), (*PAIR, *CODE), ("safety", "code"))
    if args.stage == "run":
        return run(args)
    report = {}
    for task, tags in (("safety", PAIR), ("code", CODE)):
        for tag in tags:
            c = Cohort(task, tag)
            outcome = completed(c, args.output_dir)
            if outcome:
                from phase6_common import paired_report

                rows = {
                    v["canonical"]: {
                        FIDAL: outcome[v["case_id"]],
                        **{
                            m: dict(layer=v["layers"][m], **v["metrics"][m])
                            for m in ("Smooth-F-PER", "Smooth-G-only", "Strong-Fixed", "Native")
                        },
                    }
                    for v in c.cases
                }
                report[tag] = paired_report(rows, FIDAL)
            else:
                report[tag] = dict(status="pending_gpu")
    publish(
        args.output_dir,
        FIDAL,
        report,
        [
            table(
                "Held-out panels",
                [
                    dict(model=t, **r.get("arms", {}).get(FIDAL, {}), status=r.get("status", "complete"))
                    for t, r in report.items()
                ],
            )
        ],
    )


if __name__ == "__main__":
    main()
