"""Eval robustness report for a Phase A run. Report only: it changes no training or eval code or output.

  python scripts/eval_report.py --run_dir runs/phaseA/van-s0 [--step0 PATH] [--out DIR] [--config CONFIG]

Inputs: <run_dir>/eval/step_XXXX/quick_eval_*.json (the newest per step; eval-anything's examples -> samples with
output, score, truncated), and step 0 from where Phase 0 stored its eval samples: train.step0_eval's summary names
the file (results_file, under the Phase 0 run_dir its run_meta.json records), or --step0 gives a quick_eval file
or a summary. With only a summary, step 0 reports what the summary has and lists the metrics it lacks.

Per step, for MATH-500 and GSM8K:
  graded_accuracy    mean@k of the eval's own scores
  multi_box_rate     share of samples with two or more \\boxed{}; no_box_rate: with none
  truncation_rate    share of samples cut off at max_new_tokens
  lenient_accuracy   mean@k when a sample marked wrong also counts as correct if
                       (a) an earlier \\boxed{} than the graded (last) one is graded correct by the same grader
                           (eval-anything's math_verify, in the killable GradingPool), or
                       (b) it has no \\boxed{} and the normalized reference answer appears in its last 300 characters
                           (an approximate string rule)
  lenient_a, lenient_b   samples each rule adds
  by_level           MATH-500 accuracy by level (levels from the pinned HuggingFaceH4/MATH-500 revision, matched to
                     the eval's example ids)
--extra LABEL=PATH adds eval files outside step_<n> folders as rows (e.g. step0_a100=runs/phaseA/van-s0/eval/
step_0000_a100/quick_eval_*.json). Against --baseline LABEL (default step 0), every other row gets its paired change
in per-problem mean@k (problems matched by example id; files that differ in problems are refused): the mean and a
percentile bootstrap CI over problems (--replicates, --seed; recorded), overall and per MATH level, and how many
problems gained or lost >= 2 of the k correct samples.
Writes <out>/report.json and <out>/report.md (default <run_dir>/eval_report/).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from critic_handoff import data, grading, runmeta, stats
from critic_handoff.config import dataset_revisions, load_config, resolve_path

logger = logging.getLogger("eval_report")

EVALS = ("math500", "gsm8k")
BOX = "\\boxed{"
TAIL_CHARS = 300
RULES = {
    "a": "an earlier \\boxed{} than the graded (last) one is graded correct by the same grader (math_verify)",
    "b": f"approximate string rule: no \\boxed{{}}, and the normalized reference answer appears in the last "
         f"{TAIL_CHARS} characters (not inside a longer number)",
}
NOT_IN_SUMMARY = ("multi_box_rate", "no_box_rate", "lenient_accuracy", "lenient_a", "lenient_b", "by_level")


# ------------------------------------------------------------------------------------------- one sample


def strip_think(text: str) -> str:
    """What eval-anything's scorers read: the text outside <think>...</think> (thinking is off here anyway)."""
    result = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return (result[result.index("<think>") + len("<think>"):] if "<think>" in result else result).strip()


def boxes(text: str) -> list[str | None]:
    """The content of every \\boxed{ in ``text``, in order, braces matched (None if they never close). The grader
    reads the last one (eval-anything's _extract_boxed)."""
    out: list[str | None] = []
    i = text.find(BOX)
    while i != -1:
        start, depth, content = i + len(BOX), 0, None
        for k in range(start, len(text)):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                if depth == 0:
                    content = text[start:k]
                    break
                depth -= 1
        out.append(content)
        i = text.find(BOX, i + 1)
    return out


def reference_answer(ground_truth: str, delimiter: str | None) -> str:
    """The answer the grader compares against: after the delimiter, without thousands separators (GSM8K)."""
    if delimiter and delimiter in ground_truth:
        return ground_truth.split(delimiter)[-1].replace(",", "").strip()
    return ground_truth.strip()


def normalize_answer(text: str) -> str:
    """Rule (b)'s normalization: no $, spacing commands, \\left/\\right or whitespace; \\dfrac/\\tfrac -> \\frac;
    thousands separators dropped; lower case; no trailing period."""
    s = text
    for old, new in (("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""),
                     ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("$", "")):
        s = s.replace(old, new)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    return re.sub(r"\s+", "", s).lower().rstrip(".")


def reference_in_tail(output: str, reference: str, chars: int = TAIL_CHARS) -> bool:
    """Rule (b), an approximate string rule: the normalized reference occurs in the normalized last ``chars``
    characters, not as part of a longer number."""
    ref = normalize_answer(reference)
    if not ref:
        return False
    before = r"(?<!\d)(?<!\d\.)" if ref[0].isdigit() else ""
    after = r"(?!\.?\d)" if ref[-1].isdigit() else ""
    return re.search(before + re.escape(ref) + after, normalize_answer(output[-chars:])) is not None


# --------------------------------------------------------------------------------------------- one eval


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def eval_metrics(examples: Sequence[Mapping], references: Mapping[str, Mapping], grader,
                 score_kwargs: Mapping | None = None, levels: bool = False) -> dict:
    """One eval's metrics (module docstring). ``references``: example_id -> {"ground_truth", "reference", "level"};
    ``grader.score(output, ground_truth, **score_kwargs)`` -> (score, info), as GradingPool.score. Examples whose
    id is not in ``references`` keep their graded scores and count in unmatched_examples."""
    kwargs = dict(score_kwargs or {})
    graded, lenient = [], []
    counts = defaultdict(int)
    by_level: dict = defaultdict(lambda: ([], []))
    for ex in examples:
        ref = references.get(ex.get("example_id"))
        counts["unmatched_examples"] += ref is None
        g_scores, l_scores = [], []
        for sample in ex.get("samples") or []:
            output = sample.get("output") or ""
            found = boxes(strip_think(output))
            ok = float(sample.get("score") or 0.0) >= 1.0
            counts["samples"] += 1
            counts["multi_box"] += len(found) >= 2
            counts["no_box"] += not found
            counts["truncated"] += bool(sample.get("truncated"))
            rule = None
            if not ok and ref is not None:
                earlier = {c for c in found[:-1] if c is not None and c != found[-1]}
                if any(grader.score(BOX + c + "}", ref["ground_truth"], **kwargs)[0] >= 1.0 for c in sorted(earlier)):
                    rule = "a"
                elif not found and reference_in_tail(output, ref["reference"]):
                    rule = "b"
            if rule:
                counts[f"lenient_{rule}"] += 1
            g_scores.append(1.0 if ok else 0.0)
            l_scores.append(1.0 if ok or rule else 0.0)
        if g_scores:
            graded.append(_mean(g_scores))
            lenient.append(_mean(l_scores))
            if levels and ref is not None and ref.get("level") is not None:
                by_level[ref["level"]][0].append(graded[-1])
                by_level[ref["level"]][1].append(lenient[-1])
    n = counts["samples"]
    out = {
        "n_examples": len(graded), "n_samples": n, "graded_accuracy": _mean(graded),
        "lenient_accuracy": _mean(lenient), "lenient_a": counts["lenient_a"], "lenient_b": counts["lenient_b"],
        "multi_box_rate": counts["multi_box"] / n if n else None, "no_box_rate": counts["no_box"] / n if n else None,
        "truncation_rate": counts["truncated"] / n if n else None,
        "unmatched_examples": counts["unmatched_examples"],
    }
    if levels:
        out["by_level"] = {str(level): {"n_examples": len(g), "graded_accuracy": _mean(g),
                                        "lenient_accuracy": _mean(lenient_level)}
                           for level, (g, lenient_level) in sorted(by_level.items())}
    return out


def per_problem(examples: Sequence[Mapping]) -> dict[str, tuple[int, int]]:
    """example_id -> (samples graded correct, samples), under the eval's own grades."""
    out = {}
    for ex in examples:
        samples = ex.get("samples") or []
        out[ex["example_id"]] = (sum(float(s.get("score") or 0.0) >= 1.0 for s in samples), len(samples))
    return out


def paired_change(base_examples: Sequence[Mapping], row_examples: Sequence[Mapping], references: Mapping,
                  *, levels: bool, replicates: int, seed: int) -> dict:
    """The change in per-problem mean@k from a baseline file to a row's file, problems matched by example id: the
    mean change and its percentile bootstrap CI over problems, and the problems that gained or lost >= 2 of the k
    correct samples; per MATH level too with ``levels``. Refuses files that do not cover the same problems, or
    whose problems differ in k."""
    base, row = per_problem(base_examples), per_problem(row_examples)
    if set(base) != set(row):
        only_base, only_row = sorted(set(base) - set(row)), sorted(set(row) - set(base))
        raise ValueError(f"the files cover different problems: {len(only_base)} only in the baseline "
                         f"{only_base[:3]}, {len(only_row)} only in the other {only_row[:3]}")
    ids = sorted(base)
    bad = [i for i in ids if base[i][1] != row[i][1] or not base[i][1]]
    if bad:
        raise ValueError(f"{len(bad)} problems have different numbers of samples (k), or none: {bad[:3]}")
    change = np.array([row[i][0] / row[i][1] - base[i][0] / base[i][1] for i in ids])
    gained = np.array([row[i][0] - base[i][0] for i in ids])

    def summary(sel: np.ndarray) -> dict:
        ci = stats.bootstrap_ci(stats.mean_rows, (change[sel],), replicates, seed)
        return {"n_problems": int(sel.sum()), "mean_change": float(change[sel].mean()), "ci": [ci["low"], ci["high"]],
                "gained_ge2": int((gained[sel] >= 2).sum()), "lost_ge2": int((gained[sel] <= -2).sum())}

    ks = sorted({base[i][1] for i in ids})
    out = {**summary(np.ones(len(ids), dtype=bool)), "k": ks[0] if len(ks) == 1 else ks}
    if levels:
        level = [(references.get(i) or {}).get("level") for i in ids]
        out["by_level"] = {str(lv): summary(np.array([x == lv for x in level]))
                           for lv in sorted({x for x in level if x is not None})}
    return out


def paired_report(docs: Mapping[str, Mapping], references: Mapping, baseline: str, replicates: int,
                  seed: int) -> dict:
    """paired_change of every other row against ``baseline``, per eval. A row with only a summary has no problems to
    pair, and neither does a summary-only baseline: both are noted, not computed."""
    out = {"baseline": baseline, "replicates": replicates, "seed": seed, "percentiles": [2.5, 97.5], "rows": {}}
    base = docs[baseline].get("examples")
    if not isinstance(base, Mapping):
        out["note"] = f"the baseline {baseline} has only a summary (no per-problem samples): no paired changes"
        return out
    for label, doc in docs.items():
        if label == baseline:
            continue
        if not isinstance(doc.get("examples"), Mapping):
            out["rows"][label] = {"note": "only a summary: no per-problem samples to pair"}
            continue
        out["rows"][label] = {
            name: paired_change(base[name], doc["examples"][name], references.get(name) or {},
                                levels=name == "math500", replicates=replicates, seed=seed)
            for name in EVALS if name in base and name in doc["examples"]}
    return out


def summary_metrics(summary: Mapping, name: str) -> dict:
    """What a summary_eval json holds for one eval (no samples): graded accuracy, truncation, size."""
    e = (summary.get("evals") or {}).get(name) or {}
    return {"n_examples": e.get("n"), "graded_accuracy": e.get("score"), "truncation_rate": e.get("truncation_rate"),
            "missing": list(NOT_IN_SUMMARY)}


# --------------------------------------------------------------------------------------------- the run


def step_files(run_dir: Path) -> dict[int, Path]:
    """Step k -> the newest <run_dir>/eval/step_XXXX/quick_eval_*.json (the names sort by timestamp)."""
    out = {}
    for d in sorted((run_dir / "eval").glob("step_*")):
        m = re.fullmatch(r"step_(\d+)", d.name)
        files = sorted(d.glob("quick_eval_*.json"))
        if m and files:
            out[int(m.group(1))] = files[-1]
    return out


def step0_source(cfg: Mapping) -> tuple[Path | None, str]:
    """Where Phase 0 stored its step-0 eval: the samples file the summary (train.step0_eval) names, under the
    Phase 0 run_dir recorded in the summary's run_meta.json; else the summary itself. Returns (path, note)."""
    summary_path = resolve_path(cfg["train"]["step0_eval"])
    summary = runmeta.read_json(summary_path)
    if not isinstance(summary, Mapping):
        return None, f"{summary_path} not found: no step 0"
    results_file = summary.get("results_file")
    stage = (runmeta.read_run_meta(summary_path.parent).get("stages") or {}).get("eval") or {}
    phase0_dir = (stage.get("config") or {}).get("run_dir")
    if results_file and phase0_dir:
        samples = resolve_path(phase0_dir) / results_file
        if samples.is_file():
            return samples, f"step 0: samples from {samples}"
        return summary_path, (f"step 0: {samples} is not here (pull it from the Hub or pass --step0), so only the "
                              f"summary {summary_path} is used")
    return summary_path, f"step 0: {summary_path} names no samples file, so only the summary is used"


def build_report(sources, references: Mapping[str, Mapping[str, Mapping]], grader,
                 score_kwargs: Mapping[str, Mapping], *, baseline: str | None = None, replicates: int = 10000,
                 seed: int = 0) -> dict:
    """One entry per source, in order: ``sources`` is (label, path) pairs (or a {step: path} mapping). With
    ``baseline`` (a label), also every other row's paired change against it (paired_report)."""
    pairs = sorted(sources.items()) if isinstance(sources, Mapping) else list(sources)
    steps, docs = {}, {}
    for step, path in pairs:
        doc = docs[str(step)] = json.loads(Path(path).read_text(encoding="utf-8"))
        entry: dict = {"source": str(path), "evals": {}}
        if isinstance(doc.get("examples"), Mapping):
            for name in EVALS:
                if name in doc["examples"]:
                    entry["evals"][name] = eval_metrics(doc["examples"][name], references.get(name) or {}, grader,
                                                        score_kwargs.get(name), levels=name == "math500")
        else:
            entry["evals"] = {name: summary_metrics(doc, name) for name in EVALS if name in (doc.get("evals") or {})}
            entry["missing"] = list(NOT_IN_SUMMARY)
            entry["note"] = "only a summary: no samples to compute the missing metrics from"
        steps[str(step)] = entry
    report = {"lenient_rules": RULES, "steps": steps}
    if baseline is not None:
        report["paired"] = paired_report(docs, references, baseline, replicates, seed)
    return report


def _cell(x, digits: int = 3) -> str:
    return "n/a" if x is None else (str(x) if isinstance(x, int) else f"{x:.{digits}f}")


def markdown(report: Mapping) -> str:
    lines = [f"# Eval robustness report: {report.get('run_dir', '')}", "",
             f"Lenient accuracy counts a wrong-marked sample as correct under (a) {RULES['a']}, or (b) {RULES['b']}.",
             ""]
    steps = report["steps"]
    for name in EVALS:
        lines += [f"## {name}", "", "| step | graded acc | lenient acc | (a) | (b) | multi-box | no-box | truncated |",
                  "|---|---|---|---|---|---|---|---|"]
        for step, entry in steps.items():
            e = entry["evals"].get(name)
            if e:
                lines.append(f"| {step} | {_cell(e.get('graded_accuracy'))} | {_cell(e.get('lenient_accuracy'))} | "
                             f"{_cell(e.get('lenient_a'))} | {_cell(e.get('lenient_b'))} | "
                             f"{_cell(e.get('multi_box_rate'))} | {_cell(e.get('no_box_rate'))} | "
                             f"{_cell(e.get('truncation_rate'))} |")
        lines.append("")
    levels = sorted({lv for entry in steps.values()
                     for lv in (entry["evals"].get("math500") or {}).get("by_level", {})}, key=int)
    if levels:
        lines += ["## MATH-500 accuracy by level (graded / lenient)", "",
                  "| step | " + " | ".join(f"level {lv}" for lv in levels) + " |", "|---|" + "---|" * len(levels)]
        for step, entry in steps.items():
            by_level = (entry["evals"].get("math500") or {}).get("by_level")
            if by_level is not None:
                cells = [f"{_cell(by_level[lv]['graded_accuracy'])} / {_cell(by_level[lv]['lenient_accuracy'])}"
                         if lv in by_level else "n/a" for lv in levels]
                lines.append(f"| {step} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += paired_markdown(report.get("paired"))
    for step, entry in steps.items():
        if entry.get("missing"):
            lines.append(f"Step {step} has only a summary ({entry['source']}): missing {', '.join(entry['missing'])}.")
        unmatched = {n: e.get("unmatched_examples") for n, e in entry["evals"].items() if e.get("unmatched_examples")}
        if unmatched:
            lines.append(f"Step {step}: examples not found in the pinned datasets (no lenient rules): {unmatched}.")
    return "\n".join(lines).rstrip() + "\n"


def _change(entry: Mapping) -> str:
    low, high = entry["ci"]
    return f"{entry['mean_change']:+.3f} [{_cell(low)}, {_cell(high)}]"


def paired_markdown(paired: Mapping | None) -> list[str]:
    if not paired:
        return []
    lines = [f"## Paired change in mean@k vs {paired['baseline']}", "",
             f"Per problem (matched by example id), mean and {paired['percentiles'][0]}-{paired['percentiles'][1]} "
             f"percentile bootstrap CI over problems ({paired['replicates']} replicates, seed {paired['seed']}); "
             "gained/lost: problems with at least 2 more/fewer of the k samples correct.", ""]
    if paired.get("note"):
        return [*lines, paired["note"] + ".", ""]
    for name in EVALS:
        rows = {label: r[name] for label, r in paired["rows"].items() if name in r}
        if not rows:
            continue
        lines += [f"### {name}", "", "| row | change [95% CI] | gained >= 2 | lost >= 2 | problems |",
                  "|---|---|---|---|---|"]
        lines += [f"| {label} | {_change(e)} | {e['gained_ge2']} | {e['lost_ge2']} | {e['n_problems']} |"
                  for label, e in rows.items()]
        levels = sorted({lv for e in rows.values() for lv in e.get("by_level", {})}, key=int)
        if levels:
            lines += ["", "| row | " + " | ".join(f"level {lv}" for lv in levels) + " |",
                      "|---|" + "---|" * len(levels)]
            lines += [f"| {label} | " + " | ".join(_change(e["by_level"][lv]) if lv in e["by_level"] else "n/a"
                                                   for lv in levels) + " |" for label, e in rows.items()]
        lines.append("")
    lines += [f"Row {label}: {r['note']}." for label, r in paired["rows"].items() if r.get("note")]
    return lines


def write_report(report: Mapping, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = runmeta.atomic_write_json(out_dir / "report.json", report)
    md_path = out_dir / "report.md"
    md_path.write_text(markdown(report), encoding="utf-8")
    return json_path, md_path


# ------------------------------------------------------------------------------------------- references


def example_id(name: str, idx: int, question: str, answer: str) -> str:
    """eval-anything's id of row ``idx`` of an eval's dataset (GenericEval._normalize_row)."""
    digest = hashlib.md5(f"{question}||{answer}".encode(errors="replace")).hexdigest()[:12]
    return f"{name}_{idx}_{digest}"


def load_references(cfg: Mapping) -> tuple[dict, dict]:
    """Per eval in cfg's eval config: example_id -> {"ground_truth", "reference", "level"} from the pinned dataset
    revision, and the grader kwargs (GSM8K's delimiter)."""
    import yaml
    from datasets import load_dataset

    pins = dataset_revisions(cfg)
    configs = yaml.safe_load(resolve_path(cfg["eval"]["config"]).read_text(encoding="utf-8"))
    references, kwargs = {}, {}
    for c in configs:
        if c["name"] not in EVALS:
            continue
        rows = load_dataset(c["dataset"], c.get("config"), split=c["split"], revision=pins[c["dataset"]])
        delimiter = c.get("delimiter")
        refs = {}
        for i, row in enumerate(rows):
            question, answer = row[c["question_field"]], row[c["answer_field"]]
            refs[example_id(c["name"], i, question, answer)] = {
                "ground_truth": str(answer), "reference": reference_answer(str(answer), delimiter),
                "level": data.parse_level(row["level"]) if "level" in row else None}
        references[c["name"]] = refs
        kwargs[c["name"]] = {"delimiter": delimiter} if delimiter else {}
    return references, kwargs


def extra_source(text: str) -> tuple[str, Path]:
    """--extra LABEL=PATH -> (LABEL, the file). PATH may be a glob: its newest match (names sort by timestamp)."""
    label, sep, pattern = text.partition("=")
    if not (sep and label and pattern):
        raise ValueError(f"--extra must look like LABEL=PATH, got {text!r}")
    matches = sorted(glob.glob(str(resolve_path(pattern))))
    if not matches:
        raise ValueError(f"--extra {label}: nothing matches {pattern}")
    return label, Path(matches[-1])


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="scripts/eval_report.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="a Phase A run dir, e.g. runs/phaseA/van-s0")
    parser.add_argument("--step0", default=None, help="step 0's quick_eval_*.json or summary json (default: Phase 0's)")
    parser.add_argument("--extra", action="append", default=[], metavar="LABEL=PATH",
                        help="another eval file as row LABEL (repeatable); PATH may be a glob (its newest match)")
    parser.add_argument("--baseline", default=None, help="the row paired changes are measured against (default: 0)")
    parser.add_argument("--replicates", type=int, default=10000, help="bootstrap replicates for the paired changes")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed, recorded in report.json")
    parser.add_argument("--out", default=None, help="output dir (default <run_dir>/eval_report)")
    parser.add_argument("--config", default="configs/phaseA.yaml", help="config with the data pins and grading")
    args = parser.parse_args(argv)
    try:
        extras = [extra_source(text) for text in args.extra]
    except ValueError as exc:
        parser.error(str(exc))
    cfg = load_config(args.config)
    run_dir = resolve_path(args.run_dir)
    steps = step_files(run_dir)
    if args.step0:
        step0, note = resolve_path(args.step0), f"step 0: {args.step0}"
    else:
        step0, note = step0_source(cfg)
    logger.info("%s", note)
    if step0 is not None:
        steps[0] = step0
    sources = [(str(step), path) for step, path in sorted(steps.items())] + extras
    labels = [label for label, _ in sources]
    if len(set(labels)) != len(labels):
        parser.error(f"row labels must be unique, got {labels}")
    if not sources:
        logger.error("no eval files under %s and no step 0", run_dir / "eval")
        return 2
    baseline = args.baseline if args.baseline is not None else "0"
    if baseline not in labels:
        if args.baseline is not None:
            parser.error(f"--baseline {args.baseline} is not a row: {labels}")
        logger.warning("no step 0 row, so no paired changes (pass --baseline LABEL)")
        baseline = None
    references, kwargs = load_references(cfg)
    try:
        with grading.GradingPool(cfg) as grader:
            report = build_report(sources, references, grader, kwargs, baseline=baseline,
                                  replicates=args.replicates, seed=args.seed)
            counts = grader.counts()
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    report.update(run_dir=str(run_dir), step0_note=note, grader_id=grading.grader_id(), grading=counts,
                  dataset_revisions=dataset_revisions(cfg), created_at=runmeta.now_iso())
    json_path, md_path = write_report(report, resolve_path(args.out) if args.out else run_dir / "eval_report")
    print(md_path.read_text(encoding="utf-8"))
    logger.info("wrote %s and %s", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
