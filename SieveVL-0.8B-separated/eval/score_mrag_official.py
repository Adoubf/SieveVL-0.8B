"""Audit MRAG system choices and raw reader responses with the upstream automatic scorer."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

CHOICES = tuple("ABCD")
UPSTREAM_REVISION = "4ae2241fdc5a9505f63dbae230e50a3097296af0"
UPSTREAM_HASHES = {
    "score.py": "06cf633e01af2504e791926eb86ddf6ff10c7050279ad184ed7c9889e96eb905",
    "utils/automatic_extract.py": "ddf6b3e9dd3d02f5cde4d038fc289695e806781099a4c2652105f42f3b6b7a50",
}


def automatic_choice(raw: str):
    """Letter-only result of the pinned score.py automatic stage, including bracket precedence."""
    text = raw.strip()
    for char in ",.!?;:'":
        text = text.strip(char)
    padded = " " + text + " "
    for form in ("({})", " {} "):
        positions = [(padded.rfind(form.format(c)), c) for c in CHOICES]
        pos, choice = max(positions)
        if pos >= 0:
            return choice
    return None


def system_choice(raw: str, options: dict):
    """Response-to-submission conversion used by the paper, using only offered options."""
    text = raw.strip().replace("**", "").replace("`", "")
    last = text.splitlines()[-1].strip() if text else ""
    direct = re.fullmatch(r"(?:answer\s*:\s*)?\(?([A-D])\)?[.!]?", last, re.I)
    if direct:
        return direct[1].upper()
    explicit = re.findall(r"(?:final answer|correct answer|correct option|answer|choice)\s*(?:is\s*)?[:=]?\s*\(?([A-D])\b", text, re.I)
    if explicit:
        return explicit[-1].upper()
    matched = [key for key, value in options.items() if value.strip().casefold() == last.strip(" .").casefold()]
    return matched[0] if len(matched) == 1 else None


def score_counts(rows, choices):
    correct = sum(pred == r["gt_choice"] for r, pred in zip(rows, choices, strict=True))
    unresolved = [r["id"] for r, pred in zip(rows, choices, strict=True) if pred not in CHOICES]
    return {"total": len(rows), "correct": correct, "accuracy_pct": round(100 * correct / len(rows), 2),
            "unresolved": len(unresolved), "unresolved_ids": unresolved}


def rescore(rows, upstream: Path, destination: Path):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty list with unique MRAG question IDs")
    upstream = upstream.resolve()
    for name, expected in UPSTREAM_HASHES.items():
        if sha256((upstream / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Use MRAG-Bench revision {UPSTREAM_REVISION} for this release")
    spec = importlib.util.spec_from_file_location("mrag_automatic_extract", upstream / "utils/automatic_extract.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    destination.mkdir(parents=True, exist_ok=True)
    report = {"upstream_revision": UPSTREAM_REVISION}
    for name, key in (("system", "output"), ("raw_auto", "raw_output")):
        valid, choices = [], []
        for row in rows:
            gt = row["gt_choice"]
            raw = row[key] or ""
            try:
                choice = module.parse_multi_choice_response(raw.strip(), list(CHOICES), CHOICES.index(gt))
            except AttributeError:
                # Upstream passes a numeric answer index to its long free-text branch.
                choice = None
            choice = choice if choice in CHOICES else None
            if choice != automatic_choice(raw):
                raise ValueError(f"Local and upstream automatic extraction differ at {row['id']}")
            choices.append(choice)
            if choice is not None:
                valid.append({"id": row["id"], "gt_choice": gt, "output": raw,
                              "scenario": row["scenario"], "prompt": row.get("prompt", "")})
        counts = score_counts(rows, choices)
        subset_path = destination / f"{name}_parseable.json"
        subset_path.write_text(json.dumps(valid, ensure_ascii=False), encoding="utf-8")
        pct = None
        if valid:
            run = subprocess.run([sys.executable, str(upstream / "score.py"), "-i", subset_path.name],
                                 cwd=destination, capture_output=True, text=True)
            (destination / f"{name}_score.log").write_text(run.stdout + run.stderr, encoding="utf-8")
            run.check_returncode()
            pct = float(re.search(r"^Overall Accuracy: ([\d.]+)%", run.stdout, re.MULTILINE)[1])
            if pct != round(100 * counts["correct"] / len(valid), 2):
                raise ValueError("Upstream score.py accuracy differs on the parsed inputs")
        report[name] = {**counts, "official_parseable_total": len(valid), "official_parseable_pct": pct}
    (destination / "scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Per-policy reader JSON with output and raw_output")
    parser.add_argument("--official-eval-dir", type=Path, required=True, help="Pinned MRAG-Bench/eval directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(rescore(json.loads(args.predictions.read_text()), args.official_eval_dir, args.output_dir), indent=2))
