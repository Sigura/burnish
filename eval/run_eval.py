import argparse
import csv
import json
import math
import re
import statistics
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from burnish.config import load_config
from burnish.engine import LlamaEngine, ServerEngine
from burnish.languagetool import LanguageToolClient, LanguageToolError
from burnish.models import ModelStore
from burnish.pipeline import Pipeline, char_ratio
from burnish.protect import protected_spans
from burnish.selector import ModelSelector, ServerSelector, selection_from_tier

ROOT = Path(__file__).parent
GPU_TARGET_SECONDS = 3.0
CPU_TARGET_SECONDS = 8.0
POLISH_MAX_CHANGE = 0.75


def word_distance(a: str, b: str) -> int:
    x, y = a.split(), b.split()
    previous = list(range(len(y) + 1))
    for i, word in enumerate(x, 1):
        current = [i]
        for j, other in enumerate(y, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (word != other)))
        previous = current
    return previous[-1]


def score(rows: list[tuple[str, str]], outputs: list[str]) -> dict:
    exact = over = spans_kept = spans_total = 0
    similarity = 0.0
    for (source, expected), output in zip(rows, outputs):
        exact += output == expected
        similarity += char_ratio(output, expected)
        # More words touched than the reference correction needed counts as over-correction.
        over += output != expected and word_distance(source, output) > word_distance(source, expected)
        for start, end in protected_spans(source):
            spans_total += 1
            spans_kept += source[start:end] in output
    return {
        "exact": exact / len(rows),
        "similarity": similarity / len(rows),
        "over_correction": over / len(rows),
        "spans_kept": spans_kept / spans_total if spans_total else 1.0,
    }


def refine_all(pipeline, texts, selection, use_llm, use_lt, mode) -> tuple[list[str], list[float], int]:
    outputs, seconds, fallbacks = [], [], 0
    for source in texts:
        started = time.perf_counter()
        result = pipeline.refine(source, mode, selection=selection, use_llm=use_llm, use_lt=use_lt)
        seconds.append(time.perf_counter() - started)
        outputs.append(result.text)
        fallbacks += any(i["type"].endswith("_guard") for i in result.issues)
    return outputs, seconds, fallbacks


def latency(seconds: list[float]) -> dict:
    ordered = sorted(seconds)
    return {"p50": statistics.median(seconds), "p95": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]}


def run_variant(pipeline, rows, selection, use_llm, use_lt, mode="fix") -> dict:
    outputs, seconds, fallbacks = refine_all(pipeline, [s for s, _ in rows], selection, use_llm, use_lt, mode)
    return {**score(rows, outputs), **latency(seconds), "guard_rejections": fallbacks, "outputs": outputs}


def contains(text: str, phrase: str) -> bool:
    left = r"(?<!\w)" if phrase[:1].isalnum() else ""
    right = r"(?!\w)" if phrase[-1:].isalnum() else ""
    return re.search(left + re.escape(phrase) + right, text) is not None


def check_case(case: dict, output: str) -> list[str]:
    source = case["input"]
    failures = [f"lost {s!r}" for s in case.get("keep", []) if s not in output]
    for options in case.get("fixed", []):
        options = [options] if isinstance(options, str) else options
        if not any(contains(output, o) for o in options):
            failures.append(f"missing {options[0]!r}")
    failures += [f"kept {s!r}" for s in case.get("gone", []) if contains(output, s)]
    words = len(source.split())
    change = word_distance(source, output) / words
    if change > case.get("max_change", POLISH_MAX_CHANGE):
        failures.append(f"changed {change:.0%} of words")
    if output.count("\n") != source.count("\n"):
        failures.append("line count changed")
    if not 0.6 * words <= len(output.split()) <= 1.5 * words + 3:
        failures.append("length changed")
    return failures


def run_cases(pipeline, cases, selection, use_llm, use_lt, mode) -> dict:
    outputs, seconds, fallbacks = refine_all(pipeline, [c["input"] for c in cases], selection, use_llm, use_lt, mode)
    failures = [check_case(c, o) for c, o in zip(cases, outputs)]
    passed = sum(not f for f in failures) / len(cases)
    lt_left = sum(
        m["rule"]["category"]["id"] in ("GRAMMAR", "TYPOS") for o in outputs for m in pipeline.lt.check(o)
    )
    return {
        "pass": passed,
        "pass_se": math.sqrt(passed * (1 - passed) / len(cases)),
        "lt_left": lt_left / len(cases),
        "change": statistics.mean(word_distance(c["input"], o) / len(c["input"].split()) for c, o in zip(cases, outputs)),
        **latency(seconds),
        "guard_rejections": fallbacks,
        "outputs": outputs,
        "failures": failures,
    }


def print_cases_row(name: str, m: dict) -> None:
    print(
        f"|   {name}: pass {m['pass']:.0%} ± {m['pass_se']:.0%}, LT flags left {m['lt_left']:.2f}/case, "
        f"words changed {m['change']:.0%}, guard rejections {m['guard_rejections']}, "
        f"p50 {m['p50']:.2f}s, p95 {m['p95']:.2f}s"
    )


def print_row(name: str, m: dict, target: float | None) -> None:
    met = "-" if target is None else ("yes" if m["p95"] <= target else "NO")
    print(
        f"| {name:<34} | {m['exact']:>5.0%} | {m['similarity']:>5.3f} | {m['over_correction']:>5.0%} "
        f"| {m['spans_kept']:>5.0%} | {m['guard_rejections']:>3} | {m['p50']:>5.2f} | {m['p95']:>5.2f} | {met:>3} |"
    )


def evaluate_candidate(pipeline, llm, rows, cases, base, model, results) -> dict:
    selection = replace(base, model=model, keep_alive_seconds=600)
    on_gpu = selection.on_gpu
    llm.unload()
    started = time.perf_counter()
    pipeline.refine(rows[0][0], "fix", selection=selection, use_lt=False)
    cold = time.perf_counter() - started
    vram_mb = llm.vram_mb(selection.gpu) if selection.gpu is not None else 0

    device = "gpu" if on_gpu else "cpu"
    target = GPU_TARGET_SECONDS if on_gpu else CPU_TARGET_SECONDS
    hybrid = run_variant(pipeline, rows, selection, True, True)
    llm_only = run_variant(pipeline, rows, selection, True, False)
    # `all` is the default mode, so latency targets apply to it. Its output goes beyond the
    # minimal references, which is why the quality columns come from fix mode.
    all_mode = run_variant(pipeline, rows, selection, True, True, mode="all")
    hybrid["p95_all"] = all_mode["p95"]
    print_row(f"{model} {device} hybrid", hybrid, target)
    print_row(f"{model} {device} llm-only", llm_only, target)
    met = "yes" if all_mode["p95"] <= target else "NO"
    print(f"|   mode all: p50 {all_mode['p50']:.2f}s, p95 {all_mode['p95']:.2f}s, target met: {met}")
    print(f"|   cold start {cold:.1f}s, {vram_mb} MiB of VRAM in use")
    polish_cases = {mode: run_cases(pipeline, cases, selection, True, True, mode) for mode in ("polish", "all")}
    for mode, m in polish_cases.items():
        print_cases_row(f"polish cases, mode {mode}", m)
    llm.unload()
    results[f"{model}/{device}"] = {
        "cold_seconds": cold, "vram_mb": vram_mb, "hybrid": hybrid, "llm_only": llm_only, "all_mode": all_mode,
        "polish_cases": polish_cases,
    }
    return hybrid


def recommend(label: str, measured: dict[str, dict], target: float) -> None:
    fast = {name: m for name, m in measured.items() if m["p95_all"] <= target}
    if not fast:
        print(f"{label}: no candidate meets {target:.0f}s at p95 in mode all")
        return
    best = max(fast, key=lambda name: (fast[name]["exact"], -fast[name]["over_correction"], -fast[name]["p50"]))
    print(f"{label}: model = \"{best}\"")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models and the hybrid pipeline.")
    parser.add_argument("--limit", type=int, help="use only the first N sentences")
    parser.add_argument("--no-gpu", action="store_true", help="skip the GPU tiers")
    parser.add_argument("--no-cpu", action="store_true", help="skip the CPU tier")
    parser.add_argument("--model", action="append", help="evaluate only this model, in the first GPU tier with room (repeatable)")
    args = parser.parse_args()

    with open(ROOT / "sentences.tsv", newline="", encoding="utf-8") as f:
        rows = [(r["input"], r["expected"]) for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
    rows = rows[: args.limit]
    with open(ROOT / "polish_cases.jsonl", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()][: args.limit]

    cfg = load_config()
    server = cfg.local_server
    llm = ServerEngine(server) if server.url else LlamaEngine(cfg.engine, ModelStore(cfg))
    lt = LanguageToolClient(cfg.languagetool)
    try:
        lt.check("ok")
    except LanguageToolError as e:
        raise SystemExit(f"{e}\nStart it with: systemctl --user start burnish-languagetool")
    selector = ServerSelector(server.model) if server.url else ModelSelector(cfg.selection, llm.vram_mb)
    pipeline = Pipeline(cfg, llm, lt, selector)
    installed = llm.installed()

    results: dict[str, dict] = {}
    print(f"{len(rows)} sentences. Targets at p95: GPU {GPU_TARGET_SECONDS:.0f}s, CPU {CPU_TARGET_SECONDS:.0f}s.\n")
    print("| variant                            | exact |  sim  | over  | spans | grd |  p50  |  p95  | met |")
    print("|---|---|---|---|---|---|---|---|---|")
    lt_only = run_variant(pipeline, rows, None, False, True)
    print_row("languagetool only", lt_only, None)
    results["languagetool"] = lt_only
    lt_cases = run_cases(pipeline, cases, None, False, True, "fix")
    print_cases_row(f"languagetool only, {len(cases)} polish cases", lt_cases)
    results["languagetool_polish_cases"] = lt_cases

    picks: list[tuple[str, dict, float]] = []

    def run_tier(label, tier, base, target):
        measured = {}
        for model in args.model or tier.candidates:
            if model not in installed:
                print(f"|   skipped {model}: not downloaded (burnish-models pull {model})")
                continue
            measured[model] = evaluate_candidate(pipeline, llm, rows, cases, base, model, results)
        picks.append((label, measured, target))

    if server.url:
        # [local_server] replaces the tiers: its one model is what the service would use.
        label = f"local server {server.url}"
        measured = {server.model: evaluate_candidate(pipeline, llm, rows, cases, selector.select(), server.model, results)}
        picks.append((label, measured, GPU_TARGET_SECONDS))
    elif not args.no_gpu and not llm.supports_gpu():
        print("|   skipped GPU tiers: llama.cpp was built without GPU support")
    elif not args.no_gpu:
        for tier in cfg.selection.gpu_tiers:
            if args.model and picks:
                break
            gpus = pipeline.selector.available_gpus() or []
            base = pipeline.selector.fit(tier, gpus)
            if base is None:
                free = ", ".join(f"GPU {gpu}: {available} MiB" for gpu, _, available in gpus) or "no GPU"
                print(f"|   skipped GPU tier >= {tier.min_free_vram_mb} MiB: free VRAM {free}")
                continue
            run_tier(f"GPU tier >= {tier.min_free_vram_mb} MiB (GPU {base.gpu})", tier, base, GPU_TARGET_SECONDS)
    if not args.no_cpu and not server.url:
        run_tier("CPU tier", cfg.selection.cpu, selection_from_tier(cfg.selection.cpu, False), CPU_TARGET_SECONDS)

    print("\nSuggested defaults (best exact match within the latency target):")
    for label, measured, target in picks:
        recommend(label, measured, target)

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out_path.write_text(json.dumps({"inputs": rows, "polish_cases": cases, "results": results}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull outputs: {out_path}")


if __name__ == "__main__":
    main()
