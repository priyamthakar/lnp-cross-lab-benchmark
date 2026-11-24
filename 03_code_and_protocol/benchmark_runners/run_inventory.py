"""Single source for queue commands and their expected output paths."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys


P3_SEEDS = (42, 1337, 2026, 7, 13)
OTHER_SEEDS = P3_SEEDS[:3]
MAIN = ("G0c", "A1", "A2", "A3", "C1", "NSE", "A4", "C2", "B1", "B2", "B5", "E1")
KNOWN = ("P1", "P2a", "P2b")
SYN_NEURAL = ("SYN_G0c", "SYN_C1", "SYN_A4")
SENS_NEURAL = ("S_STRICT", "S_NORATIO", "S_FIRSTNUM", "S_NORANGE")
T1 = tuple(f"T1-{model}-{variant}" for model in ("RF", "LGB", "XGB") for variant in ("def", "nst"))
TR = tuple(f"TR-{model}-{variant}" for model in ("RF", "LGB") for variant in ("def", "nst"))
SYN_TREE = ("SYNT1-RF-def", "SYNT1-LGB-def")
SENS_TREE = ("T1-RF-nst-strict", "T1-LGB-def-strict", "T1-RF-nst-noratio", "T1-LGB-def-noratio")
REPORTS = (
    "COMPARISON_P3_NEURAL", "COMPARISON_P3_TREES", "COMPARISON_P3_SENSITIVITY", "COMPARISON_P3_TREE_LGB_SENSITIVITY", "COMPARISON_P3_TREE_RF_SENSITIVITY",
)


def batches(stage):
    """Each batch is its runner, destination, protocol, arm list, and seeds."""
    if stage == 1:
        yield "gnn", "s1_p3_neural", "P3", MAIN, P3_SEEDS
    if stage == 2:
        for p in KNOWN:
            yield "gnn", f"s2_ladder/{p}", p, MAIN, OTHER_SEEDS
    if stage == 3:
        for p in ("P3", "P1"):
            yield "gnn", f"s3_raw/{p}", p, ("GR",), P3_SEEDS if p == "P3" else OTHER_SEEDS
    if stage == 4:
        yield "gnn", "s4_controls/an_P3", "P3", ("AN",), P3_SEEDS
        yield "gnn", "s4_controls/syn_P3", "P3", SYN_NEURAL, OTHER_SEEDS
    if stage == 5:
        yield "gnn", "s5_sensitivity", "P3", SENS_NEURAL, P3_SEEDS
    if stage == 6:
        yield "tree", "s6_trees", "P3", T1 + TR + SENS_TREE, P3_SEEDS
        yield "tree", "s6_trees", "P3", SYN_TREE, OTHER_SEEDS
        for p in KNOWN:
            yield "tree", "s6_trees", p, T1 + (TR if p == "P1" else ()), OTHER_SEEDS


def expected(root, stage):
    req = {f"s{stage}.log"}
    if stage == 0:
        return req | {"env_colab_g4.txt", "R0_REMOTE_REPORT.txt"}
    if stage == 7:
        req.update(f"reports/{r}.{ext}" for r in REPORTS for ext in ("md", "json"))
        req.update(f"reports/{r}" for r in ("LADDER_V1.md", "LADDER_V1.csv", "ABSOLUTE_V1.md", "ABSOLUTE_V1.csv", "G2_D7_V1.md", "VERIFY_OUTPUTS.md", "run_review_by_arm.csv"))
        req.update(f"reports/analyses/{r}" for r in ("ANALYSES_v1.md", "ranking_by_fold.csv", "kshot_by_run.csv", "kshot_by_fold.csv"))
        return req | {"DONE"}
    parts = {}
    with (root / "manifest_v1.1" / "partition_summary.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parts.setdefault(row["protocol"], set()).add(row["partition"])
    for _, directory, protocol, arms, seeds in batches(stage):
        for arm in arms:
            for fold, _ in enumerate(sorted(parts[protocol])):
                for seed in seeds:
                    for ext in ("json", "npz"):
                        req.add(f"{directory}/{arm}__{protocol}__f{fold:02d}__s{seed}.{ext}")
    return req


def directories(stage):
    return {"reports"} if stage == 7 else {b[1].split("/")[0] for b in batches(stage)}


def run_stage(root, out, stage, workers):
    def run(script, *args, **kwargs):
        command = [sys.executable, "-B", "-X", "utf8", str(root / "code" / script), *map(str, args)]
        print(" ".join(command), flush=True)
        subprocess.run(command, check=True, **kwargs)

    if stage == 0:
        with (out / "R0_REMOTE_REPORT.txt").open("w", encoding="utf-8") as report:
            run("r0_tests_v1.py", "--cuda", stdout=report, stderr=subprocess.STDOUT)
        return
    for runner, directory, protocol, arms, seeds in batches(stage):
        seed_csv = ",".join(map(str, seeds))
        target = out / directory
        if runner == "gnn":
            for arm in arms:
                run("gnn_runner_v1.py", "launch", "--root", root, "--out", target, "--arm", arm,
                    "--protocol", protocol, "--seeds", seed_csv, "--device", "cuda",
                    "--workers", 8 if arm == "C2" else workers, "--threads", 1, "--deterministic")
        else:
            from gnn_runner_v1 import cgroup_cpus

            run("tree_runner_v1.py", "run", "--root", root, "--out", target, "--arms", ",".join(arms),
                "--protocols", protocol, "--seeds", seed_csv, "--n-jobs", cgroup_cpus(), "--xgb-device", "cpu")
    if stage != 7:
        return

    reports = out / "reports"
    reports.mkdir(exist_ok=True)
    core, trees, sensitivity = (out / name for name in ("s1_p3_neural", "s6_trees", "s5_sensitivity"))
    sizes = root / "manifest_v1.1" / "rows.csv"
    run("compare_arms.py", "--ref", core, "--arms", core, "--protocol", "P3", "--out", reports / f"{REPORTS[0]}.md")
    run("compare_arms.py", "--ref", core, "--arms", trees, "--protocol", "P3", "--only", ",".join(T1),
        "--out", reports / f"{REPORTS[1]}.md")
    run("compare_arms.py", "--ref", core, "--arms", sensitivity, "--protocol", "P3", "--size-rows", sizes,
        "--out", reports / f"{REPORTS[2]}.md")
    run("compare_arms.py", "--ref", trees, "--ref-arm", "T1-RF-nst", "--arms", trees, "--protocol", "P3",
        "--only", "T1-RF-nst-strict,T1-RF-nst-noratio", "--size-rows", sizes,
        "--out", reports / "COMPARISON_P3_TREE_RF_SENSITIVITY.md")
    run("compare_arms.py", "--ref", trees, "--ref-arm", "T1-LGB-def", "--arms", trees, "--protocol", "P3",
        "--only", "T1-LGB-def-strict,T1-LGB-def-noratio", "--size-rows", sizes,
        "--out", reports / f"{REPORTS[3]}.md")
    run("ladder.py", "--root", root, "--dirs", core, *(out / "s2_ladder" / p for p in KNOWN), trees,
        "--out", reports / "LADDER_V1.md")
    raw = [out / "s3_raw/P3", out / "s3_raw/P1", trees]
    run("absolute_summary.py", "--dirs", *raw, "--out", reports / "ABSOLUTE_V1.md")
    run("power_attention.py", "--root", root, "--real", core, "--syn", out / "s4_controls/syn_P3", trees,
        "--an", out / "s4_controls/an_P3", "--g0c", core, "--out", reports / "G2_D7_V1.md")
    run("analyses_v1.py", "--root", root, "--dirs", core, *raw, "--out-dir", reports / "analyses")
    run("verify_outputs.py", root, out, reports)
    (out / "DONE").write_text("All stages finished. Claim eligibility is determined separately.\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", type=int, choices=range(8))
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run_stage(args.root, args.out, args.stage, args.workers)


if __name__ == "__main__":
    main()
