#!/usr/bin/env python3
"""Verify bundled published results using only the Python standard library.

Reads artifacts only: no training, model evaluation, GPU, or network access.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys


BASE = Path(__file__).resolve().parent
METHODS = {"vanilla", "hpinn", "vanilla_weighted", "multiadam", "bpn",
           "varpro", "basis_pinn", "vp"}
PROBLEMS = {"parabolic", "elliptic", "darcy", "fisher"}
METRICS = {"err_u", "err_target"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path(relative):
    relative = Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts,
            f"Invalid bundled path: {relative}")
    result = (BASE / relative).resolve()
    require(result.is_relative_to(BASE), "Bundled path escapes this directory")
    return result


def digest(relative):
    return hashlib.sha256(path(relative).read_bytes()).hexdigest()


def read_json(relative):
    return json.loads(path(relative).read_text(encoding="utf-8"))


def read_csv(relative):
    with path(relative).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-13, abs_tol=0)


def main():
    manifest = read_json("manifest.json")
    for filename, expected_hash in manifest["files"].items():
        require(digest(filename) == expected_hash, f"Checksum differs: {filename}")

    provenance = read_json("provenance.json")
    records = provenance["summary_records"]
    require(len(records) == 111, "Expected 110 table runs and one figure-only run")
    records_by_path = {r["path"]: r for r in records}
    require(len(records_by_path) == 111, "Duplicate summary paths")
    for record in records:
        require(digest(record["path"]) == record["sha256"], "Summary checksum differs")

    table = read_csv("table1.csv")
    expected_cells = {(p, m, metric) for p in PROBLEMS for m in METHODS for metric in METRICS}
    table_by_key = {(r["problem"], r["method"], r["metric"]): r for r in table}
    require(len(table) == 64 and set(table_by_key) == expected_cells,
            "Table 1 must contain exactly 64 unique cells")
    require(digest("table1.csv") == provenance["legacy_table1"]["source_printed_table_sha256"],
            "Printed table differs from the retained manuscript table")

    runs = read_csv("table1_per_seed.csv")
    require(len(runs) == 110, "Expected exactly 110 final table summaries")
    by_group = {}
    seen = set()
    for row in runs:
        key = (row["problem"], row["method"], int(row["seed"]))
        require(key not in seen, f"Duplicate run: {key}")
        seen.add(key)
        record = records_by_path[row["summary_path"]]
        require(record["role"] == "table1", "A figure-only run entered Table 1")
        require(record["sha256"] == row["summary_sha256"], "Per-seed hash differs")
        require(record["original_summary_sha256"] == row["original_summary_sha256"],
                "Original source identity differs")
        raw = read_json(row["summary_path"])
        require(raw["problem"] == key[0] and raw["seed"] == key[2], "Run identity differs")
        native_method = {"vanilla100": "vanilla_weighted", "varprof1": "varpro"}.get(raw["method"], raw["method"])
        require(native_method == key[1], "Native method differs from its paper label")
        require(row["completed"] == "True", "Unfinished run included")
        require(raw.get("completed") is True or raw.get("is_complete_original_budget") is True,
                "Summary lacks completion evidence")
        if key[1] == "varpro":
            require(raw.get("solver_success") is True, "Incomplete VarPro solve")
        else:
            require(raw.get("epochs") == 400000, "Incomplete Adam schedule")
        for metric in METRICS:
            require(math.isfinite(raw[metric]) and raw[metric] >= 0, "Invalid error value")
            require(raw[metric] == float(row[metric]), "Per-seed metric differs from summary")
        if key[0] in {"parabolic", "elliptic"}:
            require(key[1] == "basis_pinn" and raw["target"] == "original", "Incorrect source control")
            require(raw["basis_family"] == "sine" and raw["alpha"] == 1e-6 and raw["noise"] == 0,
                    "Incorrect source-control conditions")
            require(raw["basis_size"] == (5 if key[0] == "parabolic" else 48), "Incorrect source basis")
            require(raw["n_observations"] == (2500 if key[0] == "parabolic" else 1250), "Incorrect observation count")
            checkpoint = record["prepublication_checkpoint_validation"]
            require(checkpoint["epoch"] == checkpoint["state_adam_steps"] == checkpoint["coefficient_adam_steps"] == 400000,
                    "Checkpoint validation record is incomplete")
        else:
            target = raw["target"].get("name") if isinstance(raw["target"], dict) else raw["target"]
            require(target == ("analytic" if key[0] == "darcy" else "analytic_shifted"), "Incorrect frozen target")
            frozen_hash = raw.get("frozen_target_sha256", raw.get("freeze", {}).get("sha256"))
            require(frozen_hash == provenance["frozen_target_definition_original_sha256"], "Frozen target hash differs")
        by_group.setdefault(key[:2], []).append(row)

    groups = read_json("table1_groups.json")["groups"]
    require(len(groups) == len(by_group) == 18, "Expected 18 recomputable groups")
    checked_cells = set()
    for group in groups:
        key = (group["problem"], group["method"])
        group_runs = by_group[key]
        planned_seeds = list(range(100, 110 if key[0] == "fisher" else 103))
        require(sorted(int(r["seed"]) for r in group_runs) == group["seeds"] == planned_seeds,
                f"Missing or unexpected seed: {key}")
        require(len(group_runs) == group["n"] == len(planned_seeds), "Incorrect seed count")
        for metric in METRICS:
            values = [float(r[metric]) for r in group_runs]
            mean, sample_sd = statistics.mean(values), statistics.stdev(values)
            require(close(mean, group[metric + "_mean"]) and close(sample_sd, group[metric + "_sample_sd"]),
                    f"Aggregate differs from raw summaries: {key}, {metric}")
            cell_key = (*key, metric)
            cell = table_by_key[cell_key]
            require(close(cell["mean_as_printed"], float(f"{mean:.3e}")) and
                    close(cell["sd_as_printed"], float(f"{sample_sd:.3e}")),
                    f"Printed rounding differs: {cell_key}")
            require(cell["dispersion"] == "sample SD" and int(cell["n"]) == len(values), "Incorrect dispersion label")
            checked_cells.add(cell_key)
    legacy = set(table_by_key) - checked_cells
    require(len(legacy) == 28, "Expected 28 retained legacy cells")
    for key in legacy:
        require(key[0] in {"parabolic", "elliptic"} and key[1] != "basis_pinn", "Unexpected legacy cell")
        require(table_by_key[key]["dispersion"] == "original reported SD" and table_by_key[key]["n"] == "3",
                "Legacy provenance was relabeled")
    require(provenance["legacy_table1"]["seed_ids"] is None, "Legacy seed IDs must remain unknown")

    published_tex = path("table1_published.tex").read_text(encoding="utf-8")
    tex_cells = re.findall(
        r"\\(res|bestres|secondres)\{\\sci\{([^}]+)\}\{([^}]+)\}\}\{\\sci\{([^}]+)\}\{([^}]+)\}\}",
        published_tex,
    )
    require(len(tex_cells) == 64, "Published TeX must retain 64 cells")
    method_order = ["vanilla", "hpinn", "vanilla_weighted", "multiadam", "bpn", "varpro", "basis_pinn", "vp"]
    problem_order = ["parabolic", "elliptic", "darcy", "fisher"]
    for index, (style, mean_m, mean_e, sd_m, sd_e) in enumerate(tex_cells):
        metric = ["err_u", "err_target"][index // 32]
        problem, method = problem_order[index % 4], method_order[(index // 4) % 8]
        mean, sd = float(mean_m) * 10 ** int(mean_e), float(sd_m) * 10 ** int(sd_e)
        cell = table_by_key[(problem, method, metric)]
        require(close(mean, cell["mean_as_printed"]) and close(sd, cell["sd_as_printed"]), "Published TeX differs from CSV")
        means = sorted({float(table_by_key[(problem, m, metric)]["mean_as_printed"]) for m in METHODS})
        expected_style = "bestres" if close(mean, means[0]) else "secondres" if close(mean, means[1]) else "res"
        require(style == expected_style, "Published TeX ranking differs")

    figure = read_json("figure1_provenance.json")
    require(digest(figure["published_pdf"]) == figure["published_pdf_sha256"], "Published figure differs")
    require(digest(figure["published_png"]) == figure["published_png_sha256"], "Published preview differs")
    points = read_csv(figure["points_csv"])
    require(len(points) == 30, "Expected 14 preserved and 16 updated plot points")
    point_keys = {(r["problem"], r["method"]) for r in points}
    require(len(point_keys) == 30, "Duplicate plot points")
    for row in points:
        if row["problem"] in {"parabolic", "elliptic"}:
            require(row["method"] != "basis_pinn", "No new basis point belongs to the legacy panels")
            for field in ("seed", "n", "common_validation_loss_unweighted", "target_relative_l2", "summary_path"):
                require(row[field] == "", "Unknown legacy plot metadata must remain empty")
            continue
        require(row["seed"] == "100" and row["n"] == "1" and row["same_run_loss_and_target"] == "True",
                "Updated plot points must use one synchronized final run")
        require(digest(row["summary_path"]) == row["summary_sha256"], "Figure source hash differs")
        raw = read_json(row["summary_path"])
        require(raw["err_target"] == float(row["target_relative_l2"]), "Figure target error differs")
        if row["problem"] == "darcy":
            components = {"pde": raw["common_validation_pde_mse"], "obs": raw["common_validation_observation_mse"]}
        else:
            components = raw["common_validation_components"]
        for name, value in components.items():
            require(close(value, row[name + "_mse"]), "Figure loss component differs")
        require(close(sum(components.values()), row["common_validation_loss_unweighted"]),
                "Figure uses something other than the unweighted validation sum")
        if row["summary_path"] != row["original_table1_summary"]:
            require(row["problem"] == "darcy" and row["method"] == "varpro", "Unexpected figure-only run")
            historical = read_json(row["original_table1_summary"])
            require(raw["err_u"] == historical["err_u"] and raw["err_target"] == historical["err_target"],
                    "Figure rerun did not preserve historical errors")
    for problem in {"darcy", "fisher"}:
        require({m for p, m in point_keys if p == problem} == METHODS, "Updated panel misses a method")
    print("Verified: 110 final Table 1 summaries, 18 means/sample-SD groups, 36 recomputed printed cells.")
    print("Preserved: 28 legacy aggregate cells; their seed IDs and SD convention remain unknown.")
    print("Verified: 16 single-seed updated Figure 1 points and all bundled checksums.")
    print("Preserved: 14 legacy vector points; raw coordinates and their loss definition remain unknown.")
    print("Checkpoint records describe prior validation; checkpoint tensors are not bundled or revalidated here.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        raise SystemExit(1)
