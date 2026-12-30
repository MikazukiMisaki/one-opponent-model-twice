"""Recompute the numbers printed in the paper from the saved results.

Usage:  python verify.py

Checks file hashes, Tables 1-6, the 64 points of Figure 1 and the numbers
quoted in the text. It reads saved results only. It does not play games, rerun
searches or retrain models.
"""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CELLS = ("00", "10", "01", "11")
LOW, HIGH = "768", "12288"
PRINTED = json.loads((ROOT / "paper_values.json").read_text(encoding="utf-8"))
counts = Counter()
failures = []


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def check(group, label, printed, value):
    """Compare a printed decimal with a recomputed value at the printed precision."""
    places = len(str(printed).split(".")[1])
    counts[group] += 1
    if abs(float(printed) - value) > 0.5 * 10**-places + 1e-9:
        failures.append(f"{group} | {label}: printed {printed}, recomputed {value:.6f}")


def check_true(group, label, condition):
    counts[group] += 1
    if not condition:
        failures.append(f"{group} | {label}")


def check_row(table, label, values):
    printed = PRINTED[table][label]
    if len(printed) != len(values):
        failures.append(f"{table} | {label}: {len(printed)} printed values, {len(values)} recomputed")
        return
    for column, (p, v) in enumerate(zip(printed, values), 1):
        check(table, f"{label}, column {column}", p, v)


def split(v):
    """Belief, response and interaction parts of v[11] - v[00]; v is ordered as CELLS."""
    return [v[1] - v[0], v[2] - v[0], v[3] - v[1] - v[2] + v[0]]


def weighted(rows, weights):
    return [sum(w * rows[k][i] for k, w in weights.items()) for i in range(len(next(iter(rows.values()))))]


# --- File hashes -----------------------------------------------------------
for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").split("\n"):
    if line:
        digest, name = line.split("  ", 1)
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        check_true("hashes", f"{name}: hash differs", digest == actual)

# --- Tables 1 and 2: the constructed games ---------------------------------
def play_probability(q, n):
    """Probability that a majority of n (odd) samples favours Play."""
    return sum(math.comb(n, j) * q**j * (1 - q) ** (n - j) for j in range((n + 1) // 2, n + 1))


for label, q in (("00, 10, 01", 0.54), ("11", 0.46)):
    check_row("table1", label, [play_probability(q, n) for n in (1, 3, 7, 15)])

for world, row in PRINTED["table2"].items():
    beta, gamma = ([x / 5 for x in row[k]] for k in ("beta5", "gamma5"))
    fit_b, fit_g = [0.15] * 3, [-0.15] * 3
    value = lambda b, g: 0.5 + sum(x * y for x, y in zip(b, g))
    q = {"00": value(beta, gamma), "10": value(fit_b, gamma), "01": value(beta, fit_g), "11": value(fit_b, fit_g)}
    for cell, printed in zip(("00", "10", "01"), row["Q"]):
        check("table2", f"world {world}, Q{cell}", printed, q[cell])
    # Repairing the belief leaves cell 01; repairing the response leaves cell 10.
    belief, response = q["01"] > 0.5, q["10"] > 0.5
    repair = {(True, True): "either", (True, False): "belief", (False, True): "response", (False, False): "neither"}
    check_true("table2", f"world {world}: repair column differs", repair[belief, response] == row["repair"])
    check("table2", f"world {world}, Q11", ".4325", q["11"])

# --- Table 3: Leduc, 24 to 384 ---------------------------------------------
small = load("small_budget_2026-12-13")["opponents"]
PANEL = {"CFR 0.5": "cfr_temp_0.5", "CFR 2.0": "cfr_temp_2.0", "MCCFR": "dev_mccfr_1", "Hand-written": "dev_handcrafted_v1"}
FAMILIES = {"CFR": ["cfr_temp_0.5", "cfr_temp_2.0"], "MCCFR": ["dev_mccfr_1"], "hand-written": ["dev_handcrafted_v1"]}


def family_weights(removed=None):
    kept = [members for name, members in FAMILIES.items() if name != removed]
    return {m: 1 / len(kept) / len(members) for members in kept for m in members}


def small_row(opponent):
    """Average over the 128 batches, each using the model it selected."""
    o = small[opponent]
    chosen = Counter(o["map_by_batch"])
    d = [sum(n * o["cells_by_model"][m]["D"][c] for m, n in chosen.items()) / 128 for c in CELLS]
    return [d[3], *split(d), d[3] - d[0]]


def hoeffding(weights):
    ranges = {k: np.ptp([m["H"] for m in small[k]["cells_by_model"].values()]) for k in weights}
    return math.sqrt(math.log(40) / 2 * sum((w * ranges[k]) ** 2 / 128 for k, w in weights.items()))


rows3 = {k: small_row(k) for k in PANEL.values()}
for label, key in PANEL.items():
    check_row("table3", label, rows3[key])
for label, removed in (("Panel mean", None), ("without CFR", "CFR"), ("without MCCFR", "MCCFR"),
                       ("without hand-written", "hand-written")):
    w = family_weights(removed)
    mean, half = weighted(rows3, w), hoeffding(w)
    check_row("table3", label, [*mean, mean[4] - half, mean[4] + half])
check_row("table3", "Fold-biased (stress)", small_row("dev_fold_biased"))
panel = family_weights()
for printed, key in ((".1637", "R00_24"), (".0420", "R00_384"), (".2748", "R11_24"), (".1962", "R11_384")):
    check("text 4.2", key, printed, sum(w * small[k]["scores"][key] for k, w in panel.items()))
check("text 4.2", "fold-biased, fitted regret at 24", ".5509", small["dev_fold_biased"]["scores"]["R11_24"])
check("text 4.2", "fold-biased, true-model regret at 24", ".1397", small["dev_fold_biased"]["scores"]["R00_24"])
for control in ("call_biased", "raise_biased"):
    check_true("text 4.1", f"{control}: own model not recovered in all batches",
               small[control]["map_counts"] == {control: 128} and small_row(control)[4] == 0)
second = load("v51_summary_2026-12-14")["public"]
for key, printed in (("cfr_plus", "-.0013"), ("trap", ".0428"), ("tempo", ".0932"), ("polar", ".0482")):
    check("text 4.2", f"H, {key}", printed, second[key]["H"])
check_true("text 4.2", "second-group interactions exceed .003", max(abs(o["interaction"]) for o in second.values()) < 0.003)
all_h = [rows3[k][4] for k in PANEL.values()] + [o["H"] for o in second.values()]
check("text 4.2", "mean H, eight opponents", ".0422", np.mean(all_h))
check("text 4.2", "mean H with the fold-biased case", ".0288", np.mean(all_h + [small_row("dev_fold_biased")[4]]))

# --- Table 4: Leduc, 768 to 12,288, Flat MC --------------------------------
cells = load("continuation_cells_2026-12-13")["opponents"]
public = load("v51_public_2026-12-14")


def change(opponent, continuation):
    chips = [cells[opponent]["cells"][c][continuation]["closed_loop_chips"] for c in CELLS]
    return [x[HIGH] - x[LOW] for x in chips]


large = {k: change(k, "reference") for k in PANEL.values()}
aligned = {k: change(k, "aligned") for k in PANEL.values()}
group2 = {k: [o["large"][c][HIGH]["score"][0] - o["large"][c][LOW]["score"][0] for c in CELLS]
          for k, o in public["cells"].items()}
for label, key in PANEL.items():
    check_row("table4", label, large[key] + split(large[key]))
for label, key in (("CFR+", "cfr_plus"), ("Trap", "trap"), ("Tempo", "tempo"), ("Polarised", "polar")):
    check_row("table4", label, group2[key] + split(group2[key]))
    modal = Counter(b["fit"]["map"] for b in public["opponents"][key]).most_common(1)[0][0]
    check_true("table4", f"{label}: modal fit differs", modal == public["cells"][key]["modal"])
for label, mean in (("Panel mean", weighted(large, panel)),
                    ("w/o hand-written", weighted(large, family_weights("hand-written"))),
                    ("Second group mean", weighted(group2, {k: 0.25 for k in group2}))):
    check_row("table4", label, mean + split(mean))
hand = "dev_handcrafted_v1"
v = large[hand]
check("text 4.3", "additive prediction", ".061", v[1] + v[2] - v[0])
fitted = cells[hand]["cells"]["11"]["reference"]
for printed, measure, budget in ((".331", "closed_loop_chips", LOW), (".221", "closed_loop_chips", HIGH),
                                 (".334", "reference_regret", LOW), (".368", "reference_regret", HIGH)):
    check("text 4.3", f"{measure} at {budget}", printed, fitted[measure][budget])
eight = {**large, **group2}
check("text 4.3", "mean change, eight opponents", "-.017", np.mean([x[3] for x in eight.values()]))
check("text 4.3", "mean change, seven opponents", "-.004", np.mean([x[3] for k, x in eight.items() if k != hand]))
transfer = load("continuation_transfer_2026-12-13")["opponents"]
check("text 4.3", "fold-biased change", ".036", transfer["dev_fold_biased"]["reference"]["delta"])
seeds = load("mccfr_local_2026-12-14")["seeds"]
for name, mean, low, high in (("reference", ".012", "-.005", ".033"), ("aligned", "-.044", "-.059", "-.031")):
    x = [s["cells"]["11"][name]["delta"] for s in seeds.values()]
    for part, printed, value in (("mean", mean, np.mean(x)), ("lowest", low, min(x)), ("highest", high, max(x))):
        check("text 4.3 and 4.5", f"six MCCFR seeds, {name}, {part}", printed, value)
    check_true("text 4.3 and 4.5", f"six MCCFR seeds, {name}: number of losses differs",
               sum(d < 0 for d in x) == {"reference": 2, "aligned": 6}[name])

# --- Table 5 and Figure 1: hand-written opponent ---------------------------
search = load("search_extension_2026-12-13")
low, high = (search["budgets"].index(int(b)) for b in (LOW, HIGH))
check_row("table5", "Flat MC (exact)", v + [fitted["reference_regret"][HIGH] - fitted["reference_regret"][LOW]])
for label, method in (("Root-UCB1", "root"), ("Inf.-set UCT", "tree")):
    metrics = {c: search["results"][method][c]["metrics"] for c in CELLS}
    row = [metrics[c]["chips"]["means"][high] - metrics[c]["chips"]["means"][low] for c in CELLS[:3]]
    for measure in ("chips", "regret"):
        x = np.array(metrics["11"][measure]["paired_deltas"])
        half = search["critical_t"] * x.std(ddof=1) / math.sqrt(len(x))
        row += [x.mean(), x.mean() - half, x.mean() + half]
    check_row("table5", label, row)
    for c in CELLS:
        for budget, value in zip(search["budgets"], metrics[c]["chips"]["means"]):
            check("figure1", f"{label}, cell {c}, budget {budget}", PRINTED["figure1"][method][c][str(budget)], value)

# --- Section 4.5: correct opponent model, uniform opponent -----------------
schedules = load("round_budgets_2026-12-13")["opponents"]["uniform"]
gain = {m: schedules[m]["schedules"]["HH"]["chips"]["mean"] - schedules[m]["schedules"]["LL"]["chips"]["mean"]
        for m in ("flat", "root", "tree")}
check("text 4.5", "Flat MC", "-.012", gain["flat"])
check("text 4.5", "Flat MC, aligned", ".067", transfer["uniform"]["aligned"]["delta"])
check("text 4.5", "Root-UCB1", "-.011", gain["root"])
check("text 4.5", "UCT", ".084", gain["tree"])
check("text 4.5", "hand-written, aligned", "-.046", aligned[hand][3])
check("text 4.5", "panel without hand-written, aligned", ".020", weighted(aligned, family_weights("hand-written"))[3])

# --- Table 6: neural screen, including the bootstrap -----------------------
screen = load("p2_stage1_formal_724dd77_public")
gains = {c: [] for c in CELLS}
for label, key, delta in (("Leduc-6, MLP", "univ_6r2s:S", 0.005), ("Leduc-6, GRU", "univ_6r2s:M", 0.005),
                          ("Dice, MLP", "liars_dice_1x6:S", 0.002), ("Dice, GRU", "liars_dice_1x6:M", 0.002)):
    per_opponent = []
    for seed in ("31001", "31002"):
        batch_rows = []
        for b in screen["results"][key]["per_seed"][seed]:
            r = [b["R"][c]["1024"] - b["R"][c]["64"] for c in CELLS]
            g = [b["V"][c]["1024"] - b["V"][c]["64"] for c in CELLS]
            for c, value in zip(CELLS, g):
                gains[c].append(value)
            batch_rows.append([r[3] - r[0], split(r)[2], g[3]])
        per_opponent.append(np.array(batch_rows))
    rng = np.random.default_rng(31099)
    boot = sum(x[rng.integers(0, 16, size=(10000, 16))].mean(axis=1) for x in per_opponent) / 2
    mean = np.mean([x.mean(axis=0) for x in per_opponent], axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    check_row("table6", label, [x for i in range(3) for x in (mean[i], lo[i], hi[i])])
    passed = (lo[0] > 0 and mean[0] >= delta) or ((lo[1] > 0 or hi[1] < 0) and abs(mean[1]) >= delta)
    check_true("table6", f"{label}: the screen passes", not passed)
check_true("text 5", "gains in cell 11 are not 127 of 128",
           len(gains["11"]) == 128 and sum(x > 0 for x in gains["11"]) == 127)
check_true("text 5", "gains across cells are not 511 of 512",
           sum(map(len, gains.values())) == 512 and sum(x > 0 for g in gains.values() for x in g) == 511)

# --- Report ----------------------------------------------------------------
for group, n in counts.items():
    print(f"{group:18s} {n:4d} checks")
for message in failures:
    print("MISMATCH", message)
print(f"{sum(counts.values())} checks, {len(failures)} mismatches")
sys.exit(bool(failures))
