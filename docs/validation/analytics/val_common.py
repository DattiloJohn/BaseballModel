"""Shared pieces of the independent validation: connection, result log, frame comparison."""
import duckdb, numpy as np, os, pandas as pd
os.makedirs('/tmp/analytics_validation', exist_ok=True)
RESULTS = []
def con():
    return duckdb.connect('/Users/john/BaseballModel/data/warehouse.duckdb', read_only=True)
def record(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
import json
KNOWN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "known_residuals.json")
def _known():
    return json.load(open(KNOWN_FILE)) if os.path.exists(KNOWN_FILE) else {}
def _save_known(label, only_keys, bad_cells):
    known = _known(); known[label] = {"only": only_keys, "bad": bad_cells}
    json.dump(known, open(KNOWN_FILE, "w"), indent=1, sort_keys=True)
def compare(name, mine, ref, keys, cols, tol=0.0, known=None):
    """known: label of a frozen set of traced residuals (known_residuals.json). The check passes when the
    mismatches are exactly that set: any new mismatch, or a traced one disappearing, fails it. WRITE_KNOWN=1 rewrites the set."""
    """Outer-join two frames on keys and compare every column; returns the mismatch frame."""
    j = mine[keys + cols].merge(ref[keys + cols], on=keys, how="outer", suffixes=("_lib", "_raw"), indicator=True)
    only = j[j["_merge"] != "both"]
    both = j[j["_merge"] == "both"]
    bad = pd.DataFrame()
    cells = 0
    for c in cols:
        a, b = both[c + "_lib"].astype(float), both[c + "_raw"].astype(float)
        d = (a - b).abs()
        cells += len(d)
        m = both[(d > tol) | (a.isna() ^ b.isna())]
        if len(m):
            bad = pd.concat([bad, m[keys + [c + "_lib", c + "_raw"]].assign(column=c)])
    only_keys = sorted(["|".join(str(r[k]) for k in keys) + "|" + r["_merge"] for _, r in only.iterrows()])
    bad_cells = sorted(["|".join(str(r[k]) for k in keys) + "|" + r["column"] for _, r in bad.iterrows()]) if len(bad) else []
    detail = f"{len(both):,} keys x {len(cols)} columns = {cells:,} cells; keys only in one side: {len(only)}; mismatched cells: {len(bad)}"
    if known is None:
        record(name, len(only) == 0 and bad.empty, detail)
    else:
        if os.environ.get("WRITE_KNOWN"): _save_known(known, only_keys, bad_cells)
        k = _known().get(known, {"only": [], "bad": []})
        new = (set(only_keys) ^ set(k["only"])) | (set(bad_cells) ^ set(k["bad"]))
        record(name + "  (residuals frozen to the traced set)", not new, detail + f"; differs from the traced set in {len(new)} cells")
    return only, bad
