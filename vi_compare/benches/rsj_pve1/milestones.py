"""Compute the numbers quoted in RSJ main.tex sec 5.2/5.3 from a benchmark result dir.
usage: milestones.py DIR"""
import csv, statistics as st, sys, json
D = sys.argv[1]

def any_rows(n):
    rows = list(csv.DictReader(open(f"{D}/anytime_{n}.csv")))
    for r in rows:
        for k in r:
            if k != "solver":
                r[k] = float(r[k])
    return [r for r in rows if r["solver"] == "reference"], sorted([r for r in rows if r["solver"] == "sparse"], key=lambda r: r["iter"])

def first(rows, cond):
    for r in rows:
        if cond(r):
            return r
    return None

def maintained(rows, cond):
    t = None
    for r in rows:
        if cond(r):
            if t is None:
                t = r
        else:
            t = None
    return t

out = {}
for n in ["house", "lite"]:
    ref, sp = any_rows(n)
    m = {}
    conds = {
        "action_everywhere": lambda r: r["frac_policy"] >= 1.0,
        "reach_first": lambda r: r["reach_rate"] >= 1.0,
        "agree99": lambda r: r["policy_agree"] >= 0.99,
        "agree9999": lambda r: r["policy_agree"] >= 0.9999,
        "agree_all": lambda r: r["policy_agree"] >= 1.0,
        "exact99": lambda r: r["frac_exact"] >= 0.99,
    }
    for k, c in conds.items():
        a = first(ref, c); b = first(sp, c)
        m[k] = (a and round(a["t_sec"], 3), b and round(b["t_sec"], 3))
    a = maintained(ref, conds["reach_first"]); b = maintained(sp, conds["reach_first"])
    m["reach_maintained"] = (a and round(a["t_sec"], 3), b and round(b["t_sec"], 3))
    r1 = ref[0]
    m["sweep1"] = dict(t=r1["t_sec"], agree=100 * r1["policy_agree"], reach=100 * r1["reach_rate"])
    last = ref[-1]
    m["ref_last"] = dict(iter=last["iter"], t=last["t_sec"], exact=100 * last["frac_exact"], agree=100 * last["policy_agree"])
    # first sweep at which values stop changing (max_delta == 0)
    z = first(ref, lambda r: r["max_delta_s"] == 0)
    m["ref_stop"] = z and dict(iter=z["iter"], t=z["t_sec"], exact=100 * z["frac_exact"], agree=100 * z["policy_agree"])
    r01 = first(ref, lambda r: r["max_delta_s"] < 0.1)
    m["ref_below_0p1"] = r01 and dict(iter=r01["iter"], t=r01["t_sec"], exact=100 * r01["frac_exact"], agree=100 * r01["policy_agree"])
    if r01:
        later = [r for r in ref if r["t_sec"] > r01["t_sec"]]
        if later:
            pk = max(later, key=lambda r: r["max_delta_s"])
            m["ref_peak_after"] = dict(t=pk["t_sec"], dV=pk["max_delta_s"])
    m["ref_sweeps"] = len(ref)
    m["reach_dips"] = [(round(r["t_sec"], 1), r["reach_rate"]) for r in ref if r["t_sec"] > (m["reach_first"][0] or 1e9) and r["reach_rate"] < 1][:8]
    out[n] = m

sc = {}
for n in ["house", "lite", "fullext", "full"]:
    rows = list(csv.DictReader(l for l in open(f"{D}/scaling_{n}.csv") if not l.startswith("#")))
    by = {}
    for r in rows:
        by.setdefault(int(r["m"]), []).append(float(r["total_s"]))
    assert all(r["converged"] == "Y" for r in rows), n
    stats = {mm: (round(st.mean(v), 3), round(st.stdev(v), 3), len(v)) for mm, v in sorted(by.items())}
    best = min(stats, key=lambda k: stats[k][0])
    sc[n] = dict(best=best, stats=stats)
out["scaling"] = sc
print(json.dumps(out, indent=1))
