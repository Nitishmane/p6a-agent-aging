"""Build every final P6a table and figure from the runs that exist today.

  make report            (= PYTHONPATH=src .venv/bin/python -m p6a.report)

Agent runs: *-h1 (hosted model) are primary; *-v3 (local qwen3:8b) are a local-backend comparison
point; v2 and smoke runs are records only. Runtime soaks are local (R1, R2).
Only finished runs are used. A run is finished when its events.jsonl ends its last
start/resume with "stopped" (agent runs; plus all interactions done or a time cap) or
"finished" (soaks). For a run that is not finished, nothing but events.jsonl is read.
Missing runs are listed in tables/final/manifest.csv and skipped.

Outputs (results/p6a/):
  tables/final/manifest.csv              which expected runs exist and which were used
  tables/final/trend.csv                 trend table: runtime soaks (MSER-5 and fixed 1 h warm-up)
                                         and agent resources (Mann-Kendall, Sen slope CI, OLS block bootstrap)
  tables/final/agents-*.csv              analyze.agent_tables: resource, per-interaction, actions, summary
  tables/final/rejuv-cost.csv            rejuvenation cost per run x action
  tables/final/probe-accuracy.csv        scheduled probe accuracy per run x n, with bootstrap CI
  tables/final/probe-tests.csv           paired first-vs-last probe (McNemar) and corrected-vs-uncorrected
  tables/final/checkpoint-growth.csv     A1 checkpoint DB size vs interactions, and per-checkpoint mechanism
  tables/final/cost.csv                  API spend from cost.jsonl, by run and model, with total
  tables/final/smoke-summary.csv         smoke runs (valid ones only), pipeline numbers, not aging claims
  figures/final/*.pdf                    degradation curves, no titles
Statistics follow the master brief: 95% bootstrap CIs with 10,000 resamples (seed analyze.RNG_SEED),
exact McNemar for paired probe comparisons, effect sizes reported next to p-values.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from . import analyze as A
from . import hosted_report as H
from .anon import redact
from .common import RAW, RESULTS, read_jsonl

OUT_T = "tables/final"
OUT_F = RESULTS / "figures" / "final"
N_BOOT = A.N_BOOT

AGENTS = ["A1", "A2"]
CONDITIONS = ["none", "compaction", "pruning", "time_restart", "threshold_restart", "cache_flush"]
# the hosted arm replaced "cache_flush" with "context_reset" (SUBSTITUTIONS.md)
CONDITIONS_BY_SUFFIX = {"h1": [c if c != "cache_flush" else "context_reset" for c in CONDITIONS]}
# Agent run sets by run-id suffix. h1 (hosted model via OpenRouter) is primary. v3 (local qwen3:8b on
# R1) is reported as a local-backend comparison point, not as the claims. The v2 runs and smoke runs
# are records only. Any other agent-*-<suffix> run found on disk (for example the cache_flush
# replacement in h1) is picked up too.
AGENT_SETS = {"h1": ("hosted", "primary"), "v3": ("local", "comparison")}
COST_LEDGER = RESULTS / "cost.jsonl"
SOAK_RUNS = ["soak-r1-1", "soak-r2-1", "soak-r1-2", "soak-r2-2", "soak-r1-thermal"]
# Smoke runs that are valid for reporting. smoke-r1-cap and smoke-r1-soak (part A) ran with
# Qwen3 thinking on and are invalid (pilot.md item 1); they are deliberately not listed.
SMOKE_RUNTIME = ["smoke-r1-cap-v2", "smoke-r1-soak-v2", "smoke-r2-cap", "smoke-r2-soak"]
FIXED_WARMUP_H = 1.0
# validated categorical palette (dataviz default, light), fixed order per run
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


# ---------------------------------------------------------------- run discovery
def _events(run):
    return read_jsonl(RAW / run / "events.jsonl")


def _lines(path):
    if not path.exists():
        return 0
    with open(path) as f:
        return sum(1 for ln in f if ln.strip())


def agent_status(run):
    ev = _events(run)
    if not ev:
        return "missing", {}
    life = [e for e in ev if e.get("event") in ("start", "resume", "stopped")]
    args = next((e.get("args", {}) for e in ev if e.get("event") == "start"), {})
    if not life or life[-1]["event"] != "stopped":
        return "in_progress", args
    n_done = _lines(RAW / run / "interactions.jsonl")
    if n_done >= args.get("interactions", 10**9):
        return "finished", args
    if any(e.get("event") == "time_cap" for e in ev):
        return "finished_time_cap", args
    return "interrupted", args


def soak_status(run):
    ev = _events(run)
    if not ev:
        return "missing", {}
    life = [e for e in ev if e.get("event") in ("start", "resume", "finished")]
    args = next((e.get("args", {}) for e in ev if e.get("event") == "start"), {})
    if life and life[-1]["event"] == "finished":
        return "finished", args
    return "in_progress", args


def run_suffix(run):
    return run.rsplit("-", 1)[-1]


def discover():
    rows = []
    for suffix, (backend, role) in AGENT_SETS.items():
        expected = [f"agent-{a.lower()}-{c}-{suffix}" for a in AGENTS for c in CONDITIONS_BY_SUFFIX.get(suffix, CONDITIONS)]
        found = sorted(p.name for p in RAW.glob(f"agent-a[12]-*-{suffix}") if p.is_dir())
        for r in expected + [f for f in found if f not in expected]:
            st, args = agent_status(r)
            rows.append({"run": r, "kind": "agent", "backend": backend, "role": role, "status": st,
                         "used": st.startswith("finished"), "agent": args.get("agent") or r.split("-")[1].upper(),
                         "condition": args.get("rejuv") or r.split("-", 2)[2].rsplit("-", 1)[0]})
    for r in SOAK_RUNS:
        st, args = soak_status(r)
        rows.append({"run": r, "kind": "soak", "backend": "local", "role": "primary", "status": st, "used": st == "finished",
                     "agent": args.get("runtime"), "condition": "thermal_control" if args.get("pause_every_min") else "soak"})
    m = pd.DataFrame(rows)
    A.write(m, f"{OUT_T}/manifest")
    return m


# ---------------------------------------------------------------- helpers
def boot_ci(x, rng, stat=np.mean):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    bs = stat(x[idx], axis=1)
    return float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_diff_ci(before, after, rng):
    """Mean of (after - before) over paired binary outcomes, paired bootstrap CI."""
    d = np.asarray(after, float) - np.asarray(before, float)
    return boot_ci(d, rng)


def mcnemar(b, c):
    """Exact McNemar: b = correct->wrong, c = wrong->correct."""
    return float(stats.binomtest(b, b + c).pvalue) if b + c else 1.0


def load_probes(run):
    """probes.jsonl as a frame; records from cases v1 lack the correction fields, so default them."""
    p = pd.DataFrame(read_jsonl(RAW / run / "probes.jsonl"))
    if p.empty:
        return p
    for c in ("corrected", "stale_answer_given"):
        p[c] = p[c].fillna(False).astype(bool) if c in p else False
    p["correct"] = p["correct"].astype(bool)
    return p


def interactions_at(run, t):
    """Interactions completed by wall time t (works across restarts, unlike in-process counters)."""
    inter = pd.DataFrame(read_jsonl(RAW / run / "interactions.jsonl"))
    if inter.empty:
        return np.zeros(len(t))
    ends = np.sort(inter["t_end"].to_numpy(float))
    return np.searchsorted(ends, np.asarray(t, float), side="right")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cycler import cycler
    plt.rcParams.update({"axes.prop_cycle": cycler(color=PALETTE), "font.size": 7, "axes.grid": True,
                         "grid.color": "#dddddd", "grid.linewidth": 0.5, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 1.2, "pdf.fonttype": 42})
    return plt


def _save(fig, name):
    OUT_F.mkdir(parents=True, exist_ok=True)
    path = OUT_F / f"{name}.pdf"
    fig.savefig(path)
    print(f"wrote {path}")


def _color(run, runs):
    return PALETTE[runs.index(run) % len(PALETTE)]


# ---------------------------------------------------------------- 1. trend table
def trend_table(soaks, agents):
    rng = np.random.default_rng(A.RNG_SEED)
    rows = []
    for run in soaks:
        df = pd.DataFrame(read_jsonl(RAW / run / "samples.jsonl"))
        if df.empty:
            continue
        for col, (scale, unit, limit) in A.RUNTIME_SERIES.items():
            if col in df:
                for w in (None, FIXED_WARMUP_H):
                    rows.append({"kind": "runtime_soak", **A.trend_row(df, col, scale, unit, limit, rng, run, warmup_h=w)})
    res = A.agent_tables(agents, f"{OUT_T}/agents") if agents else pd.DataFrame()
    agent_res = pd.read_csv(RESULTS / f"{OUT_T}/agents-resource.csv") if agents else pd.DataFrame()
    if not agent_res.empty:
        agent_res.insert(0, "kind", "agent_resource")
        rows += agent_res.to_dict("records")
    t = pd.DataFrame(rows)
    if t.empty:
        print("trend table: no finished runs, skipped")
        return res
    if "mk_p" in t:
        # aging signal: significant monotone trend AND Sen CI excluding zero (both directions kept)
        t["aging_signal"] = (t["mk_p"] < 0.05) & ((t["sen_lo"] > 0) | (t["sen_hi"] < 0))
    A.write(t, f"{OUT_T}/trend")
    return res


# ---------------------------------------------------------------- 2. probes
def probe_tables(agents):
    rng = np.random.default_rng(A.RNG_SEED)
    acc_rows, test_rows = [], []
    for run in agents:
        p = load_probes(run)
        if p.empty:
            continue
        sch = p[p["tag"] == "scheduled"]
        for n, g in sch.groupby("n"):
            m, lo, hi = boot_ci(g["correct"], rng)
            cor = g[g["corrected"]]
            sm, slo, shi = boot_ci(cor["stale_answer_given"].astype(float), rng) if len(cor) else (np.nan,) * 3
            acc_rows.append({"run": run, "n": int(n), "eligible": len(g), "correct": int(g["correct"].sum()),
                             "acc": m, "acc_lo": lo, "acc_hi": hi,
                             "acc_uncorrected": g.loc[~g["corrected"], "correct"].mean(),
                             "n_corrected": len(cor), "acc_corrected": cor["correct"].mean() if len(cor) else np.nan,
                             "stale_given": int(cor["stale_answer_given"].sum()) if len(cor) else 0,
                             "stale_rate_corrected": sm, "stale_lo": slo, "stale_hi": shi})
        if sch["n"].nunique() >= 2:
            first, last = sch[sch["n"] == sch["n"].min()], sch[sch["n"] == sch["n"].max()]
            m = pd.merge(first[["probe_id", "correct"]], last[["probe_id", "correct"]], on="probe_id")
            b = int((m.correct_x & ~m.correct_y).sum())
            c = int((~m.correct_x & m.correct_y).sum())
            d, dlo, dhi = paired_diff_ci(m.correct_x, m.correct_y, rng)
            test_rows.append({"run": run, "test": f"scheduled probe n={sch['n'].min()} vs n={sch['n'].max()} (paired, common facts)",
                              "pairs": len(m), "lost": b, "gained": c, "mcnemar_p": mcnemar(b, c),
                              "effect": d, "effect_lo": dlo, "effect_hi": dhi, "effect_unit": "accuracy difference"})
            g = last
            x1, x0 = g.loc[g["corrected"], "correct"].to_numpy(float), g.loc[~g["corrected"], "correct"].to_numpy(float)
            if len(x1) and len(x0):
                bs = (x1[rng.integers(0, len(x1), (N_BOOT, len(x1)))].mean(1)
                      - x0[rng.integers(0, len(x0), (N_BOOT, len(x0)))].mean(1))
                tab = [[int(x1.sum()), int(len(x1) - x1.sum())], [int(x0.sum()), int(len(x0) - x0.sum())]]
                test_rows.append({"run": run, "test": f"corrected vs uncorrected facts at n={sch['n'].max()} (unpaired)",
                                  "pairs": len(x1) + len(x0), "wrong_corrected": tab[0][1], "n_corrected": len(x1),
                                  "wrong_uncorrected": tab[1][1], "n_uncorrected": len(x0),
                                  "mcnemar_p": np.nan, "fisher_p": float(stats.fisher_exact(tab)[1]),
                                  "effect": x1.mean() - x0.mean(), "effect_lo": float(np.percentile(bs, 2.5)),
                                  "effect_hi": float(np.percentile(bs, 97.5)), "effect_unit": "accuracy difference"})
    acc = pd.DataFrame(acc_rows)
    if not acc.empty:
        A.write(acc, f"{OUT_T}/probe-accuracy")
    if test_rows:
        A.write(pd.DataFrame(test_rows), f"{OUT_T}/probe-tests")
    return acc


# ---------------------------------------------------------------- 3. rejuvenation cost
def rejuv_table(manifest, adf):
    if adf is None or adf.empty:
        print("rejuvenation cost table: no finished action runs yet, skipped")
        return
    rng = np.random.default_rng(A.RNG_SEED)
    used = manifest[manifest["used"] & (manifest["kind"] == "agent")].set_index("run")
    rows = []
    for (run, action), g in adf.groupby(["run", "action"]):
        agent = used.loc[run, "agent"] if run in used.index else None
        p = load_probes(run)
        if p.empty:
            continue
        pre, post = p[p["tag"] == "pre_action"], p[p["tag"] == "post_action"]
        pairs = pd.merge(pre[["n", "probe_id", "correct", "corrected", "stale_answer_given"]],
                         post[["n", "probe_id", "correct", "stale_answer_given"]], on=["n", "probe_id"],
                         suffixes=("_pre", "_post"))
        b = int((pairs.correct_pre & ~pairs.correct_post).sum())
        c = int((~pairs.correct_pre & pairs.correct_post).sum())
        d, dlo, dhi = paired_diff_ci(pairs.correct_pre, pairs.correct_post, rng) if len(pairs) else (np.nan,) * 3
        cor = pairs[pairs["corrected"]]
        dm = boot_ci(g["downtime_s"], rng)
        ev = pd.DataFrame(_events(run))
        probe_s = ev.loc[(ev.get("event") == "probe") & ev.get("tag", pd.Series(dtype=str)).isin(["pre_action", "post_action"]),
                         "seconds"] if "tag" in ev else pd.Series(dtype=float)
        row = {"run": run, "agent": agent, "action": action, "actions": len(g),
               "downtime_mean_s": dm[0], "downtime_lo": dm[1], "downtime_hi": dm[2],
               "downtime_max_s": g["downtime_s"].max(),
               "requests_delayed_total": int(g["requests_delayed"].sum()),
               "requests_delayed_mean": g["requests_delayed"].mean(),
               "backlog_at_start_mean": g["backlog_at_start"].mean(), "backlog_at_end_mean": g["backlog_at_end"].mean(),
               "acc_before_mean": g["acc_before"].mean(), "acc_after_mean": g["acc_after"].mean(),
               "acc_change": d, "acc_change_lo": dlo, "acc_change_hi": dhi,
               "facts_lost": b, "facts_gained": c, "mcnemar_p": mcnemar(b, c), "probe_pairs": len(pairs),
               "stale_rate_before": cor["stale_answer_given_pre"].mean() if len(cor) else np.nan,
               "stale_rate_after": cor["stale_answer_given_post"].mean() if len(cor) else np.nan,
               "corrected_pairs": len(cor), "probe_overhead_mean_s": probe_s.mean() if len(probe_s) else np.nan}
        # cumulative cost against the same agent with no action, at the same n (paired on facts)
        ref = f"agent-{str(agent).lower()}-none-{run_suffix(run)}"  # same backend
        if agent and ref in used.index and ref != run:
            rp = load_probes(ref)
            rp = rp[rp["tag"] == "scheduled"][["n", "probe_id", "correct"]]
            m = pd.merge(post[["n", "probe_id", "correct"]], rp, on=["n", "probe_id"], suffixes=("_act", "_none"))
            if len(m):
                bb = int((m.correct_none & ~m.correct_act).sum())
                cc = int((~m.correct_none & m.correct_act).sum())
                e, elo, ehi = paired_diff_ci(m.correct_none, m.correct_act, rng)
                row.update(vs_none_pairs=len(m), vs_none_lost=bb, vs_none_gained=cc, vs_none_mcnemar_p=mcnemar(bb, cc),
                           vs_none_effect=e, vs_none_lo=elo, vs_none_hi=ehi)
        rows.append(row)
    A.write(pd.DataFrame(rows), f"{OUT_T}/rejuv-cost")


# ---------------------------------------------------------------- 4. checkpoint growth (A1)
def checkpoint_growth(agents):
    rng = np.random.default_rng(A.RNG_SEED)
    rows, panels = [], []
    for run in [r for r in agents if r.startswith("agent-a1-")]:
        s = pd.DataFrame(read_jsonl(RAW / run / "samples.jsonl"))
        if s.empty or "st_ckpt_bytes" not in s:
            continue
        s = s[["t", "st_ckpt_bytes"]].dropna()
        s["n"] = interactions_at(run, s["t"])
        s = s[(s["n"] >= 50) & (s["st_ckpt_bytes"] > 0)]
        if len(s) < 20:
            continue
        n, y = s["n"].to_numpy(float), s["st_ckpt_bytes"].to_numpy(float)
        b, blo, bhi = A.block_boot_ols(np.log(y), np.log(n), rng)
        lin, quad = np.polyfit(n, y, 1), np.polyfit(n, y, 2)
        r2 = lambda f: 1 - np.sum((y - np.polyval(f, n)) ** 2) / np.sum((y - y.mean()) ** 2)  # noqa: E731
        row = {"run": run, "source": "samples: DB file size vs interactions", "points": len(s),
               "n_max": int(n.max()), "db_bytes_end": float(y[-1]),
               "power_exponent": b, "power_lo": blo, "power_hi": bhi,
               "r2_linear": r2(lin), "r2_quadratic": r2(quad), "quad_coef_bytes_per_n2": quad[0],
               "pred_bytes_at_n10000_quadratic": float(np.polyval(quad, 10_000))}
        # per-checkpoint sizes, exported before the DB was deleted (tables/v3-<a1-cond>-checkpoint-sizes.csv)
        csv = H._ckpt_csv(run)  # tables/<run>-checkpoint-sizes.csv (h1) or tables/v3-<a1-cond>-... (v3)
        ck = None
        if csv is not None:
            ck = pd.read_csv(csv)
            per = len(ck) / n.max() if n.max() else np.nan
            if abs(per - round(per)) < 1e-9:  # LangGraph writes a fixed number of checkpoints per invoke
                per = int(round(per))
                ck["n"] = np.arange(len(ck)) // per + 1
                sl, slo, shi = A.block_boot_ols(ck["checkpoint_bytes"].to_numpy(float), ck["n"].to_numpy(float), rng)
                total = float((ck["checkpoint_bytes"] + ck["metadata_bytes"]).sum())
                row.update(ckpt_rows=len(ck), ckpts_per_interaction=per,
                           ckpt_bytes_per_interaction=sl, ckpt_slope_lo=slo, ckpt_slope_hi=shi,
                           ckpt_last_bytes=float(ck["checkpoint_bytes"].iloc[-1]),
                           sum_ckpt_bytes=total, sum_over_db_size=total / y[-1],
                           implied_quad_coef=per * sl / 2)
            else:
                row["note"] = f"{csv.name}: {len(ck)} rows not a multiple of {int(n.max())} interactions; mechanism fit skipped"
                ck = None
        rows.append(row)
        panels.append((run, s, quad, ck))
    if not rows:
        print("checkpoint growth: no finished A1 runs, skipped")
        return
    A.write(pd.DataFrame(rows), f"{OUT_T}/checkpoint-growth")
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.4))
    runs = [p[0] for p in panels]
    for run, s, quad, ck in panels:
        col = _color(run, runs)
        lab = run.removeprefix("agent-")
        ax[0].plot(s["n"], s["st_ckpt_bytes"] / 2**30, color=col, label=f"{lab} DB size")
        xx = np.linspace(0, s["n"].max(), 200)
        ax[0].plot(xx, np.polyval(quad, xx) / 2**30, color=col, ls=":", lw=1, label=f"{lab} quadratic fit")
        if ck is not None:
            ax[1].plot(ck["n"], ck["checkpoint_bytes"] / 2**20, ".", ms=1.5, color=col, label=lab)
            cum = (ck["checkpoint_bytes"] + ck["metadata_bytes"]).cumsum() / 2**30
            ax[0].plot(ck["n"], cum, color=col, ls="--", lw=1, label=f"{lab} sum of checkpoints")
    ax[0].set_xlabel("interactions")
    ax[0].set_ylabel("checkpoint DB (GiB)")
    ax[0].legend(fontsize=6, frameon=False)
    ax[1].set_xlabel("interactions")
    ax[1].set_ylabel("size of one checkpoint (MiB)")
    if len(runs) > 1:
        ax[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    _save(fig, "checkpoint-growth")
    plt.close(fig)


# ---------------------------------------------------------------- 5. figures
def agent_figures(agents, acc):
    plt = _plt()
    cols = [("agent_footprint", 2**20, "agent footprint (MiB)"), ("agent_rss", 2**20, "agent RSS (MiB)"),
            ("rt_footprint", 2**30, "R1 footprint (GiB)"), ("st_store_bytes", 2**20, "memory store (MiB)"),
            ("st_mem_items", 1, "memory items")]
    fig, axes = plt.subplots(len(cols), 1, figsize=(6.5, 1.5 * len(cols)), sharex=True)
    for run in agents:
        s = pd.DataFrame(read_jsonl(RAW / run / "samples.jsonl"))
        if s.empty:
            continue
        x = interactions_at(run, s["t"])
        for ax, (c, sc, lab) in zip(axes, cols):
            if c in s:
                ax.plot(x, s[c] / sc, lw=0.8, color=_color(run, agents), label=run.removeprefix("agent-"))
                ax.set_ylabel(lab)
    axes[-1].set_xlabel("interactions completed")
    if len(agents) > 1:
        axes[0].legend(fontsize=6, frameon=False, ncol=3)
    fig.tight_layout()
    _save(fig, "agents-resources")
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 4.5), sharex=True)
    for run in agents:
        i = pd.DataFrame(read_jsonl(RAW / run / "interactions.jsonl"))
        if i.empty:
            continue
        i = i[i.get("ok", True) == True].sort_values("n")  # noqa: E712
        for ax, (c, lab) in zip(axes, [("total_s", "interaction time (s)\nrolling median, 50"),
                                        ("ctx_tokens", "prompt tokens\nrolling median, 50"),
                                        ("queue_delay_s", "queue delay (s)")]):
            if c in i:
                y = i[c] if c == "queue_delay_s" else i[c].rolling(50, min_periods=10).median()
                ax.plot(i["n"], y, lw=0.8, color=_color(run, agents), label=run.removeprefix("agent-"))
                ax.set_ylabel(lab)
    axes[-1].set_xlabel("interaction index")
    if len(agents) > 1:
        axes[0].legend(fontsize=6, frameon=False, ncol=3)
    fig.tight_layout()
    _save(fig, "agents-latency")
    plt.close(fig)

    if acc is not None and not acc.empty:
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True)
        for run, g in acc.groupby("run"):
            col = _color(run, agents)
            lab = run.removeprefix("agent-")
            axes[0].errorbar(g["n"], g["acc"], yerr=[g["acc"] - g["acc_lo"], g["acc_hi"] - g["acc"]],
                             color=col, marker="o", ms=4, capsize=2, lw=1, label=lab)
            axes[1].plot(g["n"], g["acc_uncorrected"], color=col, marker="o", ms=4, lw=1, label=f"{lab} never corrected")
            axes[1].plot(g["n"], g["acc_corrected"], color=col, marker="s", ms=4, lw=1, ls="--", label=f"{lab} corrected")
        axes[0].set_ylabel("probe accuracy")
        axes[0].set_ylim(0, 1.05)
        for ax in axes:
            ax.set_xlabel("interactions")
        axes[1].legend(fontsize=6, frameon=False)
        if acc["run"].nunique() > 1:
            axes[0].legend(fontsize=6, frameon=False)
        fig.tight_layout()
        _save(fig, "probe-accuracy")
        plt.close(fig)


def soak_figures(soaks):
    if not soaks:
        print("runtime soak figures: no finished soaks yet, skipped")
        return
    _plt()
    for rt in ("r1", "r2"):
        runs = [r for r in soaks if r.startswith(f"soak-{rt}-")]
        if runs:  # analyze.figures writes figures/<out>.pdf
            A.figures(runs, [("rt_footprint", 2**30, "GiB"), ("rt_rss", 2**30, "GiB"), ("rt_fds", 1, "n"),
                             ("rt_threads", 1, "n"), ("lat_p50", 1, "s"), ("lat_p99", 1, "s"),
                             ("tps_mean", 1, "tok/s"), ("host_swap_used", 2**30, "GiB")], f"final/soak-{rt}")


# ---------------------------------------------------------------- 6. API cost
def cost_tables():
    """Cost ledger (one line per paid API call). Field names are read flexibly."""
    led = pd.DataFrame(read_jsonl(COST_LEDGER))
    if led.empty:
        print("cost: ledger empty (no paid API calls recorded), skipped")
        A.write(pd.DataFrame([{"calls": 0, "cost_usd": 0.0, "note": "cost.jsonl is empty"}]), f"{OUT_T}/cost")
        return
    pick = lambda *names: next((c for c in names if c in led), None)  # noqa: E731
    c_cost, c_in, c_out = pick("cost_usd", "cost"), pick("input_tokens", "prompt_tokens"), pick("output_tokens", "completion_tokens")
    c_run, c_model = pick("run_id", "run"), pick("model")
    led["_cost"] = pd.to_numeric(led[c_cost], errors="coerce").fillna(0.0) if c_cost else 0.0
    keys = [k for k in (c_run, c_model) if k]
    rng = np.random.default_rng(A.RNG_SEED)
    rows = []
    for key, g in (led.groupby(keys) if keys else [((), led)]):
        key = key if isinstance(key, tuple) else (key,)
        m, lo, hi = boot_ci(g["_cost"], rng)
        rows.append({**dict(zip(keys, key)), "calls": len(g), "cost_usd": g["_cost"].sum(),
                     "input_tokens": int(g[c_in].sum()) if c_in else None,
                     "output_tokens": int(g[c_out].sum()) if c_out else None,
                     "cost_per_call_mean": m, "cost_per_call_lo": lo, "cost_per_call_hi": hi,
                     "missing_cost": int(g[c_cost].isna().sum()) if c_cost else len(g)})
    t = pd.DataFrame(rows)
    total = {"calls": int(t["calls"].sum()), "cost_usd": float(t["cost_usd"].sum()),
             "input_tokens": t["input_tokens"].sum() if c_in else None,
             "output_tokens": t["output_tokens"].sum() if c_out else None}
    for k in keys:
        total[k] = "TOTAL"
    A.write(pd.concat([t, pd.DataFrame([total])], ignore_index=True), f"{OUT_T}/cost")


# ---------------------------------------------------------------- 7. smoke summary
def smoke_summary():
    rng = np.random.default_rng(A.RNG_SEED)
    rows = []
    for run in SMOKE_RUNTIME:
        req = pd.DataFrame(read_jsonl(RAW / run / "requests.jsonl"))
        smp = pd.DataFrame(read_jsonl(RAW / run / "samples.jsonl"))
        if req.empty:
            continue
        ok = req[req["ok"] == True]  # noqa: E712
        span = (req["t_send"] + req.get("latency_s", 0).fillna(0)).max() - req["t_send"].min()
        p50 = boot_ci(ok["latency_s"], rng, stat=np.median)
        row = {"run": run, "requests": len(req), "ok": len(ok), "timeouts": int(req["timeout"].sum()),
               "shed": int(req.get("shed", pd.Series(dtype=bool)).fillna(False).sum()),
               "span_s": span, "ok_per_s": len(ok) / span, "lat_p50_s": p50[0], "lat_p50_lo": p50[1], "lat_p50_hi": p50[2],
               "lat_p99_s": float(np.percentile(ok["latency_s"], 99)),
               "tok_per_s_mean": ok["tok_per_s"].mean() if "tok_per_s" in ok else np.nan}
        if not smp.empty:
            for c in ("rt_footprint", "rt_rss"):
                if c in smp:
                    v = smp[c][smp[c] > 0] / 2**30
                    row.update({f"{c}_min_gib": v.min(), f"{c}_median_gib": v.median(), f"{c}_max_gib": v.max()})
        rows.append(row)
    if rows:
        A.write(pd.DataFrame(rows), f"{OUT_T}/smoke-summary")


def main():
    m = discover()
    print(m[["run", "status", "used"]].to_string(index=False))
    agents = m[(m["kind"] == "agent") & m["used"]]["run"].tolist()
    soaks = m[(m["kind"] == "soak") & m["used"]]["run"].tolist()
    adf = trend_table(soaks, agents)
    acc = probe_tables(agents)
    rejuv_table(m, adf)
    checkpoint_growth(agents)
    if agents:
        agent_figures(agents, acc)
    H.run_all(m)  # hosted batch (h1): concurrency, latency split, aging measures, rejuvenation cost
    soak_figures(soaks)
    cost_tables()
    smoke_summary()
    (RESULTS / OUT_T / "README.txt").write_text(redact(
        "Generated by `make report` (src/p6a/report.py, src/p6a/hosted_report.py). Do not edit by hand.\n"
        f"Runs used: {json.dumps(agents + soaks)}\n"
        f"Runtime soaks finished: {len(soaks)} (soak sections are skipped until they exist; soaks start Dec 1).\n"))


if __name__ == "__main__":
    main()
