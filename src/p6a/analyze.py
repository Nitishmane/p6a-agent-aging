"""Trend tests, rejuvenation costs and figures.

  python -m p6a.analyze --runs soak-r1-1 soak-r2-1 ... --out tables/trend   (runtime soaks)
  python -m p6a.analyze --agent-runs agent-a1-compaction ... --out tables/rejuv

Method per series (steady state only):
  warm-up   MSER-5 truncation point, capped at half the series
  trend     Mann-Kendall with the Hamed-Rao autocorrelation correction (pymannkendall)
  slope     Sen slope per hour; 95% CI from the rank method (Gilbert 1987) using the
            corrected variance; also a moving-block bootstrap of the OLS slope, 10,000 resamples
  TTE       time to exhaustion = (limit - last level) / Sen slope, for rising resources
"""
import argparse
import math
import resource

import numpy as np
import pandas as pd
import pymannkendall as mk
from scipy import stats

from .anon import redact
from .common import RAW, RESULTS, read_jsonl

RNG_SEED = 7
N_BOOT = 10_000
HOST_MEM = 64 * 2**30

RUNTIME_SERIES = {  # column -> (unit scale, unit label, exhaustion limit or None)
    "rt_footprint": (2**20, "MiB", HOST_MEM), "rt_rss": (2**20, "MiB", HOST_MEM), "rt_vms": (2**30, "GiB", None), "rt_fds": (1, "fds", "fd_limit"),
    "rt_threads": (1, "threads", None), "host_swap_used": (2**20, "MiB", None),
    "rt_vram_bytes": (2**20, "MiB", None), "rt_cache_bytes": (2**20, "MiB", None),
    "lat_p50": (1, "s", None), "lat_p99": (1, "s", None), "ttft_p50": (1, "s", None),
    "tps_mean": (1, "tok/s", None), "host_power_mw": (1000, "W", None), "harness_footprint": (2**20, "MiB", None),
}
AGENT_SERIES = {
    "agent_footprint": (2**20, "MiB", HOST_MEM), "agent_rss": (2**20, "MiB", HOST_MEM), "agent_fds": (1, "fds", "fd_limit"),
    "agent_threads": (1, "threads", None), "rt_rss": (2**20, "MiB", HOST_MEM), "rt_footprint": (2**20, "MiB", HOST_MEM),
    "st_ckpt_bytes": (2**20, "MiB", None), "st_store_bytes": (2**20, "MiB", None),
    "st_history_bytes": (2**20, "MiB", None), "st_mem_items": (1, "items", None),
}


def mser5(x: np.ndarray) -> int:
    """MSER-5 warm-up truncation: returns the index of the first steady-state sample."""
    m = len(x) // 5
    if m < 4:
        return 0
    b = x[: m * 5].reshape(m, 5).mean(axis=1)
    best, best_d = 0, math.inf
    for d in range(m // 2):
        tail = b[d:]
        v = tail.var() / len(tail)
        if v < best_d:
            best, best_d = d, v
    return best * 5


def mk_test(x):
    """Hamed-Rao corrected Mann-Kendall; falls back to the original test when the correction is undefined."""
    r = mk.hamed_rao_modification_test(x)
    if math.isfinite(r.var_s) and r.var_s > 0:
        return r, "hamed_rao"
    return mk.original_test(x), "original"


def sen_ci(x: np.ndarray, t_h: np.ndarray, var_s: float, alpha=0.05):
    i, j = np.triu_indices(len(x), 1)
    dt = t_h[j] - t_h[i]
    ok = dt > 0
    slopes = np.sort((x[j] - x[i])[ok] / dt[ok])
    n = len(slopes)
    c = stats.norm.ppf(1 - alpha / 2) * math.sqrt(max(var_s, 0))
    lo = int(max(0, math.floor((n - c) / 2)))
    hi = int(min(n - 1, math.ceil((n + c) / 2)))
    return float(np.median(slopes)), float(slopes[lo]), float(slopes[hi])


def block_boot_ols(x, t_h, rng, n_boot=N_BOOT):
    n = len(x)
    blk = max(2, int(round(n ** (1 / 3))))
    starts_max = n - blk
    k = math.ceil(n / blk)
    tc = t_h - t_h.mean()
    beta = np.polyfit(t_h, x, 1)[0]
    resid = x - (beta * tc + x.mean())
    out = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, starts_max + 1, size=k)
        idx = (s[:, None] + np.arange(blk)).ravel()[:n]
        xb = beta * tc + x.mean() + resid[idx]
        out[b] = np.dot(tc, xb - xb.mean()) / np.dot(tc, tc)
    return float(beta), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def trend_row(df, col, scale, unit, limit, rng, label, warmup_h=None):
    """warmup_h=None: MSER-5 warm-up cut; a number: drop the first warmup_h hours instead."""
    s = df[["elapsed_s", col]].dropna()
    if "paused" in df:  # thermal-control runs: trend only over loaded samples
        s = s[~df.loc[s.index, "paused"].fillna(False).astype(bool)]
    if len(s) < 20 or s[col].nunique() < 2:
        return {"run": label, "series": col, "unit": unit, "n": len(s), "note": "too few or constant"}
    x = s[col].to_numpy(float) / scale
    t_h = s["elapsed_s"].to_numpy(float) / 3600
    if warmup_h is None:
        w = mser5(x)
    else:
        w = int(np.searchsorted(t_h, t_h[0] + warmup_h))
        if len(x) - w < 20:
            return {"run": label, "series": col, "unit": unit, "n": len(x) - w, "note": "too short after fixed warm-up"}
    x, t_h = x[w:], t_h[w:]
    # thin to at most 2000 points for the O(n^2) Sen slope; keeps every k-th sample
    k = max(1, len(x) // 2000)
    xs, ts = x[::k], t_h[::k]
    r, method = mk_test(xs)
    sen, lo, hi = sen_ci(xs, ts, r.var_s)
    ols, olo, ohi = block_boot_ols(x, t_h, rng)
    row = {"run": label, "series": col, "unit": unit, "n": len(x), "warmup": "mser5" if warmup_h is None else f"fixed_{warmup_h:g}h",
           "warmup_h": float(t_h[0]) if len(t_h) else None,
           "span_h": float(t_h[-1] - t_h[0]), "mk_method": method, "mk_trend": r.trend, "mk_p": r.p, "mk_tau": r.Tau,
           "sen_per_h": sen, "sen_lo": lo, "sen_hi": hi, "ols_per_h": ols, "ols_lo": olo, "ols_hi": ohi,
           "start": float(np.median(x[:20])), "end": float(np.median(x[-20:]))}
    if limit == "fd_limit":
        limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if limit and sen > 0 and lo > 0:
        row["tte_h"] = (limit / scale - row["end"]) / sen
        row["tte_h_lo"] = (limit / scale - row["end"]) / hi
        row["tte_h_hi"] = (limit / scale - row["end"]) / lo
    return row


def runtime_trends(runs, out):
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for run in runs:
        df = pd.DataFrame(read_jsonl(RAW / run / "samples.jsonl"))
        if df.empty:
            continue
        for col, (scale, unit, limit) in RUNTIME_SERIES.items():
            if col in df:
                rows.append(trend_row(df, col, scale, unit, limit, rng, run))
    return write(pd.DataFrame(rows), out)


def bootstrap_mean(x, rng, n_boot=N_BOOT):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (None, None, None)
    bs = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def agent_tables(runs, out):
    rng = np.random.default_rng(RNG_SEED)
    trend_rows, act_rows, lat_rows = [], [], []
    for run in runs:
        d = RAW / run
        samp = pd.DataFrame(read_jsonl(d / "samples.jsonl"))
        inter = pd.DataFrame(read_jsonl(d / "interactions.jsonl"))
        probes = pd.DataFrame(read_jsonl(d / "probes.jsonl"))
        acts = read_jsonl(d / "actions.jsonl")
        if not samp.empty:
            for col, (scale, unit, limit) in AGENT_SERIES.items():
                if col in samp:
                    trend_rows.append(trend_row(samp, col, scale, unit, limit, rng, run))
        if not inter.empty:
            ok = inter[inter.get("ok", True) == True]  # noqa: E712
            for col in ("total_s", "retrieval_s", "llm_s", "mem_write_s", "ctx_tokens"):
                if col in ok and ok[col].notna().sum() > 20:
                    v = ok[["n", col]].dropna()
                    r, _ = mk_test(v[col].to_numpy(float))
                    sen, lo, hi = sen_ci(v[col].to_numpy(float), v["n"].to_numpy(float), r.var_s)
                    lat_rows.append({"run": run, "series": col, "per": "interaction", "n": len(v),
                                     "mk_trend": r.trend, "mk_p": r.p, "sen_per_1000": sen * 1000,
                                     "sen_lo": lo * 1000, "sen_hi": hi * 1000,
                                     "first100_mean": float(v[col].head(100).mean()),
                                     "last100_mean": float(v[col].tail(100).mean())})
        for a in acts:
            delayed = backlog_start = backlog_end = 0
            if not inter.empty:
                # Arrivals during the action, plus only the backlog the action itself added. Backlog
                # already waiting at t_start (e.g. behind the pre-action probe) is probe overhead, not
                # the action's cost (NOTES-analysis.md).
                def backlog(t):
                    return int(((inter["t_arrive"] <= t) & (inter["t_start"] > t)).sum())
                in_win = (inter["t_arrive"] >= a["t_start"]) & (inter["t_arrive"] <= a["t_end"])
                backlog_start, backlog_end = backlog(a["t_start"]), backlog(a["t_end"])
                delayed = int(in_win.sum())
            pre = probes[(probes["n"] == a["n"]) & (probes["tag"] == "pre_action")] if not probes.empty else []
            post = probes[(probes["n"] == a["n"]) & (probes["tag"] == "post_action")] if not probes.empty else []
            row = {"run": run, "action": a["action"], "n": a["n"], "downtime_s": a["downtime_s"],
                   "requests_delayed": delayed, "backlog_at_start": backlog_start,
                   "backlog_at_end": backlog_end, "acc_before": a["acc_before"], "acc_after": a["acc_after"]}
            if len(pre) and len(pre) == len(post):
                m = pd.merge(pre[["probe_id", "correct"]], post[["probe_id", "correct"]], on="probe_id")
                b = int(((m.correct_x) & (~m.correct_y)).sum())
                c = int(((~m.correct_x) & (m.correct_y)).sum())
                row.update(lost=b, gained=c,
                           mcnemar_p=float(stats.binomtest(b, b + c).pvalue) if b + c else 1.0)
            row.update({f"before_{k}": v for k, v in a["stats_before"].items() if k != "t"})
            row.update({f"after_{k}": v for k, v in a["stats_after"].items() if k != "t"})
            act_rows.append(row)
    write(pd.DataFrame(trend_rows), out + "-resource")
    write(pd.DataFrame(lat_rows), out + "-per-interaction")
    adf = pd.DataFrame(act_rows)
    if not adf.empty:
        summ = []
        for (run, action), g in adf.groupby(["run", "action"]):
            dm = bootstrap_mean(g["downtime_s"], rng)
            summ.append({"run": run, "action": action, "count": len(g), "downtime_mean_s": dm[0],
                         "downtime_lo": dm[1], "downtime_hi": dm[2],
                         "delayed_total": int(g["requests_delayed"].sum()),
                         "acc_before_mean": g["acc_before"].mean(), "acc_after_mean": g["acc_after"].mean(),
                         "facts_lost": int(g.get("lost", pd.Series([0])).sum())})
        write(pd.DataFrame(summ), out + "-summary")
    return write(adf, out + "-actions")


def write(df, out, tex=True):
    """CSV (and a LaTeX version unless tex=False), both passed through anon.redact before writing."""
    path = RESULTS / f"{out}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(redact(df.to_csv(index=False)))
    if tex and not df.empty:
        num = df.select_dtypes("number").columns
        path.with_suffix(".tex").write_text(redact(df.to_latex(
            index=False, float_format="%.4g", columns=[c for c in df.columns if c in num or df[c].dtype == object][:14])))
    print(f"wrote {path} ({len(df)} rows)")
    return df


def figures(runs, cols, out, x="elapsed_s"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(cols), 1, figsize=(6.5, 1.8 * len(cols)), sharex=True)
    axes = np.atleast_1d(axes)
    for run in runs:
        df = pd.DataFrame(read_jsonl(RAW / run / "samples.jsonl"))
        if df.empty:
            continue
        for ax, (col, scale, unit) in zip(axes, cols):
            if col in df:
                ax.plot(df[x] / 3600, df[col] / scale, lw=0.8, label=run)
                ax.set_ylabel(f"{col}\n({unit})", fontsize=7)
    axes[-1].set_xlabel("hours")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    path = RESULTS / "figures" / f"{out}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--agent-runs", nargs="*", default=[])
    ap.add_argument("--out", required=True, help="path under results/p6a/, without extension")
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    if a.runs:
        runtime_trends(a.runs, a.out)
        if a.fig:
            figures(a.runs, [("rt_footprint", 2**20, "MiB"), ("rt_rss", 2**20, "MiB"), ("rt_fds", 1, "n"), ("lat_p50", 1, "s"),
                             ("tps_mean", 1, "tok/s"), ("host_power_mw", 1000, "W")], a.fig)
    if a.agent_runs:
        agent_tables(a.agent_runs, a.out)
        if a.fig:
            figures(a.agent_runs, [("agent_footprint", 2**20, "MiB"), ("agent_rss", 2**20, "MiB"), ("st_ckpt_bytes", 2**20, "MiB"),
                                   ("st_store_bytes", 2**20, "MiB"), ("st_mem_items", 1, "n")], a.fig)


if __name__ == "__main__":
    main()
