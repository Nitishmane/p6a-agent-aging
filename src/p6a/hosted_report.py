"""Hosted agent batch (run suffix h1): final tables and figures. Called from report.main().

Implements the 2026-11-13 analysis plan in NOTES-analysis.md:
  (a) concurrency: for every interaction, the number of batch runs active at its start (from
      hosted-batch.jsonl run_started / run_finished), plus the number of other runs' interactions in
      flight at that moment;
  (b) latency trends with concurrency as a covariate (OLS on interaction index + active runs, moving-block
      bootstrap of rows, 10,000 resamples) and within constant-concurrency stretches (Mann-Kendall + Sen);
      hosted-call time (api_chat_s, api_embed_s) is separated from agent-local time;
  (c) primary aging measures: process footprint/RSS, store growth (A1 checkpoints from the exported CSVs,
      A2 mem0 store and history), probe accuracy; rejuvenation cost per agent x action against none-h1;
  (d) no run hit the batch cap, so no resume job was needed (checked here and written to the manifest).

Host sleep. The host went into clamshell sleep during the batch. On macOS time.monotonic() stops while the
host sleeps, but time.time() does not, so every run's sampler shows wall-clock gaps that the monotonic
elapsed time does not. Sleep intervals (wall minus monotonic > 1 s between two samples) are derived per run
from samples.jsonl; intervals less than 10 min apart are merged into one disturbed period (the host cycled
through dark wakes). Interactions whose processing [t_start, t_end] overlaps a disturbed period are flagged
(spans_sleep) and excluded from latency fits; queue delays are also reported with the slept time removed
(queue_delay_awake_s). batch_end "hours" in hosted-batch.jsonl is monotonic time and so excludes the sleep.

Outputs (results/p6a/tables/final/, figures/final/), all prefixed "h1-":
  h1-batch-timeline.csv           batch events, wall vs monotonic hours, sleep windows
  h1-concurrency-stretches.csv    stretches of constant active-run count
  h1-interactions.csv             derived per-interaction table (a); CSV only
  h1-latency-model.csv            (b) OLS y ~ n + active_runs (and ~ n + other_inflight), block-bootstrap CIs
  h1-latency-stretches.csv        (b) Sen slope within constant-concurrency stretches
  h1-latency-concurrency.csv      (b) rank correlations of each component with concurrency
  h1-resources.csv                (c) footprint / RSS / store trends per 1,000 interactions
  h1-checkpoint-growth.csv        (c) A1 checkpoint bytes vs interactions: exponent and quadratic fit
  h1-pilot-vs-batch.csv           (b) 2-run pilot vs 9-run batch, first 150 interactions (between-concurrency contrast)
  h1-probe-accuracy.csv           (c) scheduled probe accuracy by n, stale-answer rate on corrected facts
  h1-probe-retest.csv             probe test-retest on the same agent state (scheduled vs pre-action probe at one n)
  h1-rejuv-actions.csv            every action: downtime, wall time, slept time, delays, backlog, accuracy
  h1-rejuv-cost.csv               per agent x action: counts, downtime CI, delays, accuracy, vs none-h1
                                  (vs_none_*: policy effect; aa_*: same comparison before the first action = A/A noise)
  figures: h1-concurrency, h1-latency-components, h1-resources, h1-checkpoint-growth, h1-probe-accuracy
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pymannkendall as mk
from scipy import stats

from . import analyze as A
from .common import RAW, RESULTS, read_jsonl

SUFFIX = "h1"
BATCH_LOG = RESULTS / "hosted-batch.jsonl"
OUT_T = "tables/final"
OUT_F = RESULTS / "figures" / "final"
N_BOOT = A.N_BOOT
SLEEP_GAP_S = 1.0           # wall minus monotonic gap between two samples that counts as host sleep
SLEEP_MERGE_S = 600.0       # sleep intervals closer than this form one disturbed period (dark-wake cycling)
MIN_LEVEL_ROWS = 20         # rows needed at each of >= 2 concurrency levels to estimate its coefficient
MIN_STRETCH_ROWS = 50       # rows needed in a constant-concurrency stretch for a within-stretch trend
CONDITIONS = ["none", "compaction", "pruning", "time_restart", "threshold_restart", "context_reset"]
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
COND_COLOR = dict(zip(CONDITIONS, PALETTE))

# per-interaction latency components; "hosted" = time inside API calls, "local" = agent-local time
COMPONENTS = {
    "total_s": ("mixed", "whole interaction (monotonic)"),
    "reply_chat_s": ("hosted", "reply chat call latency"),
    "api_chat_s": ("hosted", "all chat calls (A2: reply + mem0 extraction)"),
    "api_embed_s": ("hosted", "all embedding calls"),
    "local_s": ("local", "total_s - api_s: all agent-local time"),
    "local_store_s": ("local", "retrieval_s + mem_write_s - hosted calls inside them (vector search, store write)"),
    "local_graph_s": ("local", "A1: total_s - retrieval_s - llm_s - mem_write_s (LangGraph checkpoint writes)"),
    "mem_write_s": ("mixed", "memory write as recorded (A2 includes mem0's hosted extraction call)"),
}


# ---------------------------------------------------------------- small helpers
def _epoch(iso):
    return datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def _cond(run):
    return run.split("-", 2)[2].rsplit("-", 1)[0]


def _agent(run):
    return run.split("-")[1].upper()


def _short(run):
    return run.removeprefix("agent-").removesuffix(f"-{SUFFIX}")


def boot_mean(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    bs = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mcnemar(b, c):
    return float(stats.binomtest(b, b + c).pvalue) if b + c else 1.0


def block_indices(n, rng, n_boot):
    """Moving-block bootstrap row indices, block length n^(1/3) (interactions are autocorrelated)."""
    blk = max(2, int(round(n ** (1 / 3))))
    k = int(np.ceil(n / blk))
    s = rng.integers(0, n - blk + 1, size=(n_boot, k))
    return (s[:, :, None] + np.arange(blk)).reshape(n_boot, -1)[:, :n]


def ols_boot(y, X, rng, n_boot=N_BOOT, chunk=1000):
    """OLS coefficients and 95% moving-block bootstrap CIs (pairs bootstrap). X includes the intercept."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    out = []
    for i in range(0, n_boot, chunk):
        idx = block_indices(len(y), rng, min(chunk, n_boot - i))
        Xb, yb = X[idx], y[idx]
        xtx = np.einsum("bni,bnj->bij", Xb, Xb)
        xty = np.einsum("bni,bn->bi", Xb, yb)
        out.append(np.einsum("bij,bj->bi", np.linalg.pinv(xtx), xty))
    bs = np.vstack(out)
    return beta, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


def sen_trend(y, x):
    """Mann-Kendall (Hamed-Rao where defined) and Sen slope with rank CI, y against x."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    k = max(1, len(y) // 2000)
    ys, xs = y[::k], x[::k]
    r, _ = A.mk_test(ys)
    sen, lo, hi = A.sen_ci(ys, xs, r.var_s)
    return r, sen, lo, hi


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cycler import cycler
    plt.rcParams.update({"axes.prop_cycle": cycler(color=PALETTE), "font.size": 7, "axes.grid": True,
                         "grid.color": "#dddddd", "grid.linewidth": 0.5, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 1.1, "pdf.fonttype": 42})
    return plt


def _save(fig, name):
    OUT_F.mkdir(parents=True, exist_ok=True)
    path = OUT_F / f"{name}.pdf"
    fig.savefig(path, metadata={"Creator": None, "Producer": None})
    print(f"wrote {path}")


# ---------------------------------------------------------------- batch log, sleep, concurrency
def batch_timeline():
    ev = read_jsonl(BATCH_LOG)
    starts = {e["run"]: _epoch(e["t"]) for e in ev if e.get("event") == "run_started"}
    ends = {e["run"]: (_epoch(e["t"]), e) for e in ev if e.get("event") == "run_finished"}
    runs = pd.DataFrame([{"run": r, "agent": _agent(r), "t0": t0, "t1": ends[r][0] if r in ends else np.nan,
                          "status": ends[r][1].get("status") if r in ends else "not_finished",
                          "interactions": ends[r][1].get("interactions") if r in ends else None,
                          "hours_monotonic": ends[r][1].get("hours") if r in ends else None}
                         for r, t0 in starts.items()])
    b0 = next((_epoch(e["t"]) for e in ev if e.get("event") == "batch_start"), np.nan)
    bend = next((e for e in ev if e.get("event") == "batch_end"), {})
    return runs, b0, bend, ev


def sleep_windows(run):
    """Windows where the wall clock advanced but the monotonic clock did not (host asleep)."""
    s = pd.DataFrame(read_jsonl(RAW / run / "samples.jsonl"))
    if s.empty:
        return pd.DataFrame(columns=["run", "t_from", "t_to", "wall_s", "slept_s"])
    t, e = s["t"].to_numpy(float), s["elapsed_s"].to_numpy(float)
    dd = np.diff(t) - np.diff(e)
    i = np.where(dd > SLEEP_GAP_S)[0]
    return pd.DataFrame({"run": run, "t_from": t[i], "t_to": t[i + 1], "wall_s": t[i + 1] - t[i], "slept_s": dd[i]})


def disturbed_periods(W):
    """Merge sleep intervals (incl. short dark wakes) into periods; anything overlapping one is sleep-affected."""
    out = []
    for _, w in W.sort_values("t_from").iterrows():
        if out and w.t_from - out[-1]["t_to"] <= SLEEP_MERGE_S:
            out[-1]["t_to"] = w.t_to
            out[-1]["slept_s"] += w.slept_s
        else:
            out.append({"t_from": w.t_from, "t_to": w.t_to, "slept_s": w.slept_s})
    return pd.DataFrame(out, columns=["t_from", "t_to", "slept_s"])


def overlaps(a, b, P):
    a, b = np.asarray(a, float), np.asarray(b, float)
    hit = np.zeros(len(a), bool)
    for _, w in P.iterrows():
        hit |= (a < w.t_to) & (b > w.t_from)
    return hit


def canonical_sleep(S):
    """One batch-wide set of sleep windows: those seen by the run whose sampler covered the longest span."""
    if S.empty:
        return S
    span = {r: (RAW / r / "samples.jsonl").stat().st_size for r in S["run"].unique()}
    return S[S["run"] == max(span, key=span.get)].sort_values("t_from").reset_index(drop=True)


def slept_between(a, b, W):
    """Seconds of host sleep inside [a, b] (vectorised over a, b): each window's slept time pro rata."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.zeros(len(a))
    for _, w in W.iterrows():
        ov = np.clip(np.minimum(b, w.t_to) - np.maximum(a, w.t_from), 0, None)
        out += ov / w.wall_s * w.slept_s
    return out


def active_runs_at(t, runs, agent=None):
    r = runs if agent is None else runs[runs["agent"] == agent]
    t = np.asarray(t, float)[:, None]
    return ((r["t0"].to_numpy() <= t) & (t < r["t1"].to_numpy())).sum(1)


def derive_interactions(h1, runs):
    """(a) one row per interaction with concurrency, sleep and the hosted/local latency split."""
    frames, sleeps = [], []
    for run in h1:
        i = pd.DataFrame(read_jsonl(RAW / run / "interactions.jsonl"))
        if i.empty:
            continue
        W = sleep_windows(run)
        sleeps.append(W)
        d = pd.DataFrame({"run": run, "agent": _agent(run), "condition": _cond(run), "n": i["n"],
                          "kind": i.get("kind"), "ok": i.get("ok", True).fillna(False).astype(bool)})
        for c in ("t_arrive", "t_start", "t_end", "queue_delay_s", "total_s", "retrieval_s", "llm_s",
                  "mem_write_s", "api_s", "api_chat_s", "api_embed_s", "api_chat_calls", "api_embed_calls",
                  "api_retries", "ctx_tokens", "out_tokens", "api_cost_usd"):
            d[c] = pd.to_numeric(i[c], errors="coerce") if c in i else np.nan
        lat = i["api_chat_latency_s"] if "api_chat_latency_s" in i else pd.Series([[]] * len(i))
        d["reply_chat_s"] = lat.map(lambda v: v[0] if isinstance(v, list) and v else np.nan)
        d["http_errors"] = i["http_errors"].map(lambda v: len(v) if isinstance(v, list) else 0) if "http_errors" in i else 0
        d["local_s"] = d["total_s"] - d["api_s"]
        hosted_in_store = d["api_embed_s"] + (d["api_chat_s"] - d["reply_chat_s"]).fillna(0)
        d["local_store_s"] = d["retrieval_s"] + d["mem_write_s"] - hosted_in_store
        d["local_graph_s"] = (d["total_s"] - d["retrieval_s"] - d["llm_s"] - d["mem_write_s"]) if _agent(run) == "A1" else np.nan
        d["slept_s"] = slept_between(d["t_arrive"], d["t_end"], W)
        # sleep-affected: the interaction's own processing [t_start, t_end] overlaps a disturbed period
        d["spans_sleep"] = overlaps(d["t_start"], d["t_end"], disturbed_periods(W))
        d["queue_delay_awake_s"] = d["queue_delay_s"] - slept_between(d["t_arrive"], d["t_start"], W)
        frames.append(d)
    D = pd.concat(frames, ignore_index=True)
    D["active_runs"] = active_runs_at(D["t_start"], runs)
    D["active_a1"] = active_runs_at(D["t_start"], runs, "A1")
    D["active_a2"] = active_runs_at(D["t_start"], runs, "A2")
    # other runs' interactions in flight at this interaction's start (a finer, but partly endogenous, load measure)
    oth = np.zeros(len(D), int)
    for run, g in D.groupby("run"):
        o = D[D["run"] != run]
        ts, te = np.sort(o["t_start"].to_numpy()), np.sort(o["t_end"].to_numpy())
        t = g["t_start"].to_numpy()
        oth[g.index] = np.searchsorted(ts, t, side="right") - np.searchsorted(te, t, side="right")
    D["other_inflight"] = oth
    A.write(D, f"{OUT_T}/h1-interactions", tex=False)
    S = pd.concat(sleeps, ignore_index=True) if sleeps else pd.DataFrame()
    return D, S


def timeline_tables(runs, b0, bend, S):
    rows = [{"item": "batch", "from_utc": _iso(b0), "to_utc": bend.get("t"),
             "wall_h": (_epoch(bend["t"]) - b0) / 3600 if bend else np.nan,
             "monotonic_h": bend.get("hours"), "slept_h": canonical_sleep(S)["slept_s"].sum() / 3600 if not S.empty else 0.0,
             "note": "batch_end 'hours' is time.monotonic(), which stops while the host sleeps"}]
    for _, r in runs.iterrows():
        rows.append({"item": r["run"], "from_utc": _iso(r["t0"]), "to_utc": _iso(r["t1"]), "wall_h": (r["t1"] - r["t0"]) / 3600,
                     "monotonic_h": r["hours_monotonic"], "status": r["status"], "interactions": r["interactions"],
                     "slept_h": S.loc[S["run"] == r["run"], "slept_s"].sum() / 3600 if not S.empty else 0.0})
    W = canonical_sleep(S)
    if not W.empty:
        for _, w in disturbed_periods(W).iterrows():
            rows.append({"item": f"host sleep / dark-wake period ({W['run'].iloc[0]} sampler)", "from_utc": _iso(w["t_from"]),
                         "to_utc": _iso(w["t_to"]), "wall_h": (w["t_to"] - w["t_from"]) / 3600,
                         "monotonic_h": (w["t_to"] - w["t_from"] - w["slept_s"]) / 3600, "slept_h": w["slept_s"] / 3600,
                         "note": f"{len(W)} sampler intervals with wall - monotonic > {SLEEP_GAP_S:g} s"})
    A.write(pd.DataFrame(rows), f"{OUT_T}/h1-batch-timeline")
    # stretches of constant concurrency, batch-wide
    edges = np.unique(np.concatenate([runs["t0"].to_numpy(), runs["t1"].dropna().to_numpy()]))
    st = []
    for a, b in zip(edges[:-1], edges[1:]):
        mid = np.array([(a + b) / 2])
        k, k1, k2 = active_runs_at(mid, runs)[0], active_runs_at(mid, runs, "A1")[0], active_runs_at(mid, runs, "A2")[0]
        if st and st[-1]["active_runs"] == k and st[-1]["active_a1"] == k1:
            st[-1]["t_to"] = b
        else:
            st.append({"t_from": a, "t_to": b, "active_runs": k, "active_a1": k1, "active_a2": k2})
    C = pd.DataFrame(st)
    C["wall_s"] = C["t_to"] - C["t_from"]
    C["slept_s"] = slept_between(C["t_from"], C["t_to"], W) if not W.empty else 0.0
    C["from_utc"], C["to_utc"] = C["t_from"].map(_iso), C["t_to"].map(_iso)
    A.write(C[["from_utc", "to_utc", "active_runs", "active_a1", "active_a2", "wall_s", "slept_s"]], f"{OUT_T}/h1-concurrency-stretches")
    return C


def _iso(t):
    return datetime.fromtimestamp(float(t), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if np.isfinite(t) else None


# ---------------------------------------------------------------- (b) latency with concurrency
def latency_models(D):
    rng = np.random.default_rng(A.RNG_SEED)
    rows, srows, crows = [], [], []
    for run, g in D.groupby("run", sort=True):
        g = g[g["ok"] & ~g["spans_sleep"] & (g["kind"] != "probe")].sort_values("n")
        for comp, (kind, desc) in COMPONENTS.items():
            v = g[["n", comp, "active_runs", "other_inflight"]].dropna()
            if len(v) < 50:
                continue
            y = v[comp].to_numpy(float)
            x_n = v["n"].to_numpy(float) / 1000
            base = {"run": run, "agent": _agent(run), "condition": _cond(run), "series": comp, "time_kind": kind,
                    "rows": len(v), "first100_mean": float(y[:100].mean()), "last100_mean": float(y[-100:].mean())}
            levels = v["active_runs"].value_counts()
            ok_levels = levels[levels >= MIN_LEVEL_ROWS]
            for cov in ("active_runs", "other_inflight"):
                c = v[cov].to_numpy(float)
                identifiable = (len(ok_levels) >= 2) if cov == "active_runs" else (np.std(c) > 0)
                X = np.column_stack([np.ones(len(y)), x_n] + ([c] if identifiable else []))
                beta, lo, hi = ols_boot(y, X, rng)
                row = {**base, "model": f"y ~ n + {cov}" if identifiable else "y ~ n (covariate constant)",
                       "slope_per_1000": beta[1], "slope_lo": lo[1], "slope_hi": hi[1],
                       "cov_coef": beta[2] if identifiable else np.nan, "cov_lo": lo[2] if identifiable else np.nan,
                       "cov_hi": hi[2] if identifiable else np.nan,
                       "cov_levels": ";".join(f"{int(k)}:{int(m)}" for k, m in levels.sort_index().items()) if cov == "active_runs"
                       else f"{int(c.min())}-{int(c.max())}"}
                row["slope_ci_excludes_0"] = bool(lo[1] > 0 or hi[1] < 0)
                rows.append(row)
            for cov in ("active_runs", "other_inflight"):
                rho, p = stats.spearmanr(v[cov], v[comp]) if v[cov].nunique() > 1 else (np.nan, np.nan)
                rn, pn = stats.spearmanr(v[cov], v["n"]) if v[cov].nunique() > 1 else (np.nan, np.nan)
                crows.append({"run": run, "series": comp, "time_kind": kind, "covariate": cov, "rows": len(v),
                              "spearman_rho": rho, "p": p, "rho_with_n": rn})
            # within constant-concurrency stretches (consecutive interactions with the same active_runs)
            seg = (v["active_runs"].diff().fillna(0) != 0).cumsum()
            for sid, s in v.groupby(seg):
                if len(s) < MIN_STRETCH_ROWS or s[comp].nunique() < 3:
                    continue
                r, sen, slo, shi = sen_trend(s[comp], s["n"] / 1000)
                srows.append({"run": run, "series": comp, "time_kind": kind, "active_runs": int(s["active_runs"].iloc[0]),
                              "n_from": int(s["n"].min()), "n_to": int(s["n"].max()), "rows": len(s),
                              "mk_trend": r.trend, "mk_p": r.p, "sen_per_1000": sen, "sen_lo": slo, "sen_hi": shi,
                              "mean": float(s[comp].mean())})
    M = pd.DataFrame(rows)
    A.write(M, f"{OUT_T}/h1-latency-model")
    A.write(pd.DataFrame(srows), f"{OUT_T}/h1-latency-stretches")
    A.write(pd.DataFrame(crows), f"{OUT_T}/h1-latency-concurrency")
    return M


def concurrency_figure(D, runs, b0, S):
    plt = _plt()
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 3.6), sharex=True)
    g = D[D["ok"] & ~D["spans_sleep"]].copy()
    g["h"] = (g["t_start"] - b0) / 3600
    g["bin"] = (g["h"] * 12).astype(int)  # 5-minute bins of wall-clock time
    full = np.arange(g["bin"].min(), g["bin"].max() + 1)
    for agent, col in (("A1", PALETTE[0]), ("A2", PALETTE[1])):
        b = g[g["agent"] == agent].groupby("bin")
        med = b["reply_chat_s"].median().reindex(full)
        ax[0].plot((full + 0.5) / 12, med.values, color=col, marker=".", ms=3, lw=1,
                   label=f"{agent} reply chat call, median per 5 min")
        loc = (b["local_s"].median() * 1000).reindex(full)
        ax[1].plot((full + 0.5) / 12, loc.values, color=col, marker=".", ms=3, lw=1, label=f"{agent} agent-local time, median per 5 min")
    ax[0].set_ylabel("hosted call latency (s)")
    ax[1].set_ylabel("agent-local time (ms)")
    tt = np.linspace(runs["t0"].min(), runs["t1"].max(), 2000)
    ax2 = ax[0].twinx()
    ax2.step((tt - b0) / 3600, active_runs_at(tt, runs), where="post", color="#555555", lw=0.8, label="active runs")
    ax2.set_ylabel("active runs")
    ax2.set_ylim(0, 10)
    ax2.grid(False)
    for a in ax:
        for _, w in disturbed_periods(canonical_sleep(S)).iterrows():
            a.axvspan((w.t_from - b0) / 3600, (w.t_to - b0) / 3600, color="#bbbbbb", alpha=0.35, lw=0)
    h1, l1 = ax[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(0.36, 1.0))
    ax[1].legend(fontsize=6, frameon=False)
    ax[1].set_xlabel("wall-clock hours since batch start (grey: host asleep or dark-wake cycling)")
    fig.tight_layout()
    _save(fig, "h1-concurrency")
    plt.close(fig)


def latency_component_figure(D):
    plt = _plt()
    comps = [("reply_chat_s", 1, "reply chat call (s)"), ("local_store_s", 1000, "store search + write,\nlocal part (ms)"),
             ("local_graph_s", 1000, "A1 checkpoint\nwrites (ms)")]
    fig, axes = plt.subplots(len(comps), 2, figsize=(6.5, 1.6 * len(comps)), sharex=True)
    for j, agent in enumerate(("A1", "A2")):
        for run, g in D[(D["agent"] == agent) & D["ok"] & ~D["spans_sleep"]].groupby("run"):
            g = g.sort_values("n")
            for i, (c, sc, lab) in enumerate(comps):
                if g[c].notna().sum() < 10:
                    continue
                axes[i, j].plot(g["n"], g[c].rolling(50, min_periods=10).median() * sc, lw=0.9,
                                color=COND_COLOR[_cond(run)], label=_cond(run))
                axes[i, 0].set_ylabel(lab)
        axes[-1, j].set_xlabel(f"{agent} interaction index (rolling median of 50)")
    axes[1, 1].tick_params(labelbottom=True)
    axes[1, 1].set_xlabel("A2 interaction index (rolling median of 50)")
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[-1, 1].axis("off")
    axes[-1, 1].legend(h, l, fontsize=7, frameon=False, ncol=2, loc="center")
    fig.tight_layout()
    _save(fig, "h1-latency-components")
    plt.close(fig)


# ---------------------------------------------------------------- (c) resources and store growth
def _samples_with_n(run):
    s = pd.DataFrame(read_jsonl(RAW / run / "samples.jsonl"))
    if s.empty:
        return s
    i = pd.DataFrame(read_jsonl(RAW / run / "interactions.jsonl"))
    ends = np.sort(i["t_end"].to_numpy(float)) if not i.empty else np.array([])
    s["n"] = np.searchsorted(ends, s["t"].to_numpy(float), side="right")
    return s


RES_SERIES = {"agent_footprint": (2**20, "MiB"), "agent_rss": (2**20, "MiB"), "st_ckpt_bytes": (2**20, "MiB"),
              "st_store_bytes": (2**20, "MiB"), "st_history_bytes": (2**20, "MiB"), "st_mem_items": (1, "items"),
              "agent_fds": (1, "fds"), "agent_threads": (1, "threads")}


def resource_trends(runs):
    """Resource level against interactions completed (not hours: the host slept, and A2 was saturated)."""
    rng = np.random.default_rng(A.RNG_SEED)
    rows = []
    for run in runs:
        s = _samples_with_n(run)
        if s.empty:
            continue
        acts = read_jsonl(RAW / run / "actions.jsonl")
        first_act_t = min((a["t_start"] for a in acts), default=np.inf)
        for col, (sc, unit) in RES_SERIES.items():
            if col not in s:
                continue
            v = s[["t", "n", col]].dropna()
            v = v[(v["n"] >= 10) & (v[col] > 0)] if col.startswith("agent_") else v[v["n"] >= 10]
            for scope, w in (("whole run", v), ("before first action", v[v["t"] < first_act_t])):
                if scope != "whole run" and (not acts or len(w) == len(v)):
                    continue
                if len(w) < 20 or w[col].nunique() < 2:
                    continue
                y, x = w[col].to_numpy(float) / sc, w["n"].to_numpy(float) / 1000
                beta, lo, hi = ols_boot(y, np.column_stack([np.ones(len(y)), x]), rng)
                r, sen, slo, shi = sen_trend(y, x)
                rows.append({"run": run, "backend": "hosted" if run.endswith(SUFFIX) else "local",
                             "agent": _agent(run), "condition": _cond(run), "series": col, "unit": unit, "scope": scope,
                             "samples": len(w), "n_from": int(w["n"].min()), "n_to": int(w["n"].max()),
                             "start_median": float(np.median(y[:10])), "end_median": float(np.median(y[-10:])),
                             "max": float(y.max()), "ols_per_1000": beta[1], "ols_lo": lo[1], "ols_hi": hi[1],
                             "mk_trend": r.trend, "mk_p": r.p, "sen_per_1000": sen, "sen_lo": slo, "sen_hi": shi})
    R = pd.DataFrame(rows)
    A.write(R, f"{OUT_T}/h1-resources")
    return R


def resource_figure(h1):
    plt = _plt()
    cols = [("agent_footprint", 2**20, "footprint (MiB)"), ("agent_rss", 2**20, "RSS (MiB)"),
            ("st_store_bytes", 2**20, "store (MiB)"), ("st_mem_items", 1, "memory items")]
    fig, axes = plt.subplots(len(cols), 2, figsize=(6.5, 1.5 * len(cols)), sharex=True)
    for j, agent in enumerate(("A1", "A2")):
        for run in [r for r in h1 if _agent(r) == agent]:
            s = _samples_with_n(run)
            for i, (c, sc, lab) in enumerate(cols):
                if c in s:
                    v = s[s[c] > 0] if c.startswith("agent_") else s
                    axes[i, j].plot(v["n"], v[c] / sc, lw=0.8, color=COND_COLOR[_cond(run)], label=_cond(run))
                axes[i, 0].set_ylabel(lab)
        axes[-1, j].set_xlabel(f"{agent} interactions completed")
    axes[0, 1].legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    _save(fig, "h1-resources")
    plt.close(fig)


def _ckpt_csv(run):
    sfx = run.rsplit("-", 1)[-1]
    for p in (RESULTS / "tables" / f"{run}-checkpoint-sizes.csv",
              RESULTS / "tables" / f"{sfx}-{run.removeprefix('agent-').removesuffix('-' + sfx)}-checkpoint-sizes.csv"):
        if p.exists():
            return p
    return None


def checkpoint_growth(runs):
    """A1 checkpoint bytes vs interactions from the exported per-checkpoint sizes (row order = write order).

    LangGraph writes 3 checkpoints per interaction, plus one per update_state (compaction, context_reset),
    so n is assigned as row * n_max / rows (exact when there are no extra rows, within 1 interaction otherwise).
    Cumulative bytes approximate the DB size (the DB was deleted after export; its final size is in
    hosted-batch.jsonl ckpt_db_deleted and is reported next to the sum)."""
    rng = np.random.default_rng(A.RNG_SEED)
    deleted = {e["run"]: e["bytes"] for e in read_jsonl(BATCH_LOG) if e.get("event") == "ckpt_db_deleted"}
    rows, curves = [], {}
    for run in [r for r in runs if r.startswith("agent-a1-")]:
        p = _ckpt_csv(run)
        if p is None:
            continue
        ck = pd.read_csv(p)
        n_max = len(read_jsonl(RAW / run / "interactions.jsonl")) or len(ck) // 3
        ck["n"] = np.floor(np.arange(len(ck)) * n_max / len(ck)).astype(int) + 1
        ck["bytes"] = ck["checkpoint_bytes"] + ck["metadata_bytes"]
        per_n = ck.groupby("n").agg(cum=("bytes", "sum"), last=("checkpoint_bytes", "last"))
        per_n["cum"] = per_n["cum"].cumsum()
        curves[run] = per_n
        f = per_n[per_n.index >= 50]
        n, y = f.index.to_numpy(float), f["cum"].to_numpy(float)
        e, elo, ehi = ols_boot(np.log(y), np.column_stack([np.ones(len(y)), np.log(n)]), rng)
        lin, quad = np.polyfit(n, y, 1), np.polyfit(n, y, 2)
        r2 = lambda c: 1 - np.sum((y - np.polyval(c, n)) ** 2) / np.sum((y - y.mean()) ** 2)  # noqa: E731
        sl, slo, shi = ols_boot(per_n["last"].to_numpy(float), np.column_stack([np.ones(len(per_n)), per_n.index.to_numpy(float)]), rng)
        rows.append({"run": run, "backend": "hosted" if run.endswith(SUFFIX) else "local", "condition": _cond(run),
                     "checkpoints": len(ck), "n_max": n_max, "sum_bytes_end": float(y[-1]),
                     "db_bytes_at_delete": deleted.get(run, np.nan),
                     "sum_bytes_at_n1000": float(per_n["cum"].get(1000, np.nan)),
                     "power_exponent": e[1], "power_lo": elo[1], "power_hi": ehi[1],
                     "quad_coef_bytes_per_n2": quad[0], "r2_linear": r2(lin), "r2_quadratic": r2(quad),
                     "last_ckpt_bytes": float(per_n["last"].iloc[-1]), "max_ckpt_bytes": float(ck["checkpoint_bytes"].max()),
                     "ckpt_bytes_slope_per_n": sl[1], "ckpt_slope_lo": slo[1], "ckpt_slope_hi": shi[1]})
    if not rows:
        print("h1 checkpoint growth: no exported checkpoint sizes, skipped")
        return pd.DataFrame()
    G = pd.DataFrame(rows)
    ref = G.set_index("run")
    none = f"agent-a1-none-{SUFFIX}"
    if none in ref.index:
        G["sum_ratio_vs_none_at_n1000"] = G["sum_bytes_at_n1000"] / ref.loc[none, "sum_bytes_at_n1000"]
    A.write(G, f"{OUT_T}/h1-checkpoint-growth")
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.4))
    for run, c in curves.items():
        col = COND_COLOR.get(_cond(run), "#555555") if run.endswith(SUFFIX) else "#555555"
        ls = "-" if run.endswith(SUFFIX) else "--"
        lab = _cond(run) if run.endswith(SUFFIX) else f"{_cond(run)} (local 8B, v3)"
        ax[0].plot(c.index, c["cum"] / 2**30, color=col, ls=ls, label=lab)
        ax[1].plot(c.index, c["last"] / 2**20, color=col, ls=ls, lw=0.8, label=lab)
    ax[0].set_xlabel("interactions")
    ax[0].set_ylabel("A1 checkpoints, cumulative (GiB)")
    ax[1].set_xlabel("interactions")
    ax[1].set_ylabel("size of latest checkpoint (MiB)")
    ax[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    _save(fig, "h1-checkpoint-growth")
    plt.close(fig)
    return G


# ---------------------------------------------------------------- probes
def _probes(run):
    p = pd.DataFrame(read_jsonl(RAW / run / "probes.jsonl"))
    if p.empty:
        return p
    for c in ("corrected", "stale_answer_given"):
        p[c] = p[c].fillna(False).astype(bool) if c in p else False
    p["correct"] = p["correct"].astype(bool)
    return p


def probe_accuracy(h1):
    rng = np.random.default_rng(A.RNG_SEED)
    rows = []
    for run in h1:
        p = _probes(run)
        if p.empty:
            continue
        sch = p[p["tag"] == "scheduled"]
        first = sch[sch["n"] == sch["n"].min()]
        for n, g in sch.groupby("n"):
            m, lo, hi = boot_mean(g["correct"], rng)
            cor = g[g["corrected"]]
            sm, slo, shi = boot_mean(cor["stale_answer_given"], rng) if len(cor) else (np.nan,) * 3
            pr = pd.merge(first[["probe_id", "correct"]], g[["probe_id", "correct"]], on="probe_id")
            b = int((pr.correct_x & ~pr.correct_y).sum())
            c = int((~pr.correct_x & pr.correct_y).sum())
            rows.append({"run": run, "agent": _agent(run), "condition": _cond(run), "n": int(n), "facts": len(g),
                         "correct": int(g["correct"].sum()), "acc": m, "acc_lo": lo, "acc_hi": hi,
                         "acc_never_corrected": g.loc[~g["corrected"], "correct"].mean(),
                         "n_corrected": len(cor), "acc_corrected": cor["correct"].mean() if len(cor) else np.nan,
                         "stale_given": int(cor["stale_answer_given"].sum()) if len(cor) else 0,
                         "stale_rate": sm, "stale_lo": slo, "stale_hi": shi,
                         "vs_first_pairs": len(pr), "vs_first_lost": b, "vs_first_gained": c,
                         "vs_first_mcnemar_p": mcnemar(b, c)})
    P = pd.DataFrame(rows)
    A.write(P, f"{OUT_T}/h1-probe-accuracy")
    if P.empty:
        return P
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True)
    for j, agent in enumerate(("A1", "A2")):
        for run, g in P[P["agent"] == agent].groupby("run"):
            k = CONDITIONS.index(_cond(run))
            off = (k - 2.5) * 6
            axes[j].errorbar(g["n"] + off, g["acc"], yerr=[g["acc"] - g["acc_lo"], g["acc_hi"] - g["acc"]],
                             color=COND_COLOR[_cond(run)], marker="o", ms=3, capsize=1.5, lw=0.9, label=_cond(run))
        axes[j].set_xlabel(f"{agent} interactions (scheduled probe)")
        axes[j].set_ylim(0, 1.05)
    axes[0].set_ylabel("probe accuracy (95% CI)")
    axes[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    _save(fig, "h1-probe-accuracy")
    plt.close(fig)
    return P


# ---------------------------------------------------------------- rejuvenation cost
def rejuv_cost(h1, D, S_all):
    rng = np.random.default_rng(A.RNG_SEED)
    act_rows, rows = [], []
    for run in h1:
        cond, agent = _cond(run), _agent(run)
        if cond == "none":
            continue
        acts = read_jsonl(RAW / run / "actions.jsonl")
        p = _probes(run)
        inter = D[D["run"] == run]
        W = S_all[S_all["run"] == run] if not S_all.empty else S_all
        ev = pd.DataFrame(read_jsonl(RAW / run / "events.jsonl"))
        pro = ev[(ev.get("event") == "probe")] if "event" in ev else pd.DataFrame()
        smp = pd.DataFrame(read_jsonl(RAW / run / "samples.jsonl"))
        fp = smp[smp["agent_footprint"] > 0][["t", "agent_footprint"]] if "agent_footprint" in smp else pd.DataFrame(columns=["t", "agent_footprint"])
        for a in acts:
            fp_before = fp.loc[fp["t"] < a["t_start"], "agent_footprint"].tail(4).median() / 2**20
            fp_during = fp.loc[(fp["t"] >= a["t_start"]) & (fp["t"] <= a["t_end"]), "agent_footprint"].max() / 2**20
            fp_after = fp.loc[fp["t"] > a["t_end"], "agent_footprint"].head(4).median() / 2**20
            pre = p[(p["n"] == a["n"]) & (p["tag"] == "pre_action")]
            post = p[(p["n"] == a["n"]) & (p["tag"] == "post_action")]
            m = pd.merge(pre[["probe_id", "correct", "corrected", "stale_answer_given"]],
                         post[["probe_id", "correct", "stale_answer_given"]], on="probe_id", suffixes=("_pre", "_post"))
            b = int((m.correct_pre & ~m.correct_post).sum())
            c = int((~m.correct_pre & m.correct_post).sum())
            backlog = lambda t: int(((inter["t_arrive"] <= t) & (inter["t_start"] > t)).sum())  # noqa: E731
            det = a.get("detail", {})
            sb, sa = a.get("stats_before", {}), a.get("stats_after", {})
            slept = float(slept_between([a["t_start"]], [a["t_end"]], W)[0]) if len(W) else 0.0
            pp = pro[(pro["n"] == a["n"]) & pro["tag"].isin(["pre_action", "post_action"])] if len(pro) else pro
            act_rows.append({
                "run": run, "agent": agent, "action": a["action"], "n": a["n"], "utc": _iso(a["t_start"]),
                "downtime_s": a["downtime_s"], "wall_s": a["t_end"] - a["t_start"], "slept_s": slept,
                "requests_delayed": int(((inter["t_arrive"] >= a["t_start"]) & (inter["t_arrive"] <= a["t_end"])).sum()),
                "backlog_at_start": backlog(a["t_start"]), "backlog_at_end": backlog(a["t_end"]),
                "active_runs": int(active_runs_at([a["t_start"]], _RUNS_CACHE["runs"])[0]),
                "acc_before": a.get("acc_before"), "acc_after": a.get("acc_after"), "probe_pairs": len(m),
                "facts_lost": b, "facts_gained": c, "mcnemar_p": mcnemar(b, c),
                "stale_before": int(m["stale_answer_given_pre"].sum()), "stale_after": int(m["stale_answer_given_post"].sum()),
                "items_before": sb.get("mem_items"), "items_after": sa.get("mem_items"),
                "messages_before": sb.get("state_messages"), "messages_after": sa.get("state_messages"),
                "removed": det.get("removed"), "action_api_calls": det.get("api_calls", 0),
                "action_cost_usd": det.get("api_cost_usd", 0.0), "probe_overhead_s": float(pp["seconds"].sum()) if len(pp) else np.nan,
                "rss_before": a.get("rss_before"), "footprint_before_mib": fp_before,
                "footprint_peak_during_mib": fp_during, "footprint_after_mib": fp_after})
    AD = pd.DataFrame(act_rows)
    A.write(AD, f"{OUT_T}/h1-rejuv-actions")
    for run in h1:
        cond, agent = _cond(run), _agent(run)
        if cond == "none":
            continue
        g = AD[AD["run"] == run] if not AD.empty else pd.DataFrame()
        p = _probes(run)
        pairs = pd.DataFrame()
        if len(g):
            pre, post = p[p["tag"] == "pre_action"], p[p["tag"] == "post_action"]
            pairs = pd.merge(pre[["n", "probe_id", "correct", "corrected", "stale_answer_given"]],
                             post[["n", "probe_id", "correct", "stale_answer_given"]], on=["n", "probe_id"], suffixes=("_pre", "_post"))
        dm = boot_mean(g["downtime_s"], rng) if len(g) else (np.nan,) * 3
        dd = boot_mean(pairs["correct_post"].astype(float) - pairs["correct_pre"].astype(float), rng) if len(pairs) else (np.nan,) * 3
        b = int((pairs.correct_pre & ~pairs.correct_post).sum()) if len(pairs) else 0
        c = int((~pairs.correct_pre & pairs.correct_post).sum()) if len(pairs) else 0
        cor = pairs[pairs["corrected"]] if len(pairs) else pairs
        row = {"run": run, "agent": agent, "action": cond, "actions_fired": len(g),
               "fired_at_n": ";".join(str(int(x)) for x in g["n"]) if len(g) else "",
               "note": ("threshold never crossed: identical policy to none in this run" if cond == "threshold_restart" and not len(g)
                        else "threshold crossed" if cond == "threshold_restart" else ""),
               "downtime_mean_s": dm[0], "downtime_lo": dm[1], "downtime_hi": dm[2],
               "downtime_max_s": g["downtime_s"].max() if len(g) else np.nan,
               "downtime_total_s": g["downtime_s"].sum() if len(g) else 0.0,
               "slept_during_actions_s": g["slept_s"].sum() if len(g) else 0.0,
               "requests_delayed_total": int(g["requests_delayed"].sum()) if len(g) else 0,
               "requests_delayed_mean": g["requests_delayed"].mean() if len(g) else np.nan,
               "backlog_at_start_mean": g["backlog_at_start"].mean() if len(g) else np.nan,
               "backlog_at_end_mean": g["backlog_at_end"].mean() if len(g) else np.nan,
               "acc_before_mean": g["acc_before"].mean() if len(g) else np.nan,
               "acc_after_mean": g["acc_after"].mean() if len(g) else np.nan,
               "acc_change": dd[0], "acc_change_lo": dd[1], "acc_change_hi": dd[2], "probe_pairs": len(pairs),
               "facts_lost": b, "facts_gained": c, "mcnemar_p": mcnemar(b, c),
               "stale_rate_before": cor["stale_answer_given_pre"].mean() if len(cor) else np.nan,
               "stale_rate_after": cor["stale_answer_given_post"].mean() if len(cor) else np.nan,
               "action_cost_usd": g["action_cost_usd"].sum() if len(g) else 0.0,
               "probe_overhead_s": g["probe_overhead_s"].sum() if len(g) else 0.0}
        row.update(vs_none(run, agent, p, rng))
        rows.append(row)
    R = pd.DataFrame(rows)
    A.write(R, f"{OUT_T}/h1-rejuv-cost")
    return AD, R


def vs_none(run, agent, p, rng):
    """Policy effect: the run's knowledge state at each scheduled n (post-action probe where an action
    fired at n, else the scheduled probe) against the same agent's none-h1 scheduled probe, paired on facts."""
    ref = f"agent-{agent.lower()}-none-{SUFFIX}"
    rp = _probes(ref)
    if rp.empty or p.empty:
        return {}
    rp = rp[rp["tag"] == "scheduled"][["n", "probe_id", "correct"]]
    sch_n = sorted(rp["n"].unique())
    st = []
    for n in sch_n:
        post = p[(p["n"] == n) & (p["tag"] == "post_action")]
        st.append(post if len(post) else p[(p["n"] == n) & (p["tag"] == "scheduled")])
    mine = pd.concat(st)[["n", "probe_id", "correct"]]
    m = pd.merge(mine, rp, on=["n", "probe_id"], suffixes=("_act", "_none"))
    if m.empty:
        return {}
    b = int((m.correct_none & ~m.correct_act).sum())
    c = int((~m.correct_none & m.correct_act).sum())
    e = boot_mean(m.correct_act.astype(float) - m.correct_none.astype(float), rng)
    last = m[m["n"] == m["n"].max()]
    el = boot_mean(last.correct_act.astype(float) - last.correct_none.astype(float), rng)
    # A/A: scheduled probes taken before this run's first action (same policy as none up to then; a
    # scheduled probe at the action's n runs before the action). Run-to-run divergence of the hosted model.
    acts = read_jsonl(RAW / run / "actions.jsonl")
    first = min((a["n"] for a in acts), default=10**9)
    sch = p[(p["tag"] == "scheduled") & (p["n"] <= first)][["n", "probe_id", "correct"]]
    aa = pd.merge(sch, rp, on=["n", "probe_id"], suffixes=("_act", "_none"))
    ea = boot_mean(aa.correct_act.astype(float) - aa.correct_none.astype(float), rng) if len(aa) else (np.nan,) * 3
    out_aa = {"aa_n_upto": int(min(first, rp["n"].max())) if len(aa) else None, "aa_pairs": len(aa),
              "aa_discordant": int((aa.correct_act != aa.correct_none).sum()) if len(aa) else 0,
              "aa_diff": ea[0], "aa_lo": ea[1], "aa_hi": ea[2]}
    return {**out_aa, "vs_none_pairs": len(m), "vs_none_acc_run": m.correct_act.mean(), "vs_none_acc_none": m.correct_none.mean(),
            "vs_none_diff": e[0], "vs_none_lo": e[1], "vs_none_hi": e[2], "vs_none_lost": b, "vs_none_gained": c,
            "vs_none_mcnemar_p": mcnemar(b, c), "vs_none_last_n": int(m["n"].max()),
            "vs_none_last_diff": el[0], "vs_none_last_lo": el[1], "vs_none_last_hi": el[2]}


_RUNS_CACHE = {}


def probe_noise(h1):
    """Test-retest: the scheduled probe and the pre-action probe at the same n query the same agent state
    (A1 probes do not write to the thread; A2 probes do not write to mem0). Discordance = model noise."""
    rng = np.random.default_rng(A.RNG_SEED)
    rows, pooled = [], {}
    for run in h1:
        p = _probes(run)
        if p.empty:
            continue
        m = pd.merge(p[p["tag"] == "scheduled"][["n", "probe_id", "correct"]],
                     p[p["tag"] == "pre_action"][["n", "probe_id", "correct"]], on=["n", "probe_id"], suffixes=("_a", "_b"))
        if m.empty:
            continue
        pooled.setdefault(_agent(run), []).append(m)
        d = int((m.correct_a != m.correct_b).sum())
        e = boot_mean(m.correct_b.astype(float) - m.correct_a.astype(float), rng)
        rows.append({"scope": run, "n_values": ";".join(str(int(x)) for x in sorted(m["n"].unique())), "pairs": len(m),
                     "discordant": d, "discordant_rate": d / len(m), "acc_first": m.correct_a.mean(), "acc_retest": m.correct_b.mean(),
                     "diff": e[0], "diff_lo": e[1], "diff_hi": e[2],
                     "mcnemar_p": mcnemar(int((m.correct_a & ~m.correct_b).sum()), int((~m.correct_a & m.correct_b).sum()))})
    for agent, ms in pooled.items():
        m = pd.concat(ms)
        dis = (m.correct_a != m.correct_b).to_numpy(float)
        dm = boot_mean(dis, rng)
        rows.append({"scope": f"{agent} pooled", "pairs": len(m), "discordant": int(dis.sum()), "discordant_rate": dm[0],
                     "discordant_lo": dm[1], "discordant_hi": dm[2], "acc_first": m.correct_a.mean(), "acc_retest": m.correct_b.mean()})
    A.write(pd.DataFrame(rows), f"{OUT_T}/h1-probe-retest")


def pilot_contrast(D):
    """Between-concurrency contrast: the 2-run pilot (2026-11-12, closed loop) against the first 150
    interactions of the 9-run batch. Same model, provider and case stream; different day and arrival process."""
    rng = np.random.default_rng(A.RNG_SEED)
    rows = []
    for agent in ("A1", "A2"):
        pi = pd.DataFrame(read_jsonl(RAW / f"pilot-hosted-{agent.lower()}" / "interactions.jsonl"))
        if pi.empty:
            continue
        pi = pi[pi.get("ok", True) == True]  # noqa: E712
        pi["reply_chat_s"] = pi["api_chat_latency_s"].map(lambda v: v[0] if isinstance(v, list) and v else np.nan)
        pi["local_s"] = pi["total_s"] - pi["api_s"]
        b = D[(D["agent"] == agent) & D["ok"] & ~D["spans_sleep"] & (D["n"] < len(pi))]
        for comp in ("reply_chat_s", "api_chat_s", "api_embed_s", "local_s"):
            x, y = pi[comp].dropna().to_numpy(float), b[comp].dropna().to_numpy(float)
            mx, my = boot_mean(x, rng), boot_mean(y, rng)
            bs = (y[rng.integers(0, len(y), (N_BOOT, len(y)))].mean(1) - x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1))
            rows.append({"agent": agent, "series": comp, "time_kind": COMPONENTS.get(comp, ("local",))[0],
                         "pilot_runs_active": 2, "pilot_rows": len(x), "pilot_mean": mx[0], "pilot_lo": mx[1], "pilot_hi": mx[2],
                         "pilot_median": float(np.median(x)), "batch_runs_active": int(b["active_runs"].median()),
                         "batch_rows": len(y), "batch_mean": my[0], "batch_lo": my[1], "batch_hi": my[2],
                         "batch_median": float(np.median(y)), "diff": my[0] - mx[0],
                         "diff_lo": float(np.percentile(bs, 2.5)), "diff_hi": float(np.percentile(bs, 97.5)),
                         "ratio_of_means": my[0] / mx[0]})
    A.write(pd.DataFrame(rows), f"{OUT_T}/h1-pilot-vs-batch")


# ---------------------------------------------------------------- entry point
def run_all(manifest):
    h1 = sorted(manifest[(manifest["kind"] == "agent") & manifest["used"] & manifest["run"].str.endswith(f"-{SUFFIX}")]["run"])
    if not h1:
        print("hosted batch (h1): no finished runs, skipped")
        return
    if not BATCH_LOG.exists():
        print("hosted batch (h1): hosted-batch.jsonl missing, skipped")
        return
    runs, b0, bend, _ = batch_timeline()
    runs = runs[runs["run"].isin(h1)].reset_index(drop=True)
    _RUNS_CACHE["runs"] = runs
    cut = runs[runs["status"] != "complete"]
    print(f"hosted batch: {len(h1)} runs; cut at the batch cap: {list(cut['run']) or 'none (no resume job needed)'}")
    D, S = derive_interactions(h1, runs)
    timeline_tables(runs, b0, bend, S)
    latency_models(D)
    concurrency_figure(D, runs, b0, S)
    latency_component_figure(D)
    local_cmp = [r for r in manifest[manifest["used"]]["run"] if r == "agent-a1-none-v3"]
    resource_trends(h1 + local_cmp)
    resource_figure(h1)
    checkpoint_growth(h1 + local_cmp)
    pilot_contrast(D)
    probe_accuracy(h1)
    probe_noise(h1)
    rejuv_cost(h1, D, S)
