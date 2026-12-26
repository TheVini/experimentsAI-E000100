"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Metric: test loss (nats/char) after 1500 steps, 16 seeds per arm, AdamW; a diverged run is scored 10.0 and counted.
Arms: fp (reference), hid (hidden matrices ternary, embedding and head full precision), all (+ token embedding and output head ternary), attn (only qkv, proj ternary), mlp (only fc, out ternary).
Confirmatory (Holm over the 2 tests):
  T1  all - hid > 0.03 nats/char   (one-sided Welch-Satterthwaite, H0: difference <= 0.03)
  T2  |attn - mlp| > 0.02 nats/char (two one-sided Welch tests, H0: |difference| <= 0.02; p = the smaller of the two one-sided p-values, then Holm over the 2 tests)
H1 = T1 and T2.
Exploratory (uncorrected): every arm minus fp, additivity of the attention and MLP penalties (attn + mlp - hid), storage in kilobits per arm (ternary tensors at 1.58 bits per weight plus a 16-bit scale, others at 16 bits), seconds per run, divergences."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ARMS = ["fp", "hid", "all", "attn", "mlp"]


def load(arm, key="loss"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def welch(a, b, shift=0.0):
    na, nb = len(a), len(b); va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1)); d = a.mean() - b.mean()
    t95 = stats.t.ppf(0.975, df)
    return {"diff": float(d), "ci95": [float(d - t95 * se), float(d + t95 * se)], "df": float(df), "se": float(se),
            "p_greater_than_shift": float(stats.t.sf((d - shift) / se, df)), "p_less_than_shift": float(stats.t.cdf((d - shift) / se, df)),
            "p_two_sided": float(2 * stats.t.sf(abs(d / se), df)), "d": float(d / math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))}


def kilobits(V=65, d=128, L=4, ctx=128):
    """Storage in kilobits, closed form (no torch needed): ternary tensors 1.58 bits per weight plus one 16-bit scale per tensor, everything else 16 bits."""
    attn, mlp, emb = 4 * d * d, 8 * d * d, V * d            # per block: qkv + proj = 4 d^2; fc + out = 8 d^2; token embedding V d (the head has the same size)
    other = L * 4 * d + ctx * d + 2 * d                     # 2 LayerNorms per block (2 d parameters each), position embedding, final LayerNorm
    cfg = {"fp": (0, 0, 0), "hid": (1, 1, 0), "all": (1, 1, 1), "attn": (1, 0, 0), "mlp": (0, 1, 0)}
    out = {}
    for a, (ta, tm, te) in cfg.items():
        bits = other * 16
        bits += L * ((attn * 1.58 + 2 * 16) if ta else attn * 16) + L * ((mlp * 1.58 + 2 * 16) if tm else mlp * 16)
        bits += 2 * ((emb * 1.58 + 16) if te else emb * 16)
        out[a] = bits / 1000
    return out


def main():
    cell = {a: load(a) for a in ARMS}
    div = {a: int(load(a, "diverged").sum()) for a in ARMS}
    secs = {a: float(load(a, "train_seconds").mean()) for a in ARMS}
    kb = kilobits()
    out = {"arms": {}}
    L = ["| Arm | n | Test loss mean ± std (nats/char) | penalty vs fp (95% CI) | Storage (kilobits) | Train s / run | Diverged |", "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        x = cell[a]; p = welch(x, cell["fp"])
        L.append(f"| {a} | {len(x)} | {x.mean():.4f} ± {x.std(ddof=1):.4f} | " + ("—" if a == "fp" else f"{p['diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]") + f" | {kb[a]:.0f} | {secs[a]:.0f} | {div[a]} |")
        out["arms"][a] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "seconds": secs[a], "diverged": div[a], "kilobits": kb[a], "penalty_vs_fp": None if a == "fp" else p}
    t1 = welch(cell["all"], cell["hid"], 0.03)
    t2 = welch(cell["attn"], cell["mlp"], 0.02); t2b = welch(cell["attn"], cell["mlp"], -0.02)
    p1 = t1["p_greater_than_shift"]
    p2 = min(t2["p_greater_than_shift"], t2b["p_less_than_shift"])
    adj = holm([p1, p2])
    r1 = "shown: adding the embedding and head costs more than 0.03" if adj[0] < 0.05 else "not shown"
    r2 = "shown: attention-only and MLP-only differ by more than 0.02" if adj[1] < 0.05 else "not shown"
    L += ["", "Confirmatory (Holm over 2)", "", "| Test | estimate (nats/char) | 95% CI | df | p (raw, one-sided) | p (Holm) | result |", "|---|---|---|---|---|---|---|",
          f"| T1 all - hid > 0.03 | {t1['diff']:+.4f} | [{t1['ci95'][0]:+.4f}, {t1['ci95'][1]:+.4f}] | {t1['df']:.1f} | {p1:.4g} | {adj[0]:.4g} | {r1} |",
          f"| T2 abs(attn - mlp) > 0.02 | {t2['diff']:+.4f} | [{t2['ci95'][0]:+.4f}, {t2['ci95'][1]:+.4f}] | {t2['df']:.1f} | {p2:.4g} | {adj[1]:.4g} | {r2} |", "",
          "H1 (T1 and T2): " + ("**supported**" if adj[0] < 0.05 and adj[1] < 0.05 else "**not supported**"), ""]
    out["T1"] = {**t1, "p_raw": p1, "p_holm": float(adj[0]), "result": r1}; out["T2"] = {**t2, "p_raw": p2, "p_holm": float(adj[1]), "result": r2}
    out["h1"] = bool(adj[0] < 0.05 and adj[1] < 0.05)
    pa, pm, ph = (welch(cell[k], cell["fp"])["diff"] for k in ("attn", "mlp", "hid"))
    L += ["Exploratory (uncorrected)", "", f"- Penalties against fp: attn {pa:+.4f}, mlp {pm:+.4f}, hid {ph:+.4f}, all {welch(cell['all'], cell['fp'])['diff']:+.4f} nats/char; additivity: attn + mlp - hid = {pa + pm - ph:+.4f}.",
          f"- Storage: embedding and head ternary saves {kb['hid'] - kb['all']:.0f} kilobits ({(kb['hid'] - kb['all']) / kb['hid'] * 100:.1f}% of the hid model); all ternary arms against fp: hid {kb['hid'] / kb['fp'] * 100:.1f}%, all {kb['all'] / kb['fp'] * 100:.1f}%."]
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
