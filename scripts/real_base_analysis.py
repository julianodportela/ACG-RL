"""Offline analysis of a base-model pass: headroom, token cost vs difficulty, and how well
prompt attributes / frozen prompt representations predict success probability and token cost.

All selection numbers are "learnability per million sampled tokens": sum_i w_i l_i / sum_i w_i c_i
with l_i the unbiased estimate of p_i (1 - p_i) and c_i the mean tokens per rollout. Whenever a
weight uses a prompt's own rollouts, it uses only the first half and is scored on the second half.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def load_records(folder):
    recs = []
    for chunk in sorted((Path(folder) / "chunks").glob("*.jsonl.gz")):
        with gzip.open(chunk, "rt") as f:
            recs += [json.loads(line) for line in f if line.strip()]
    return recs


def density(w, l, c):
    return 1e6 * float(np.sum(w * l) / np.sum(w * c))


def unbiased_l(k, n):
    return k * (n - k) / (n * (n - 1.0))


def fit_predict(Xtr, ktr, ntr, ctr, Xte, C=1.0, alpha=10.0):
    """Binomial logistic regression for p and ridge for log cost."""
    from sklearn.linear_model import LogisticRegression, Ridge

    rows = np.concatenate([Xtr, Xtr])
    y = np.concatenate([np.ones(len(Xtr)), np.zeros(len(Xtr))])
    wt = np.concatenate([ktr, ntr - ktr]).astype(float)
    keep = wt > 0
    clf = LogisticRegression(C=C, max_iter=400)
    clf.fit(rows[keep], y[keep], sample_weight=wt[keep])
    p = clf.predict_proba(Xte)[:, 1]
    reg = Ridge(alpha=alpha).fit(Xtr, np.log(ctr))
    return p, np.exp(reg.predict(Xte))


def auroc(score, label):
    from sklearn.metrics import roc_auc_score

    if label.min() == label.max():
        return float("nan")
    return float(roc_auc_score(label, score))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="base pass folder, e.g. runs/base-q17-small/math.train")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--features", type=Path)
    ap.add_argument("--attrs", default="")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    from acg_rl.real import select as S
    from acg_rl.real.data import load

    rows_all = load(args.pool)
    recs = {r["id"]: r for r in load_records(args.run)}
    rows = [r for r in rows_all if r["id"] in recs]
    N = len(rows)
    n = np.array([recs[r["id"]]["n"] for r in rows], dtype=float)
    k = np.array([recs[r["id"]]["k"] for r in rows], dtype=float)
    tok = np.array([recs[r["id"]]["tokens"] for r in rows], dtype=float)  # [N, n]
    out = np.array([[o == "correct" for o in recs[r["id"]]["outcomes"]] for r in rows], dtype=float)
    capped = np.array([[o == "capped" for o in recs[r["id"]]["outcomes"]] for r in rows], dtype=float)
    G = int(n[0])
    c = tok.mean(axis=1)
    l = unbiased_l(k, n)
    report = dict(run=str(args.run), prompts=N, group=G, acc=float(k.sum() / n.sum()),
                  mean_tokens=float(c.mean()), capped=float(capped.mean()))
    print(f"== {args.run}  prompts={N} acc={report['acc']:.4f} mean tokens={c.mean():.0f} capped={capped.mean():.4f}")

    # 1. cost by solve count
    print("solve count:   " + " ".join(f"{j:>7d}" for j in range(G + 1)))
    share = [float(np.mean(k == j)) for j in range(G + 1)]
    cost_k = [float(c[k == j].mean()) if np.any(k == j) else float("nan") for j in range(G + 1)]
    tok_share = [float(c[k == j].sum() / c.sum()) for j in range(G + 1)]
    cap_k = [float(capped[k == j].mean()) if np.any(k == j) else float("nan") for j in range(G + 1)]
    print("prompt share:  " + " ".join(f"{x:7.3f}" for x in share))
    print("token share:   " + " ".join(f"{x:7.3f}" for x in tok_share))
    print("mean tokens:   " + " ".join(f"{x:7.0f}" for x in cost_k))
    print("capped rate:   " + " ".join(f"{x:7.3f}" for x in cap_k))
    report.update(share_by_k=share, token_share_by_k=tok_share, tokens_by_k=cost_k, capped_by_k=cap_k,
                  zero_variance=share[0] + share[-1], zero_variance_token_share=tok_share[0] + tok_share[-1])
    # tokens of correct vs wrong completions
    report["tokens_correct"] = float((tok * out).sum() / max(1.0, out.sum()))
    report["tokens_wrong"] = float((tok * (1 - out)).sum() / max(1.0, (1 - out).sum()))
    print(f"zero-variance prompts {report['zero_variance']:.3f} take {report['zero_variance_token_share']:.3f} of the tokens; "
          f"tokens per correct completion {report['tokens_correct']:.0f}, per wrong {report['tokens_wrong']:.0f}")
    print(f"corr(log cost, k/n) = {np.corrcoef(np.log(c), k / n)[0, 1]:.3f}")

    # 2. split-half oracle selection
    h = G // 2
    k1, k2 = out[:, :h].sum(axis=1), out[:, h:].sum(axis=1)
    c1, c2 = tok[:, :h].mean(axis=1), tok[:, h:].mean(axis=1)
    l1, l2 = unbiased_l(k1, h), unbiased_l(k2, h)
    p1 = (k1 + 0.5) / (h + 1.0)
    base = density(np.ones(N), l2, c2)
    sel = {"uniform": base}
    for name, w in [("own p(1-p)", p1 * (1 - p1)), ("own p(1-p)/c", p1 * (1 - p1) / c1),
                    ("own p(1-p)/c, floor .1", 0.9 * (p1 * (1 - p1) / c1) / np.sum(p1 * (1 - p1) / c1) + 0.1 / N),
                    ("own mixed only", ((k1 > 0) & (k1 < h)).astype(float) + 1e-9),
                    ("own mixed only /c", (((k1 > 0) & (k1 < h)).astype(float) + 1e-9) / c1)]:
        sel[name] = density(w, l2, c2)
    print(f"learnability per Mtok (second half), uniform {base:.1f}; " +
          "; ".join(f"{a} x{b / base:.2f}" for a, b in sel.items() if a != "uniform"))
    report["oracle_split_half"] = sel

    # 3. predictors
    names = [a for a in args.attrs.split(",") if a]
    blocks = {}
    if names:
        Xm, lab_m, _ = S.attribute_features(rows, names, interactions=False)
        Xi, lab_i, _ = S.attribute_features(rows, names, interactions=True)
        blocks["attrs main"] = Xm[:, 1:]
        blocks["attrs +inter"] = Xi[:, 1:]
        for a in names:
            Xa, _, _ = S.attribute_features(rows, [a], interactions=False)
            if Xa.shape[1] > 1:
                blocks[f"only {a}"] = Xa[:, 1:]
    if args.features:
        feats = np.load(args.features)
        meta = json.loads(args.features.with_suffix(".json").read_text())
        pos = {i: j for j, i in enumerate(meta["ids"])}
        take = np.array([pos[r["id"]] for r in rows])
        feats = feats[take]
        for kdim in (16, 64, 256):
            Z = S.hidden_features(feats, kdim)
            blocks[f"hidden pca{kdim}"] = Z
            if names and kdim == 64:
                blocks["attrs +inter +hidden64"] = np.concatenate([blocks["attrs +inter"], Z], axis=1)
        ptok = np.array(meta["prompt_tokens"], dtype=float)[take]
        blocks["prompt length"] = np.log(ptok)[:, None]
    rng = np.random.default_rng(0)
    fold = rng.integers(0, args.folds, N)
    table = {}
    print(f"{'features':28s} {'dim':>5s} {'AUC k>0':>8s} {'AUC k=n':>8s} {'spear p':>8s} {'R2 logc':>8s} "
          f"{'x l':>6s} {'x l/c':>6s} {'x l/c fl':>8s}   (x = learnability per Mtok relative to uniform, cross-validated)")
    full = density(np.ones(N), l, c)
    from scipy.stats import spearmanr

    for name, X in blocks.items():
        p_hat, c_hat = np.zeros(N), np.zeros(N)
        for f in range(args.folds):
            tr, te = fold != f, fold == f
            p_hat[te], c_hat[te] = fit_predict(X[tr], k[tr], n[tr], c[tr], X[te])
        s0 = p_hat * (1 - p_hat)
        s1 = s0 / c_hat
        s1f = 0.9 * s1 / s1.sum() + 0.1 / N
        r2 = 1 - np.sum((np.log(c) - np.log(c_hat)) ** 2) / np.sum((np.log(c) - np.log(c).mean()) ** 2)
        row = dict(dim=int(X.shape[1]), auc_any=auroc(p_hat, (k > 0).astype(int)),
                   auc_all=auroc(p_hat, (k == n).astype(int)),
                   spearman=float(spearmanr(p_hat, k / n).statistic), r2_logcost=float(r2),
                   gain_l=density(s0, l, c) / full, gain_lc=density(s1, l, c) / full,
                   gain_lc_floor=density(s1f, l, c) / full,
                   mixed_rate=float(np.sum(s1f * ((k > 0) & (k < n))) / np.sum(s1f)),
                   mean_cost=float(np.sum(s1f * c) / np.sum(s1f)))
        table[name] = row
        print(f"{name:28s} {row['dim']:5d} {row['auc_any']:8.3f} {row['auc_all']:8.3f} {row['spearman']:8.3f} "
              f"{row['r2_logcost']:8.3f} {row['gain_l']:6.2f} {row['gain_lc']:6.2f} {row['gain_lc_floor']:8.2f}")
    report["predictors"] = table
    # 3b. sharpness of the sampling distribution for selected feature sets
    sharp = {}
    for name in [b for b in ("attrs +inter", "hidden pca64", "attrs +inter +hidden64") if b in blocks]:
        X = blocks[name]
        p_hat, c_hat = np.zeros(N), np.zeros(N)
        for f in range(args.folds):
            tr, te = fold != f, fold == f
            p_hat[te], c_hat[te] = fit_predict(X[tr], k[tr], n[tr], c[tr], X[te])
        sharp[name] = {}
        line = []
        for kappa in (0.0, 1.0):
            for gamma in (1.0, 2.0, 4.0, 8.0):
                s_ = (p_hat * (1 - p_hat)) ** gamma / c_hat ** kappa
                w = 0.9 * s_ / s_.sum() + 0.1 / N
                d = density(w, l, c) / full
                ess = 1.0 / np.sum((w / w.sum()) ** 2) / N
                mixed = float(np.sum(w * ((k > 0) & (k < n))) / np.sum(w))
                sharp[name][f"g{gamma:g}_k{kappa:g}"] = dict(gain=d, ess=float(ess), mixed=mixed,
                                                           cost=float(np.sum(w * c) / np.sum(w)),
                                                           p=float(np.sum(w * k / n) / np.sum(w)))
                line.append(f"g{gamma:g}/k{kappa:g}: x{d:.2f} mixed {mixed:.2f} ess {ess:.2f} cost {np.sum(w * c) / np.sum(w):.0f}")
        print(f"sharpness [{name}] (floor .1): " + " | ".join(line))
        # mixed-group probability as the utility instead of p(1-p)
        for kappa in (0.0, 1.0):
            u = 1 - p_hat ** G - (1 - p_hat) ** G
            w = 0.9 * (u / c_hat ** kappa) / np.sum(u / c_hat ** kappa) + 0.1 / N
            print(f"   utility = P(mixed group), kappa {kappa:g}: x{density(w, l, c) / full:.2f} "
                  f"mixed {np.sum(w * ((k > 0) & (k < n))) / np.sum(w):.2f}")
    report["sharpness"] = sharp
    report["uniform_density"] = full
    report["uniform_mixed_rate"] = float(np.mean((k > 0) & (k < n)))

    # 4. how many observed groups does the predictor need?  (train on m prompts, score the rest)
    best = "attrs +inter +hidden64" if "attrs +inter +hidden64" in blocks else ("hidden pca64" if "hidden pca64" in blocks else None)
    curve = {}
    for name in [b for b in ("attrs +inter", "hidden pca64", best) if b in blocks]:
        if name in curve:
            continue
        X = blocks[name]
        curve[name] = {}
        for m in (250, 1000, 4000):
            if m >= N * 0.8:
                continue
            perm = rng.permutation(N)
            tr, te = perm[:m], perm[m:]
            ph, ch = fit_predict(X[tr], k[tr], n[tr], c[tr], X[te], C=0.3)
            s = ph * (1 - ph) / ch
            curve[name][m] = density(s, l[te], c[te]) / density(np.ones(len(te)), l[te], c[te])
        print(f"gain of p(1-p)/c with {name} fitted on m prompts: " + ", ".join(f"m={m}: x{v:.2f}" for m, v in curve[name].items()))
    report["learning_curve"] = curve
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
