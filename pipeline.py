"""Analysis utilities for non-laboratory diabetes screening and cross-country validation across NHANES (USA), KNHANES (South Korea), and Iraq STEPS. Includes phenotype-guided clustering, risk modelling, conformal referral, SVM optimisation, and equity-analysis helpers used by the companion research notebook."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split

CONT = ["age","waist","hip","bmi","sbp","dbp"]; BIN = ["male","urban","tobacco","alcohol"]; ORD = ["edu","wealth_q"]
CORE = CONT + BIN + ORD

# ---------- models ----------
def make_models(seed=42, cont=CONT, cat=BIN + ORD):
    pre = lambda spl: ColumnTransformer([
        ("c", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            *([SplineTransformer(n_knots=4, degree=3)] if spl else [])), cont),
        ("o", SimpleImputer(strategy="most_frequent"), cat)])
    return {"LR": make_pipeline(pre(False), LogisticRegression(max_iter=2000)),
            "LR_spline": make_pipeline(pre(True), LogisticRegression(max_iter=3000)),
            "GBM": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                  l2_regularization=1.0, random_state=seed)}

def _logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def calib(y, p):
    z = _logit(p); a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + z))); step = np.sum(y - q) / np.sum(q * (1 - q)); a += step
        if abs(step) < 1e-8: break
    slope = LogisticRegression(C=1e10, max_iter=1000).fit(z.reshape(-1, 1), y).coef_[0, 0]
    return a, slope

KEEP = ["male","urban","wealth_q","age","caste_group","psu_id","fair_group","edu3","country"]

def loro(df, ycol, regions, models, features=CORE):
    rows, preds = [], []
    for r in regions:
        tr, te = df[df.region != r], df[df.region == r]
        for name, m in models.items():
            m.fit(tr[features], tr[ycol]); p = m.predict_proba(te[features])[:, 1]; y = te[ycol].to_numpy()
            a, s = calib(y, p)
            rows.append(dict(model=name, held_out=r, n=len(te), events=int(y.sum()), auroc=roc_auc_score(y, p),
                             brier=brier_score_loss(y, p), cal_intercept=a, cal_slope=s, O_E=y.mean() / p.mean()))
            preds.append(pd.DataFrame({"model": name, "region": r, "y": y, "p": p,
                                       **{c: te[c].to_numpy() for c in KEEP if c in te}}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)

# ---------- conformal three-way referral ----------
def cq(s, alpha):
    n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(s)[k - 1]
def thresholds(y, p, alpha): return cq(1 - p[y == 1], alpha), cq(p[y == 0], alpha)
def three_way(p, q1, q0):
    in1, in0 = (1 - p) <= q1, p <= q0
    return np.where(in1 & ~in0, "refer", np.where(in0 & ~in1, "reassure", "defer"))
def summarize(y, d):
    pos = y == 1
    return dict(n=len(y), events=int(pos.sum()), cov_pos=np.mean(d[pos] != "reassure"),
                cov_neg=np.mean(d[~pos] != "refer"), refer=np.mean(d == "refer"),
                reassure=np.mean(d == "reassure"), defer=np.mean(d == "defer"),
                missed_cases=int((pos & (d == "reassure")).sum()),
                tests_per_case=np.sum(d != "reassure") / max(np.sum(pos & (d != "reassure")), 1))

def conformal_loro(df, ycol, regions, model_name="LR", alpha=0.10, local_frac=0.30, seed=42,
                   features=None, cont=CONT, cat=BIN + ORD):
    features = features or (cont + cat)
    rows = []
    for r in regions:
        tr_all, te = df[df.region != r], df[df.region == r]
        tr, cal_g = train_test_split(tr_all, test_size=0.2, stratify=tr_all[ycol], random_state=seed)
        m = make_models(seed, cont=cont, cat=cat)[model_name].fit(tr[features], tr[ycol])
        loc, test = train_test_split(te, test_size=1 - local_frac, stratify=te[ycol], random_state=seed)
        p_g, p_l, p_t = (m.predict_proba(x[features])[:, 1] for x in (cal_g, loc, test))
        y_g, y_l, y_t = cal_g[ycol].to_numpy(), loc[ycol].to_numpy(), test[ycol].to_numpy()
        a, _ = calib(y_l, p_l); p_rc = 1 / (1 + np.exp(-(_logit(p_t) + a)))
        for scheme, (yc, pc) in {"global_calibration": (y_g, p_g), "local_calibration": (y_l, p_l)}.items():
            q1, q0 = thresholds(yc, pc, alpha)
            rows.append(dict(region=r, scheme=scheme, **summarize(y_t, three_way(p_t, q1, q0)),
                             O_E_before=y_t.mean() / p_t.mean(), O_E_after_local_recal=y_t.mean() / p_rc.mean()))
    return pd.DataFrame(rows)

def dca_table(y, p, ts=np.arange(0.01, 0.11, 0.01)):
    n, prev = len(y), y.mean()
    return pd.DataFrame([dict(threshold=round(t, 2),
                              model=(np.sum((p >= t) & (y == 1)) - np.sum((p >= t) & (y == 0)) * t / (1 - t)) / n,
                              treat_all=prev - (1 - prev) * t / (1 - t), treat_none=0.0) for t in ts])

# ---------- fairness ----------
def add_groups(pr):
    pr = pr.copy()
    pr["sex"] = np.where(pr.male == 1, "Men", "Women")
    pr["age_band"] = np.where(pr.age >= 50, "50-54", "45-49")
    pr["wealth"] = pd.cut(pr.wealth_q, [0, 2, 3, 5], labels=["Poorest 40%", "Middle", "Richest 40%"]).astype(str)
    pr["residence"] = np.where(pr.urban == 1, "Urban", "Rural")
    if "caste_group" in pr:
        pr["social_group"] = pr.caste_group.map({1: "SC", 2: "ST", 3: "OBC", 4: "None of these"}).fillna("Missing")
    return pr

GROUPS = ["sex", "age_band", "wealth", "residence", "social_group", "region"]

def group_rates(g, t, groups=GROUPS):
    out = []
    for col in [c for c in groups if c in g]:
        for lev, h in g.groupby(col):
            pos, neg = h.y == 1, h.y == 0
            out.append(dict(group=col, level=lev, n=len(h), events=int(pos.sum()),
                            fnr=np.mean(h.p[pos] < t) if pos.any() else np.nan,
                            fpr=np.mean(h.p[neg] >= t) if neg.any() else np.nan))
    return pd.DataFrame(out)

def fairness(pr, model="LR", sens=0.80, n_boot=200, seed=42, groups=None, prepare=add_groups):
    """Threshold set for 80% overall sensitivity; FNR/FPR by group; gaps with PSU-cluster bootstrap CIs.
    groups: list of group columns (default GROUPS); prepare: function adding group columns (or None)."""
    groups = groups or GROUPS
    g = pr[pr.model == model].reset_index(drop=True)
    if prepare is not None: g = prepare(g)
    t = np.quantile(g.loc[g.y == 1, "p"], 1 - sens)
    rates = group_rates(g, t, groups)
    gap = lambda r: r.groupby("group").agg(fnr_gap=("fnr", lambda x: x.max() - x.min()),
                                           eo_gap=("fpr", lambda x: x.max() - x.min()))
    point = gap(rates)
    rng = np.random.default_rng(seed); ids = g.psu_id.unique(); idx = g.groupby("psu_id").indices; boots = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])
        boots.append(gap(group_rates(g.iloc[pick], t, groups)))
    b = pd.concat(boots)
    ci = b.groupby(level=0).quantile([0.025, 0.975]).unstack()
    ci.columns = [f"{m}_{q}" for m, q in ci.columns]
    return t, rates, point.join(ci)

# ---------- figures ----------
def _save(fig, path):
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight"); fig.savefig(path + ".pdf", bbox_inches="tight"); plt.close(fig)

def fig_calibration(pr, model, path, bins=10):
    g = pr[pr.model == model]; regs = sorted(g.region.unique())
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), sharex=True, sharey=True)
    for ax, r in zip(axes.flat, regs):
        h = g[g.region == r].copy(); h["bin"] = pd.qcut(h.p, bins, duplicates="drop")
        c = h.groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"))
        lim = max(c.max().max(), 0.01) * 1.1
        ax.plot([0, lim], [0, lim], color="0.6", lw=0.8, ls="--"); ax.plot(c.pred, c.obs, "o-", color="#1f5f8b", ms=4)
        ax.set_title(r, fontsize=10)
    for ax in axes[-1]: ax.set_xlabel("Predicted risk")
    for ax in axes[:, 0]: ax.set_ylabel("Observed proportion")
    _save(fig, path)

def fig_dca(dca, path):
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(dca.threshold, dca.model, label="Model", color="#1f5f8b", lw=2)
    ax.plot(dca.threshold, dca.treat_all, label="Test everyone", color="0.4", ls="--")
    ax.axhline(0, color="0.7", lw=1, label="Test no one")
    ax.set_ylim(min(-0.01, dca.model.min() - 0.005), max(dca.treat_all.max(), dca.model.max()) * 1.15 + 1e-3)
    ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit"); ax.legend(frameon=False, fontsize=8)
    _save(fig, path)

def fig_conformal(cf, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    cols = {"refer": "#c0392b", "defer": "#f0b429", "reassure": "#2e8b57"}
    for ax, (scheme, h) in zip(axes, cf.groupby("scheme")):
        h = h.set_index("region"); left = np.zeros(len(h))
        for k, c in cols.items():
            ax.barh(h.index, h[k], left=left, color=c, label=k.capitalize()); left += h[k].to_numpy()
        for i, cv in enumerate(h.cov_pos): ax.text(1.01, i, f"{cv:.2f}", va="center", fontsize=8)
        ax.set_title(scheme.replace("_", " ").capitalize() + " (case coverage at right)", fontsize=9)
        ax.set_xlim(0, 1.12); ax.set_xlabel("Share of people")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    _save(fig, path)

def fig_fairness(rates, path):
    r = rates.dropna(subset=["fnr"]).copy(); r["label"] = r.group + ": " + r.level.astype(str)
    fig, ax = plt.subplots(figsize=(5.5, 0.28 * len(r) + 1))
    ax.scatter(r.fnr, r.label, color="#1f5f8b", s=18); ax.axvline(0.20, color="0.6", ls="--", lw=0.8)
    ax.set_xlabel("Missed cases (FNR) at 80% overall sensitivity"); ax.invert_yaxis(); _save(fig, path)

# =====================================================================
# Phenotype-guided model (ensemble clustering, gated by a cross-fitted dip test)
# =====================================================================
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

def dip_gate(Xs, n_splits=5, alpha=0.05, seed=42):
    """Cross-fitted unimodality test: 2-means axis learned on half A, dip test on half B's projection.
    Returns (passed, median p). Bonferroni-free: uses the median p over splits."""
    import diptest
    rng = np.random.default_rng(seed); ps = []
    for s in range(n_splits):
        idx = rng.permutation(len(Xs)); a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
        km = KMeans(2, n_init=5, random_state=seed + s).fit(Xs[a])
        axis = km.cluster_centers_[1] - km.cluster_centers_[0]; axis /= np.linalg.norm(axis)
        proj = Xs[b] @ axis
        ps.append(diptest.diptest(proj[: min(len(proj), 20000)])[1])
    p = float(np.median(ps)); return p < alpha, p

def consensus_k(Xs, ks=range(2, 7), n_runs=20, n_sub=3000, seed=42):
    """Consensus clustering: K chosen by highest bootstrap stability (mean pairwise ARI on a shared subsample)."""
    rng = np.random.default_rng(seed); base = rng.choice(len(Xs), min(n_sub, len(Xs)), replace=False)
    stab = {}
    for k in ks:
        labs = []
        for r in range(n_runs):
            boot = rng.choice(len(Xs), len(base), replace=True)
            km = KMeans(k, n_init=3, random_state=seed + r).fit(Xs[boot]); labs.append(km.predict(Xs[base]))
        aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(n_runs) for j in range(i + 1, n_runs)]
        stab[k] = float(np.mean(aris))
    return max(stab, key=stab.get), stab

PHENO = ["waist", "hip", "bmi", "sbp", "dbp"]      # body size and blood pressure; age excluded (restricted, integer)

def _dejitter(X, seed=42):
    """Break ties from rounding (integer BP, 0.1-cm waist) so the dip test is not fooled by discreteness."""
    rng = np.random.default_rng(seed); X = np.asarray(X, float).copy()
    for j in range(X.shape[1]):
        u = np.unique(X[:, j]); d = np.diff(u); res = d[d > 0].min() if (d > 0).any() else 0
        X[:, j] += rng.uniform(-res / 2, res / 2, len(X))
    return X

class PhenotypeGuided(BaseEstimator, ClassifierMixin):
    """Phenotypes from continuous predictors (fit inside the training fold); LR with phenotype indicators and
    phenotype x predictor interactions (L2). Falls back to the global LR when the dip gate is not passed."""
    def __init__(self, cont=CONT, cat=BIN + ORD, pheno=PHENO, C=1.0, seed=42):
        self.cont, self.cat, self.pheno, self.C, self.seed = cont, cat, pheno, C, seed
    def phenotype(self, X):
        Xc = self.scaler_.transform(self.imp_c_.transform(X[self.cont]))
        return self.km_.predict(Xc[:, self.pidx_]) if self.k_ > 1 else np.zeros(len(X), int)
    def _design(self, X):
        Xc = self.scaler_.transform(self.imp_c_.transform(X[self.cont])); Xo = self.imp_o_.transform(X[self.cat])
        if self.k_ == 1: return np.hstack([Xc, Xo])
        ph = self.km_.predict(Xc[:, self.pidx_]); H = np.eye(self.k_)[ph][:, 1:]
        inter = np.hstack([Xc * H[:, [j]] for j in range(H.shape[1])])
        return np.hstack([Xc, Xo, H, inter])
    def fit(self, X, y):
        self.imp_c_ = SimpleImputer(strategy="median").fit(X[self.cont])
        self.imp_o_ = SimpleImputer(strategy="most_frequent").fit(X[self.cat])
        Xc = self.imp_c_.transform(X[self.cont]); self.scaler_ = StandardScaler().fit(Xc)
        self.pidx_ = [self.cont.index(c) for c in self.pheno]
        Xs = self.scaler_.transform(Xc)[:, self.pidx_]
        self.gate_passed_, self.gate_p_ = dip_gate(StandardScaler().fit_transform(_dejitter(Xc[:, self.pidx_], self.seed)),
                                                   seed=self.seed)
        if self.gate_passed_:
            self.k_, self.stability_ = consensus_k(Xs, seed=self.seed)
            self.km_ = KMeans(self.k_, n_init=10, random_state=self.seed).fit(Xs)
        else:
            self.k_, self.stability_ = 1, {}
        self.lr_ = LogisticRegression(C=self.C, max_iter=3000).fit(self._design(X), y)
        self.classes_ = self.lr_.classes_; return self
    def predict_proba(self, X): return self.lr_.predict_proba(self._design(X))
    def predict(self, X): return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

# =====================================================================
# Optimized SVM (Nystroem RBF + linear SVM + sigmoid calibration), equal-budget tuning
# =====================================================================
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score

def make_svm(C=1.0, gamma=0.1, n_components=300, seed=42, cont=CONT, cat=BIN + ORD):
    pre = ColumnTransformer([("c", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), cont),
                             ("o", make_pipeline(SimpleImputer(strategy="most_frequent"), StandardScaler()), cat)])
    svm = make_pipeline(pre, Nystroem(kernel="rbf", gamma=gamma, n_components=n_components, random_state=seed),
                        LinearSVC(C=C, class_weight="balanced", max_iter=5000))
    return CalibratedClassifierCV(svm, method="sigmoid", cv=3)

BOUNDS = [(-3.0, 2.0), (-4.0, 0.0)]          # log10 C, log10 gamma

def tune_svm(X, y, method, budget=20, n_sub=8000, seed=42):
    """Returns best (C, gamma), best inner-CV AUROC, and the evaluation trace. Same budget for every method."""
    rng = np.random.default_rng(seed)
    if len(X) > n_sub:
        _, idx = train_test_split(np.arange(len(X)), test_size=n_sub, stratify=y, random_state=seed)
        X, y = X.iloc[idx], y.iloc[idx] if hasattr(y, "iloc") else y[idx]
    cv = StratifiedKFold(3, shuffle=True, random_state=seed); trace = []
    def score(theta):
        C, g = 10 ** theta[0], 10 ** theta[1]
        s = cross_val_score(make_svm(C, g, seed=seed), X, y, cv=cv, scoring="roc_auc").mean()
        trace.append((C, g, s)); return s
    if method == "random":
        for _ in range(budget): score([rng.uniform(*BOUNDS[0]), rng.uniform(*BOUNDS[1])])
    elif method == "de":
        from scipy.optimize import differential_evolution
        pop = 5; gens = max(budget // (pop * 2) - 1, 0)     # evaluations = pop*dim*(gens+1)
        differential_evolution(lambda t: -score(t), BOUNDS, popsize=pop, maxiter=gens, polish=False,
                               seed=seed, init="latinhypercube", tol=0)
    elif method == "bayes":
        import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        st.optimize(lambda t: score([t.suggest_float("lc", *BOUNDS[0]), t.suggest_float("lg", *BOUNDS[1])]),
                    n_trials=budget)
    trace = trace[:budget]; best = max(trace, key=lambda r: r[2])
    return dict(method=method, C=best[0], gamma=best[1], inner_auc=best[2], n_evals=len(trace)), trace


# =====================================================================
# Comparator: partial Indian Diabetes Risk Score (age + waist points only)
# =====================================================================
def partial_idrs(age, waist, male):
    """Age: <35 = 0, 35-49 = 20, >=50 = 30. Waist (cm): women <80 = 0, 80-89 = 10, >=90 = 20;
    men <90 = 0, 90-99 = 10, >=100 = 20. Physical activity and family history omitted."""
    age, waist, male = np.asarray(age, float), np.asarray(waist, float), np.asarray(male, int)
    a = np.where(age >= 50, 30, np.where(age >= 35, 20, 0))
    cut1, cut2 = np.where(male == 1, 90, 80), np.where(male == 1, 100, 90)
    w = np.where(waist >= cut2, 20, np.where(waist >= cut1, 10, 0))
    return a + w
