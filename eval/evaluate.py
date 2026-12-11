"""Evaluate keyword (BM25), semantic (embeddings) and hybrid (RRF) ranking.

Three test sets, each a list of (query, relevant document ids):

1. Duplicates   — real Stack Exchange questions closed as duplicates. Query = the duplicate's title,
                  relevant = the original question(s). People phrase the same problem differently,
                  so this measures robustness to wording. (The duplicate itself is excluded.)
2. Concepts     — hand-written descriptions of a concept that avoid its name
                  ("L2 penalized least squares"); relevant = the Wikipedia article ("Ridge regression").
3. How-to       — practical library questions ("fill missing values in a dataframe");
                  relevant = documentation pages whose URL contains the expected API name.

Metrics (cut-off 10): Recall@10, MRR@10 and nDCG@10 with binary relevance.

Usage: python eval/evaluate.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from search import SearchEngine  # noqa: E402

K = 10
MODES = ("keyword", "semantic", "hybrid")

CONCEPTS = {
    "L2 penalized least squares": "Ridge regression",
    "regression with an L1 penalty that makes coefficients exactly zero": "Lasso (statistics)",
    "probability of a result at least as extreme as the one observed under the null": "P-value",
    "sum of many independent random variables becomes approximately normal": "Central limit theorem",
    "sample average converges to the expected value as the sample grows": "Law of large numbers",
    "resampling the data with replacement to estimate uncertainty": "Bootstrapping (statistics)",
    "hold out folds of the data to estimate out-of-sample error": "Cross-validation (statistics)",
    "orthogonal directions of maximum variance in the data": "Principal component analysis",
    "partition points into k groups around the nearest mean": "K-means clustering",
    "linear model of the log odds of a binary outcome": "Logistic regression",
    "iteratively step in the direction of the negative gradient": "Gradient descent",
    "iterative maximum likelihood with latent variables alternating expectation and maximization steps": "Expectation–maximization algorithm",
    "random walk sampler that accepts proposals with a probability ratio": "Metropolis–Hastings algorithm",
    "nonparametric estimate of the survival curve with censored data": "Kaplan–Meier estimator",
    "test whether two categorical variables are associated using a contingency table": "Chi-squared test",
    "compare the means of two small samples assuming normality": "Student's t-test",
    "rank-based test comparing two independent samples": "Mann–Whitney U test",
    "compare means across several groups by partitioning variance": "Analysis of variance",
    "inflated false positives when testing many hypotheses at once": "Multiple comparisons problem",
    "correlation computed on ranks instead of raw values": "Spearman's rank correlation coefficient",
    "predictors in a regression are strongly correlated with each other": "Multicollinearity",
    "error variance that changes with the level of a predictor": "Homoscedasticity and heteroscedasticity",
    "model memorizes training data and generalizes poorly": "Overfitting",
    "trade-off between a model's systematic error and its sensitivity to the training set": "Bias–variance tradeoff",
    "many decision trees trained on bootstrap samples with random feature subsets": "Random forest",
    "factorize a matrix as U times Sigma times V transpose": "Singular value decomposition",
    "scalar lambda such that A v equals lambda v": "Eigenvalues and eigenvectors",
    "distribution of the count of events in a fixed interval of time": "Poisson distribution",
    "number of successes in n independent yes/no trials": "Binomial distribution",
    "continuous memoryless distribution of waiting times": "Exponential distribution",
    "distribution on the interval from zero to one used as a prior for a probability": "Beta distribution",
    "stochastic process where the next state depends only on the current state": "Markov chain",
    "smooth estimate of a probability density by placing a bump on every point": "Kernel density estimation",
    "plot of true positive rate against false positive rate": "Receiver operating characteristic",
    "harmonic mean of precision and recall": "F-score",
    "model selection criterion that penalizes the number of parameters, 2k minus 2 log likelihood": "Akaike information criterion",
    "time series whose mean and variance do not change over time": "Stationary process",
    "expected amount of information or surprise of a random variable": "Entropy (information theory)",
    "asymmetric measure of how one probability distribution differs from another": "Kullback–Leibler divergence",
    "optimize a function subject to equality constraints by adding multipliers": "Lagrange multiplier",
    "estimate parameters by choosing values that make the observed data most probable": "Maximum likelihood estimation",
    "a matrix whose transpose is its inverse": "Orthogonal matrix",
}

HOWTO = {
    "group rows and compute aggregates in a dataframe": ["groupby"],
    "join two dataframes on a common key column": ["merge"],
    "reshape a dataframe into a spreadsheet-style pivot table": ["pivot_table"],
    "fill missing values in a dataframe": ["fillna"],
    "moving average over a sliding window in pandas": ["rolling"],
    "split arrays into random train and test subsets": ["train_test_split"],
    "standardize features by removing the mean and scaling to unit variance": ["StandardScaler"],
    "exhaustive search over specified parameter values for an estimator": ["GridSearchCV"],
    "k-fold cross-validation iterator": ["KFold"],
    "compute confusion matrix to evaluate classification accuracy": ["confusion_matrix"],
    "encode categorical features as a one-hot numeric array": ["OneHotEncoder"],
    "ordinary least squares regression with statsmodels": ["OLS"],
    "t-test for the means of two independent samples": ["ttest_ind"],
    "test whether a sample comes from a normal distribution": ["shapiro", "normaltest"],
    "compute the inverse of a matrix": ["linalg.inv"],
    "draw random samples from a normal (Gaussian) distribution": ["random.normal", "Generator.normal"],
    "solve a linear matrix equation or system of linear scalar equations": ["linalg.solve"],
    "Pearson correlation coefficient and p-value for testing non-correlation": ["pearsonr"],
    "logistic regression classifier with regularization": ["LogisticRegression"],
    "principal component analysis dimensionality reduction": ["decomposition.PCA"],
    "read a comma-separated values file into a DataFrame": ["read_csv"],
    "remove duplicate rows from a dataframe": ["drop_duplicates"],
}


def dataset_duplicates(engine: SearchEngine) -> list[dict]:
    path = ROOT / "data" / "raw" / "se_duplicates.json"
    if not path.exists():
        return []
    ids = {r[0] for r in engine.con.execute("SELECT id FROM docs WHERE type = 'qa'")}
    seen, out = set(), []
    for p in json.loads(path.read_text(encoding="utf-8")):
        rel = [r for r in p["relevant"] if r in ids]
        if rel and p["query"] not in seen:
            seen.add(p["query"])
            out.append({"query": p["query"], "relevant": rel, "exclude": p["query_id"]})
    return out


def dataset_concepts(engine: SearchEngine) -> list[dict]:
    out = []
    for q, title in CONCEPTS.items():
        rows = [r[0] for r in engine.con.execute("SELECT id FROM docs WHERE type='concept' AND title = ?", (title,))]
        if rows:
            out.append({"query": q, "relevant": rows})
        else:
            print(f"  (concept not in index, skipped: {title})")
    return out


def dataset_howto(engine: SearchEngine) -> list[dict]:
    out = []
    for q, patterns in HOWTO.items():
        rel = set()
        for pat in patterns:
            rel |= {r[0] for r in engine.con.execute(
                "SELECT id FROM docs WHERE type='docs' AND (url LIKE ? OR title LIKE ?)", (f"%{pat}%", f"%{pat}%"))}
        if rel:
            out.append({"query": q, "relevant": sorted(rel)})
        else:
            print(f"  (no docs page for {patterns}, skipped)")
    return out


def score(ranked_ids: list[str], relevant: set[str]) -> dict:
    top = ranked_ids[:K]
    hits = [i for i, d in enumerate(top) if d in relevant]
    recall = len(hits) / min(len(relevant), K)
    mrr = 1 / (hits[0] + 1) if hits else 0.0
    dcg = sum(1 / math.log2(i + 2) for i in hits)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), K)))
    return {"recall": recall, "mrr": mrr, "ndcg": dcg / idcg if idcg else 0.0}


def evaluate(engine: SearchEngine, data: list[dict]) -> dict:
    id_of = dict(engine.con.execute("SELECT rowid, id FROM docs"))
    res = {}
    for mode in MODES:
        totals = {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
        for item in data:
            ranked = [id_of[r] for r in engine.rank(item["query"], mode)[:K + 1]]
            ranked = [d for d in ranked if d != item.get("exclude")]
            s = score(ranked, set(item["relevant"]))
            for k in totals:
                totals[k] += s[k]
        res[mode] = {k: round(v / max(len(data), 1), 3) for k, v in totals.items()}
    return res


def main():
    engine = SearchEngine(ROOT / "data" / "index")
    sets = {"Duplicates (Stack Exchange)": dataset_duplicates(engine),
            "Concepts (paraphrased)": dataset_concepts(engine),
            "How-to (library docs)": dataset_howto(engine)}
    results = {name: {"n": len(d), **evaluate(engine, d)} for name, d in sets.items() if d}
    lines = ["| Test set | Queries | Method | Recall@10 | MRR@10 | nDCG@10 |", "|---|---|---|---|---|---|"]
    for name, r in results.items():
        best = max(MODES, key=lambda m: r[m]["ndcg"])
        for m in MODES:
            label = {"keyword": "Keyword (BM25)", "semantic": "AI (embeddings)", "hybrid": "Hybrid (RRF)"}[m]
            b = lambda x: f"**{x:.3f}**" if m == best else f"{x:.3f}"
            lines.append(f"| {name if m == 'keyword' else ''} | {r['n'] if m == 'keyword' else ''} | {label} | "
                         f"{b(r[m]['recall'])} | {b(r[m]['mrr'])} | {b(r[m]['ndcg'])} |")
    table = "\n".join(lines)
    print(table)
    out = ROOT / "eval"
    (out / "results.md").write_text(table + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
