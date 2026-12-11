"""Collect the lead section of Wikipedia articles on statistics, probability, ML and mathematics.

Uses the MediaWiki API (category members + TextExtracts). Text is CC BY-SA 4.0;
every result links to the article.

Usage: python pipeline/fetch_wikipedia.py
"""
from __future__ import annotations

import re
import time

from common import RAW, clean_text, get, write_jsonl

API = "https://en.wikipedia.org/w/api.php"

# category -> depth (how many levels of subcategories to follow)
SEEDS = {
    # statistics
    "Statistical theory": 0, "Statistical inference": 0, "Statistical hypothesis testing": 0,
    "Statistical tests": 1, "Regression analysis": 1, "Bayesian statistics": 0, "Estimation theory": 0,
    "Nonparametric statistics": 0, "Time series": 0, "Multivariate statistics": 0, "Sampling (statistics)": 0,
    "Design of experiments": 0, "Survival analysis": 0, "Summary statistics": 0, "Statistical models": 0,
    "Causal inference": 0, "Econometrics": 0, "Statistical classification": 0, "Robust statistics": 0,
    "Statistical deviation and dispersion": 0, "Resampling (statistics)": 0, "Statistical ratios": 0,
    "Categorical data": 0, "Missing data": 0, "Statistical data types": 0,
    # probability
    "Probability theory": 0, "Probability distributions": 1, "Stochastic processes": 0, "Markov models": 0,
    "Monte Carlo methods": 0, "Information theory": 0,
    # machine learning / data science
    "Machine learning algorithms": 1, "Machine learning": 0, "Deep learning": 0, "Cluster analysis": 0,
    "Classification algorithms": 0, "Dimension reduction": 0, "Artificial neural networks": 0,
    "Ensemble learning": 0, "Data mining": 0, "Data analysis": 0, "Feature selection": 0,
    "Model selection": 0, "Loss functions": 0, "Kernel methods for machine learning": 0,
    # mathematics
    "Linear algebra": 0, "Matrix theory": 0, "Matrix decompositions": 0, "Mathematical optimization": 0,
    "Convex optimization": 0, "Numerical analysis": 0, "Numerical linear algebra": 0, "Calculus": 0,
    "Real analysis": 0, "Measure theory": 0, "Combinatorics": 0, "Graph theory": 0, "Mathematical logic": 0,
    "Number theory": 0, "Topology": 0, "Differential equations": 0, "Fourier analysis": 0,
    "Theorems in probability theory": 0, "Theorems in statistics": 0, "Inequalities": 0,
    "Parametric statistics": 0, "Statistical distance": 0, "Statistical principles": 0, "Statistical forecasting": 0,
    "Covariance and correlation": 0, "Means": 0, "Normal distribution": 0, "Point estimation performance": 0,
    "Statistical software": 0, "Data visualization": 0, "Supervised learning": 0, "Unsupervised learning": 0,
    "Reinforcement learning": 0, "Natural language processing": 0, "Computational statistics": 0,
    "Linear algebra stubs": 0, "Matrices": 0, "Optimization algorithms and methods": 0, "Gradient methods": 0,
    "Probability interpretations": 0, "Experimental design": 0, "Clinical trials": 0, "Epidemiology": 0,
    "Psychometrics": 0, "Biostatistics": 0, "Spatial analysis": 0, "Bayesian inference": 0,
}

# Core articles fetched by title, so the basics are always present whatever the categories contain.
CORE = """Maximum likelihood estimation|Heteroscedasticity|Kullback–Leibler divergence|Multiple comparisons problem|
Orthogonal matrix|Standard deviation|Variance|Normal distribution|Bayes' theorem|Linear regression|Confidence interval|
Statistical hypothesis test|Type I and type II errors|Power (statistics)|Effect size|Correlation|Covariance|Covariance matrix|
Expected value|Median|Mode (statistics)|Quantile|Percentile|Interquartile range|Outlier|Skewness|Kurtosis|Histogram|Box plot|
Q–Q plot|Simpson's paradox|Confounding|Randomized controlled trial|A/B testing|Bonferroni correction|False discovery rate|
Jackknife resampling|Markov chain Monte Carlo|Gibbs sampling|Hidden Markov model|Kalman filter|Autoregressive model|
Moving-average model|Exponential smoothing|Fourier transform|Convolution|Gradient boosting|XGBoost|Decision tree learning|
Naive Bayes classifier|K-nearest neighbors algorithm|Support vector machine|Neural network (machine learning)|Backpropagation|
Stochastic gradient descent|Regularization (mathematics)|Elastic net regularization|Generalized linear model|Poisson regression|
Mixed model|Multilevel model|Analysis of covariance|Instrumental variables estimation|Difference in differences|
Propensity score matching|Regression discontinuity design|Granger causality|Cointegration|Unit root|Dickey–Fuller test|
Student's t-distribution|Chi-squared distribution|F-distribution|Gamma distribution|Log-normal distribution|
Continuous uniform distribution|Multivariate normal distribution|Dirichlet distribution|Conjugate prior|Prior probability|
Posterior probability|Likelihood function|Fisher information|Cramér–Rao bound|Sufficient statistic|Bias of an estimator|
Consistent estimator|Mean squared error|Method of moments (statistics)|Delta method|Bayesian information criterion|Cross-entropy|
Softmax function|Sigmoid function|Logit|Odds ratio|Relative risk|Sensitivity and specificity|Precision and recall|
Confusion matrix|Imputation (statistics)|Feature scaling|Standard score|One-hot|Curse of dimensionality|
T-distributed stochastic neighbor embedding|Linear discriminant analysis|Factor analysis|Independent component analysis|
Hierarchical clustering|DBSCAN|Mixture model|Matrix multiplication|Determinant|Invertible matrix|Rank (linear algebra)|
Definite matrix|QR decomposition|Cholesky decomposition|LU decomposition|Moore–Penrose inverse|Norm (mathematics)|
Inner product space|Taylor series|Integral|Derivative|Partial derivative|Jacobian matrix and determinant|Hessian matrix|
Newton's method|Convex function|Linear programming|Dynamic programming|Simulated annealing|Monte Carlo method|
Law of total probability|Conditional probability|Independence (probability theory)|Random variable|
Probability density function|Cumulative distribution function|Moment-generating function|
Characteristic function (probability theory)|Chebyshev's inequality|Jensen's inequality|Markov's inequality|
Martingale (probability theory)|Brownian motion|Poisson point process|Ridge regression|Lasso (statistics)|P-value|
Central limit theorem|Law of large numbers|Bootstrapping (statistics)|Cross-validation (statistics)|
Principal component analysis|K-means clustering|Logistic regression|Gradient descent|Expectation–maximization algorithm|
Metropolis–Hastings algorithm|Kaplan–Meier estimator|Chi-squared test|Student's t-test|Mann–Whitney U test|
Analysis of variance|Spearman's rank correlation coefficient|Multicollinearity|Overfitting|Bias–variance tradeoff|
Random forest|Singular value decomposition|Eigenvalues and eigenvectors|Poisson distribution|Binomial distribution|
Exponential distribution|Beta distribution|Markov chain|Kernel density estimation|Receiver operating characteristic|F-score|
Akaike information criterion|Stationary process|Entropy (information theory)|Lagrange multiplier|Pearson correlation coefficient|
Bayesian inference|Bayesian network|Causal inference|Survival analysis|Time series|Autoregressive integrated moving average"""
CORE = [t.strip() for t in CORE.replace("\n", "").split("|") if t.strip()]

SKIP_TITLE = re.compile(r"^(List of|Outline of|Index of|Glossary of|Timeline of|Portal:|Template:)", re.I)
MAX_PAGES = 15000


def api(params: dict) -> dict:
    params = {"format": "json", "formatversion": 2, "maxlag": 5, **params}
    data = get(API, params=params, tries=8, pause=2).json()
    time.sleep(1.0)  # Wikipedia asks API clients to make requests one at a time, slowly
    return data


def category_pages(cat: str, depth: int, seen_cats: set[str]) -> set[str]:
    pages: set[str] = set()
    stack = [(f"Category:{cat}", depth)]
    while stack:
        title, d = stack.pop()
        if title in seen_cats:
            continue
        seen_cats.add(title)
        cont: dict = {}
        while True:
            data = api({"action": "query", "list": "categorymembers", "cmtitle": title, "cmlimit": 500,
                        "cmtype": "page|subcat", **cont})
            for m in data.get("query", {}).get("categorymembers", []):
                if m["ns"] == 0:
                    pages.add(m["title"])
                elif m["ns"] == 14 and d > 0:
                    stack.append((m["title"], d - 1))
            if "continue" not in data:
                break
            cont = data["continue"]
    return pages


def fetch_extracts(title_list: list[str], tags: dict[str, str]) -> dict[str, dict]:
    """Fetch the lead section of each title (20 per request)."""
    docs = {}
    for i in range(0, len(title_list), 20):
        batch = title_list[i:i + 20]
        data = api({"action": "query", "prop": "extracts|info", "exintro": 1, "explaintext": 1,
                    "exlimit": 20, "inprop": "url", "redirects": 1, "titles": "|".join(batch)})
        for p in data.get("query", {}).get("pages", []):
            text = clean_text(p.get("extract", ""))
            if len(text) < 200 or "may refer to" in text[:300]:
                continue  # stubs and disambiguation pages
            pid = f"wiki:{p['pageid']}"
            docs[pid] = {
                "id": pid, "type": "concept", "source": "Wikipedia",
                "title": p["title"], "text": text[:6000], "url": p.get("fullurl", ""),
                "date": (p.get("touched") or "")[:10], "tags": [tags.get(p["title"], "core")],
                "score": 0, "meta": {"license": "CC BY-SA 4.0"},
            }
        if i % 1000 == 0:
            print(f"extracts {i}/{len(title_list)}: kept {len(docs)}", flush=True)
    return docs


def main():
    import sys
    if "--core" in sys.argv:  # add/refresh only the core articles, keep everything else
        from common import read_jsonl
        path = RAW / "wikipedia.jsonl"
        docs = {d["id"]: d for d in read_jsonl(path)} if path.exists() else {}
        before = len(docs)
        docs.update(fetch_extracts(CORE, {}))
        write_jsonl(path, docs.values())
        print(f"Core: {len(CORE)} titles, {len(docs) - before} new articles, {len(docs)} total")
        return
    seen_cats: set[str] = set()
    titles: dict[str, str] = {}  # title -> seed category
    for cat, depth in SEEDS.items():
        found = category_pages(cat, depth, seen_cats)
        for t in found:
            if not SKIP_TITLE.match(t):
                titles.setdefault(t, cat)
        print(f"{cat}: {len(found)} pages (unique total {len(titles)})", flush=True)
    title_list = list(titles)[:MAX_PAGES]
    docs = fetch_extracts(title_list + [t for t in CORE if t not in titles], titles)
    n = write_jsonl(RAW / "wikipedia.jsonl", docs.values())
    print(f"Wrote {n} articles")


if __name__ == "__main__":
    main()
