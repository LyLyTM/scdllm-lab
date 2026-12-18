"""Toy simulation of semi-continuous diffusion language models (SC-dLLM).

Inspired by "Into the Continuum: Efficient Semi-Continuous Diffusion
LLMs" (arXiv:2612.16310): each block starts from discrete MASKs,
unresolved positions are refined through stochastic continuous states
that are retained and revised across denoising steps, and a position
commits to a discrete token once the predictor is confident enough.
Committed tokens then serve as context for the rest of the block.

This is a mechanism toy, not a language model.  A block has ``B``
positions over a vocabulary of ``V`` unit embeddings in R^d.  Position
``i`` has a true token ``y_i`` and a difficulty scale ``s_i``
(log-normal): easy positions carry a strong signal ``s_i * E[y_i]``,
hard ones a weak signal that noise and neighbours can overwhelm.

Continuous state ``x_i`` starts at 0 (MASK) and is refined by

    x <- x + alpha * (target_i - x) + sigma_t * eps,
    target_i = (1 - lam) * s_i * E[y_i] + lam * E[argmax prediction]

``lam`` is self-reinforcement: the state is pulled toward whatever the
predictor currently believes (endpoint reconstruction feeding back
into the state).  The predictor is the Bayes posterior for the state
noise: scores ``beta_t * E @ x_i + eta * E @ context_i`` with
``beta_t = maturity_t * sbar / v_t`` (see ``state_moments``) and
``context_i`` the summed embeddings of already-committed neighbours
(left/right, plus a correct prefix token before the block), acting
as a prior that favours tokens similar to committed neighbours.
Confidence is the softmax probability of the top token; positions
commit when it exceeds ``tau``.

Policies compared:

- ``semi``    : SC-dLLM style -- retain and revise ``x``, commit by tau.
- ``remask``  : discrete-diffusion style -- no retained state, so
                per-position prediction quality is fixed (``remask_q``)
                and only improves as neighbours commit; each step is
                an independent fresh draw.
- ``fixed_k`` : retain ``x`` but commit the ``k`` most confident
                positions every step regardless of tau.
- ``all_end`` : retain ``x`` for a fixed number of steps, commit all
                at once (no intermediate discrete context).
- ``ar``      : left-to-right, one token per forward pass, full left
                context, mature signal.

Commit eligibility can also be restricted: ``order="conf"`` (any
position), ``"ltr"`` (only the leftmost unresolved position may
commit), ``"random"`` (a random unresolved position per step is the
only one eligible, still gated by tau).

Metrics: forward passes per block, tokens per pass, token accuracy,
forced commits at the step cap, confidence calibration at commit
time, and accuracy of positions adjacent to a wrongly committed
neighbour (context poisoning).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    block: int = 16
    vocab: int = 64
    dim: int = 16
    n_blocks: int = 400
    alpha: float = 0.35          # refinement rate toward target
    sigma: float = 0.30          # state noise at step 0
    sigma_schedule: str = "decay"  # const | decay | grow
    tau: float = 0.9             # commit confidence threshold
    eta: float = 2.0             # committed-neighbour context prior strength
    lam: float = 0.0             # self-reinforcement weight
    difficulty_spread: float = 0.4  # log-normal sigma of s_i
    difficulty_mean: float = 1.3
    sigma_ar: float = 0.22       # AR predictor state noise
    remask_q: float = 0.7        # discrete-remask fixed signal maturity
    context_kappa: float = 5.0   # true-token similarity to previous token
    max_steps: int = 64
    fixed_k: int = 2
    all_end_steps: int = 8
    order: str = "conf"          # conf | ltr | random
    revise: bool = False         # committed tokens may switch if a
                                 # different token later exceeds tau
    tau_decay: float = 0.0       # per-step tau reduction (floor 0.5)
    seed: int = 0


@dataclass
class Result:
    policy: str
    passes: float                # mean forward passes per block
    tokens_per_pass: float
    accuracy: float
    forced_frac: float           # fraction committed only at the cap
    mean_commit_conf: float
    predicted_err: float         # mean 1 - conf at commit (calibration)
    actual_err: float
    acc_adj_wrong: float = float("nan")   # acc next to a wrong commit
    acc_adj_clean: float = float("nan")
    commit_step: np.ndarray = field(default=None, repr=False)
    correct: np.ndarray = field(default=None, repr=False)
    commit_conf: np.ndarray = field(default=None, repr=False)


def make_embeddings(vocab: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    e = rng.standard_normal((vocab, dim))
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def sigma_at(cfg: Config, t: int) -> float:
    if cfg.sigma_schedule == "const":
        return cfg.sigma
    if cfg.sigma_schedule == "decay":
        return cfg.sigma * (0.90 ** t)
    if cfg.sigma_schedule == "grow":
        return cfg.sigma * (1.10 ** t)
    raise ValueError(cfg.sigma_schedule)


def state_moments(cfg: Config, t: int):
    """(maturity, per-dim state variance) after t+1 refinement steps.

    x starts at 0; each step contracts toward the signal by alpha and
    adds sigma_t noise, so E[x] = maturity * signal and the variance
    follows v <- (1-alpha)^2 v + sigma_t^2.  The Bayes predictor for a
    uniform token prior then scores E_v . x with weight
    beta_t = maturity * sbar / v_t, which makes confidence calibrated
    by construction when eta = lam = 0 and s_i = sbar."""
    maturity = 1.0 - (1.0 - cfg.alpha) ** (t + 1)
    v = 0.0
    for k in range(t + 1):
        v = (1.0 - cfg.alpha) ** 2 * v + sigma_at(cfg, k) ** 2
    return maturity, v


def beta_at(cfg: Config, t: int) -> float:
    maturity, v = state_moments(cfg, t)
    return maturity * cfg.difficulty_mean / max(v, 1e-12)


def _setup(cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    emb = make_embeddings(cfg.vocab, cfg.dim, rng)
    # True tokens form a Markov chain favouring tokens whose embedding
    # is similar to the previous token, so committed neighbours carry
    # real information (and wrong commits really poison).
    prefix = rng.integers(0, cfg.vocab, size=cfg.n_blocks)
    y = np.empty((cfg.n_blocks, cfg.block), dtype=int)
    prev = prefix
    for i in range(cfg.block):
        logits = cfg.context_kappa * (emb @ emb[prev].T).T
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        cdf = np.cumsum(probs, axis=1)
        y[:, i] = (rng.random(cfg.n_blocks)[:, None] > cdf).sum(axis=1)
        prev = y[:, i]
    s = cfg.difficulty_mean * np.exp(
        cfg.difficulty_spread * rng.standard_normal((cfg.n_blocks, cfg.block))
        - 0.5 * cfg.difficulty_spread ** 2
    )
    return rng, emb, y, prefix, s


def _context(emb, committed_tok, committed, prefix):
    """Sum of committed neighbour embeddings; prefix is the left
    neighbour of position 0 and always committed/correct."""
    n, b = committed.shape
    ctx = np.zeros((n, b, emb.shape[1]))
    tok_emb = emb[np.maximum(committed_tok, 0)] * committed[:, :, None]
    ctx[:, 0] += emb[prefix]
    ctx[:, 1:] += tok_emb[:, :-1]
    ctx[:, :-1] += tok_emb[:, 1:]
    return ctx


def _predict(emb, state, ctx, beta, eta):
    scores = beta * np.einsum("nbd,vd->nbv", state, emb) \
        + eta * np.einsum("nbd,vd->nbv", ctx, emb)
    scores = scores - scores.max(axis=2, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=2, keepdims=True)
    return p.argmax(axis=2), p.max(axis=2)


def simulate(cfg: Config, policy: str = "semi") -> Result:
    if policy not in ("semi", "remask", "fixed_k", "all_end", "ar"):
        raise ValueError(policy)
    rng, emb, y, prefix, s = _setup(cfg)
    n, b = y.shape
    signal = s[:, :, None] * emb[y]                     # (n, b, d)

    committed = np.zeros((n, b), dtype=bool)
    committed_tok = np.full((n, b), -1)
    commit_step = np.full((n, b), -1)
    commit_conf = np.zeros((n, b))
    forced = np.zeros((n, b), dtype=bool)
    x = np.zeros((n, b, cfg.dim))
    passes = np.zeros(n)

    if policy == "ar":
        for i in range(b):
            ctx = _context(emb, committed_tok, committed, prefix)
            state = signal + cfg.sigma_ar * rng.standard_normal(signal.shape)
            pred, conf = _predict(emb, state, ctx,
                                  cfg.difficulty_mean / cfg.sigma_ar ** 2, cfg.eta)
            committed_tok[:, i] = pred[:, i]
            commit_conf[:, i] = conf[:, i]
            commit_step[:, i] = i
            committed[:, i] = True
        passes[:] = b
    else:
        step_cap = cfg.all_end_steps if policy == "all_end" else cfg.max_steps
        for t in range(step_cap):
            active = ~committed.all(axis=1)
            if not active.any():
                break
            passes += active
            ctx = _context(emb, committed_tok, committed, prefix)
            maturity, var = state_moments(cfg, t)
            beta = maturity * cfg.difficulty_mean / max(var, 1e-12)
            if policy == "remask":
                # Discrete diffusion: no retained per-position state,
                # so prediction quality does not mature with t -- it
                # only improves as neighbours commit (eta context).
                # Each step is a fresh draw at fixed maturity remask_q.
                state = cfg.remask_q * signal \
                    + cfg.sigma_ar * rng.standard_normal(signal.shape)
                beta_r = cfg.remask_q * cfg.difficulty_mean / cfg.sigma_ar ** 2
                pred, conf = _predict(emb, state, ctx, beta_r, cfg.eta)
            else:
                pred, _ = _predict(emb, x, ctx, beta, cfg.eta)
                if cfg.lam > 0:
                    target = (1 - cfg.lam) * signal + cfg.lam * emb[pred]
                else:
                    target = signal
                x = x + cfg.alpha * (target - x) \
                    + sigma_at(cfg, t) * rng.standard_normal(x.shape)
                # Predictor for the commit decision sees the refined state.
                pred, conf = _predict(emb, x, ctx, beta, cfg.eta)

            unresolved = ~committed
            if policy == "all_end":
                ready = unresolved & (t == step_cap - 1)
            elif policy == "fixed_k":
                ready = np.zeros_like(committed)
                conf_masked = np.where(unresolved, conf, -1.0)
                kth = np.partition(conf_masked, -cfg.fixed_k, axis=1)[:, -cfg.fixed_k]
                ready = unresolved & (conf >= kth[:, None])
                # Ties can over-commit; trim to exactly k per block by rank.
                rank = np.argsort(np.argsort(-conf_masked, axis=1), axis=1)
                ready = unresolved & (rank < cfg.fixed_k)
            else:
                ready = unresolved & (conf >= max(0.5, cfg.tau - cfg.tau_decay * t))
                if cfg.order == "ltr":
                    first = np.argmax(unresolved, axis=1)
                    elig = np.zeros_like(committed)
                    elig[np.arange(n), first] = True
                    ready &= elig
                elif cfg.order == "random":
                    elig = np.zeros_like(committed)
                    score = np.where(unresolved, rng.random((n, b)), -1.0)
                    elig[np.arange(n), np.argmax(score, axis=1)] = True
                    ready &= elig
                elif cfg.order != "conf":
                    raise ValueError(cfg.order)

            if t == step_cap - 1 and policy != "all_end":
                forced |= unresolved & ~ready
                ready = unresolved.copy()
            if cfg.revise and policy == "semi":
                switch = committed & (pred != committed_tok) & (conf >= cfg.tau)
                committed_tok = np.where(switch, pred, committed_tok)
                commit_conf = np.where(switch, conf, commit_conf)
            committed_tok = np.where(ready, pred, committed_tok)
            commit_conf = np.where(ready, conf, commit_conf)
            commit_step = np.where(ready, t, commit_step)
            committed |= ready

    correct = committed_tok == y
    # Context poisoning: accuracy by whether a neighbour committed wrong
    # strictly before this position committed.
    wrong = committed & ~correct
    adj_wrong = np.zeros((n, b), dtype=bool)
    adj_wrong[:, 1:] |= wrong[:, :-1] & (commit_step[:, :-1] < commit_step[:, 1:])
    adj_wrong[:, :-1] |= wrong[:, 1:] & (commit_step[:, 1:] < commit_step[:, :-1])
    has_adj = np.zeros((n, b), dtype=bool)
    has_adj[:, 1:] = True
    has_adj[:, :-1] = True

    def _acc(mask):
        return float(correct[mask].mean()) if mask.any() else float("nan")

    return Result(
        policy=policy,
        passes=float(passes.mean()),
        tokens_per_pass=float(b / passes.mean()),
        accuracy=float(correct.mean()),
        forced_frac=float(forced.mean()),
        mean_commit_conf=float(commit_conf.mean()),
        predicted_err=float((1.0 - commit_conf).mean()),
        actual_err=float(1.0 - correct.mean()),
        acc_adj_wrong=_acc(adj_wrong),
        acc_adj_clean=_acc(has_adj & ~adj_wrong),
        commit_step=commit_step,
        correct=correct,
        commit_conf=commit_conf,
    )


def calibration_bins(res: Result, edges=(0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01)):
    """(lo, hi, count, mean conf, empirical accuracy) per confidence bin."""
    conf = res.commit_conf.ravel()
    corr = res.correct.ravel()
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            out.append((lo, hi, int(m.sum()), float(conf[m].mean()),
                        float(corr[m].mean())))
    return out


def implied_passes(block: int, throughput_gain: float) -> float:
    """Passes per block implied by a throughput gain over AR if a block
    forward pass cost the same as a single-token AR pass.  Pure
    arithmetic; real per-pass costs differ."""
    return block / throughput_gain
