"""Benchmark tables for scdllm-lab.  Fixed seeds; ~15 seconds."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scdllm_lab.core import Config, calibration_bins, implied_passes, simulate

N = 300


def row(label, r):
    print(f"{label:<28} passes={r.passes:6.1f} tok/pass={r.tokens_per_pass:5.2f} "
          f"acc={r.accuracy:.3f} forced={r.forced_frac:.3f} "
          f"pred_err={r.predicted_err:.3f} act_err={r.actual_err:.3f}")


print("== 1. Commit threshold tau (semi-continuous, B=16) ==")
for tau in (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.99):
    row(f"tau={tau}", simulate(Config(n_blocks=N, tau=tau)))

print("\n== 2. Policies at default tau=0.9 ==")
for pol in ("semi", "remask", "fixed_k", "all_end", "ar"):
    row(pol, simulate(Config(n_blocks=N), pol))

print("\n== 3. Accuracy-at-passes frontier: semi (tau) vs all_end (steps) ==")
for tau in (0.5, 0.7, 0.85, 0.95):
    row(f"semi tau={tau}", simulate(Config(n_blocks=N, tau=tau)))
for steps in (5, 6, 8, 10, 12):
    row(f"all_end steps={steps}",
        simulate(Config(n_blocks=N, all_end_steps=steps), "all_end"))
for k in (1, 2, 4):
    row(f"fixed_k k={k}", simulate(Config(n_blocks=N, fixed_k=k), "fixed_k"))

print("\n== 4. Block size (passes grow like the hardest position) ==")
for b in (4, 8, 16, 32, 64):
    row(f"B={b}", simulate(Config(n_blocks=N, block=b)))

print("\n== 5. Difficulty heterogeneity vs confidence calibration ==")
for spread in (0.0, 0.4, 0.8, 1.2):
    row(f"spread={spread}", simulate(Config(n_blocks=N, difficulty_spread=spread)))

print("\n== 6. Context: true correlation kappa x prior strength eta ==")
for kappa in (0.0, 2.5, 5.0, 10.0):
    for eta in (0.0, 2.0, 4.0):
        r = simulate(Config(n_blocks=N, context_kappa=kappa, eta=eta))
        print(f"kappa={kappa:<5} eta={eta:<4} passes={r.passes:5.1f} "
              f"acc={r.accuracy:.3f} acc_adj_wrong={r.acc_adj_wrong:.3f} "
              f"acc_adj_clean={r.acc_adj_clean:.3f}")

print("\n== 7. Self-reinforcement lambda (state pulled to own prediction) ==")
for lam in (0.0, 0.15, 0.3, 0.6):
    row(f"lam={lam}", simulate(Config(n_blocks=N, lam=lam)))

print("\n== 8. Noise schedule and refinement rate ==")
for sched in ("const", "decay", "grow"):
    row(f"schedule={sched}", simulate(Config(n_blocks=N, sigma_schedule=sched)))
for alpha in (0.15, 0.25, 0.35, 0.5, 0.7):
    row(f"alpha={alpha}", simulate(Config(n_blocks=N, alpha=alpha)))

print("\n== 9. Revisable commits and decaying tau (variants, not in paper) ==")
for tau in (0.5, 0.7, 0.9):
    row(f"revise tau={tau}", simulate(Config(n_blocks=N, tau=tau, revise=True)))
for td in (0.0, 0.01, 0.03, 0.06):
    row(f"tau=0.95 decay={td}",
        simulate(Config(n_blocks=N, tau=0.95, tau_decay=td)))
for order in ("conf", "ltr", "random"):
    row(f"order={order}", simulate(Config(n_blocks=N, order=order)))

print("\n== 10. Calibration bins + throughput arithmetic ==")
r = simulate(Config(n_blocks=600))
for lo, hi, cnt, conf, acc in calibration_bins(r):
    print(f"conf [{lo:.2f},{hi:.2f}) n={cnt:<6} mean_conf={conf:.3f} acc={acc:.3f}")
for gain in (1.14, 1.27):
    print(f"throughput gain {gain}x at B=16 -> implied passes/block "
          f"{implied_passes(16, gain):.1f} if a block pass cost one AR pass")
print(f"1.1B tokens x 41 = {1.1 * 41:.1f}B (ELF budget implied by the paper)")
for q in (0.4, 0.55, 0.7, 0.85, 1.0):
    row(f"remask_q={q}", simulate(Config(n_blocks=N, remask_q=q), "remask"))
