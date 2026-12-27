#!/usr/bin/env python3
"""Manuscript figures from the stamped aggregates (read, never recomputed). venv: <runs_root>/venv-fig (matplotlib),
kept apart from the campaign environment so the run manifests' environment hash is untouched.

    python scripts/make_figures.py --results ../results --out ../../P4-draft/figures

fig-seed-ratio.pdf    C2: the seed/patient half-width ratio rho_e with its simultaneous interval, every supported
                      endpoint, four cells (revision 03's PAD x ResNet-18 and revision 05's three); r* marked.
fig-gap-intervals.pdf C1: the type II - type III sensitivity gap (ERM head) per repetition on PAD-UFES-20 — the
                      common analysis's pointwise image-bootstrap interval beside the restricted analysis's
                      simultaneous patient-cluster interval — ImageNet ResNet-18 against MONET descriptors.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CELLS = [("aggregate.json", "verdicts.json", "PAD × ResNet-18"),
         ("r04/pad-monet/aggregate.json", "r04/pad-monet/verdicts.json", "PAD × MONET"),
         ("r04/hiba-resnet/aggregate.json", "r04/hiba-resnet/verdicts.json", "HIBA × ResNet-18"),
         ("r04/hiba-monet/aggregate.json", "r04/hiba-monet/verdicts.json", "HIBA × MONET")]
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); R = Path(a.results); O = Path(a.out); O.mkdir(parents=True, exist_ok=True)

    # --- C2
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.6), sharex=True)
    for ax, (_, vf, title) in zip(axes, CELLS):
        q = json.loads((R / vf).read_text())["H2"]["quantities"]
        eps = sorted(q, key=lambda e: q[e]["seed_patient_ratio"])
        for i, e in enumerate(eps):
            x = q[e]
            ax.plot([x["ci_lo"], x["ci_hi"]], [i, i], color="0.45", lw=1.2)
            ax.plot(x["seed_patient_ratio"], i, "o", color="black", ms=3)
        ax.axvline(0.25, color="tab:red", ls="--", lw=0.9)
        ax.set_yticks(range(len(eps))); ax.set_yticklabels([e.replace("|", " ") for e in eps], fontsize=6.5)
        ax.set_title(title, fontsize=7.5); ax.set_xlim(0, 1.15)
        ax.set_xlabel(r"$\rho_e$")
    fig.supxlabel("seed half-width / patient-bootstrap half-width", fontsize=7.5)
    fig.tight_layout(); fig.savefig(O / "fig-seed-ratio.pdf"); plt.close(fig)

    # --- C1
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, (af, _, title) in zip(axes, CELLS[:2]):
        pr = json.loads((R / af).read_text())["rq3"]["per_rep"]["ERM|III|Se"]
        for i, r in enumerate(pr):
            lo, hi = r["naive_ci"]
            ax.plot([i - 0.12, i - 0.12], [lo, hi], color="tab:orange", lw=1.6)
            ax.plot(i - 0.12, r["tone_gap_naive"], "o", color="tab:orange", ms=3)
            if r["restricted_ci"][0] is not None:
                lo, hi = r["restricted_ci"]
                ax.plot([i + 0.12, i + 0.12], [lo, hi], color="tab:blue", lw=1.6)
                ax.plot(i + 0.12, r["tone_gap_restricted"], "s", color="tab:blue", ms=3)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xticks(range(len(pr))); ax.set_xticklabels([str(r["rep"]) for r in pr], rotation=90, fontsize=6.5)
        ax.set_title(title, fontsize=7.5); ax.set_xlabel("repetition (partition seed)")
    axes[0].set_ylabel("Se(II) − Se(III), ERM head")
    axes[0].plot([], [], color="tab:orange", lw=1.6, label="common: images, pointwise 95%")
    axes[0].plot([], [], color="tab:blue", lw=1.6, label="restricted: patients, simultaneous")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(O / "fig-gap-intervals.pdf"); plt.close(fig)

    # --- revision 06 (stamp-v06): C2 in all six cells; the PAD gap at each cell's family-size level
    C6 = [("pad-resnet", "PAD-UFES-20 × ResNet-18"), ("pad-monet", "PAD-UFES-20 × MONET"),
          ("hiba-resnet", "HIBA × ResNet-18"), ("hiba-monet", "HIBA × MONET"),
          ("midas-resnet", "MRA-MIDAS × ResNet-18"), ("midas-monet", "MRA-MIDAS × MONET")]
    C6 = [(c, t) for c, t in C6 if (R / "r06" / c / "verdicts.json").is_file()]
    if len(C6) == 6:
        fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.8), sharex=True)
        xmax = max(1.15, max(x["ci_hi"] for c, _ in C6 for x in json.loads(
            (R / "r06" / c / "verdicts.json").read_text())["H2"]["quantities"].values()) + 0.05)
        for ax, (c, title) in zip(axes.flat, C6):
            q = json.loads((R / "r06" / c / "verdicts.json").read_text())["H2"]["quantities"]
            eps = sorted(q, key=lambda e: q[e]["seed_patient_ratio"])
            for i, e in enumerate(eps):
                x = q[e]
                ax.plot([x["ci_lo"], x["ci_hi"]], [i, i], color="0.45", lw=1.2)
                ax.plot(x["seed_patient_ratio"], i, "o", color="black", ms=3)
            ax.axvline(0.25, color="tab:red", ls="--", lw=0.9)
            ax.set_yticks(range(len(eps))); ax.set_yticklabels([e.replace("|", " ") for e in eps], fontsize=6.5)
            ax.set_title(title, fontsize=7.5); ax.set_xlim(0, xmax)
        for ax in axes[1]:
            ax.set_xlabel(r"$\rho_e$")
        fig.supxlabel("seed half-width / patient-bootstrap half-width (fresh repetitions 9701–9710)", fontsize=7.5)
        fig.tight_layout(); fig.savefig(O / "fig-r06-seed-ratio.pdf"); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
        for ax, (c, title) in zip(axes, C6[:2]):
            ag = json.loads((R / "r06" / c / "aggregate.json").read_text())
            pr = ag["r06"]["rq3"]["per_rep"]["ERM|III|Se"]
            for i, r in enumerate(pr):
                lo, hi = r["naive_ci"]
                ax.plot([i - 0.12, i - 0.12], [lo, hi], color="tab:orange", lw=1.6)
                ax.plot(i - 0.12, r["tone_gap_naive"], "o", color="tab:orange", ms=3)
                if r["restricted_ci"][0] is not None:
                    lo, hi = r["restricted_ci"]
                    ax.plot([i + 0.12, i + 0.12], [lo, hi], color="tab:blue", lw=1.6)
                    ax.plot(i + 0.12, r["tone_gap_restricted"], "s", color="tab:blue", ms=3)
            ax.axhline(0, color="0.3", lw=0.8)
            ax.set_xticks(range(len(pr))); ax.set_xticklabels([str(r["rep"]) for r in pr], rotation=90, fontsize=6.5)
            ax.set_title(f"{title} ($k_{{\\mathrm{{fam}}}}$ = {ag['r06']['family_size']})", fontsize=7.5)
            ax.set_xlabel("repetition (partition seed)")
        axes[0].set_ylabel("Se(II) − Se(III), ERM head")
        axes[0].plot([], [], color="tab:orange", lw=1.6, label="common: images, pointwise 95%")
        axes[0].plot([], [], color="tab:blue", lw=1.6, label=r"restricted: patients, simultaneous at $1-0.05/k_{\mathrm{fam}}$")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=6.5, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(O / "fig-r06-gap-intervals.pdf"); plt.close(fig)
    print("figures ->", O)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
