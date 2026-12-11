import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    df = pd.read_csv("results/corruption_detection.csv")
    summary = json.load(open("results/summary.json"))

    # 1. Detection curves by severity
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for bug, g in df[df.bug != "schema_rename"].groupby("bug"):
        ax.plot(g.severity * 100, g.block_rate * 100, marker="o", label=bug)
    ax.set_xscale("log"); ax.set_xlabel("Corrupted share of canary rows (%)")
    ax.set_ylabel("BLOCK rate (%)"); ax.set_ylim(-3, 103)
    ax.set_title("Data Canary detection rate by bug type and severity\n"
                 "(10k-row canary slice, 20 reps per cell, real Citi Bike data)")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("results/detection_curves.png", dpi=150)

    # 2. Benign scenarios
    benign = summary["benign"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(benign)
    ax.barh(names, [benign[n]["pass_rate"] * 100 for n in names], color="#2e7d32", label="PASS")
    ax.barh(names, [benign[n]["warn_rate"] * 100 for n in names],
            left=[benign[n]["pass_rate"] * 100 for n in names], color="#f9a825", label="WARN")
    ax.barh(names, [benign[n]["block_rate"] * 100 for n in names],
            left=[(benign[n]["pass_rate"] + benign[n]["warn_rate"]) * 100 for n in names],
            color="#c62828", label="BLOCK")
    ax.set_xlabel("% of runs"); ax.set_title("Benign changes: gate verdicts (50 reps each)")
    ax.legend(); fig.tight_layout(); fig.savefig("results/benign_verdicts.png", dpi=150)

    # 3. SPRT sample savings
    sprt = {k: v for k, v in summary["sprt"].items() if isinstance(v, dict)}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = list(sprt)
    ax.bar(labels, [sprt[k]["asn_mean"] for k in labels], color="#1565c0", label="SPRT average samples")
    ax.axhline(summary["sprt"]["fixed_horizon_n"], color="#c62828", ls="--",
               label=f"Fixed-horizon n = {summary['sprt']['fixed_horizon_n']}")
    ax.set_ylabel("Samples to decision")
    ax.set_title("SPRT vs fixed-horizon test (defect rate 1% vs 2%, alpha=beta=5%)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.legend(); fig.tight_layout(); fig.savefig("results/sprt_asn.png", dpi=150)
    print("charts written")


if __name__ == "__main__":
    main()
