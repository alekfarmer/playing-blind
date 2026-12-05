# AI-GENERATED (Claude): print formatting helpers for results and weights (non-core).
# These only format numbers that are computed elsewhere; no metrics are calculated here.

NAME_WIDTH = 20


def print_header(title):
    print(f"\n=== {title} ===")


def print_summary_row(name, win_mean, win_ci, score_mean, score_ci):
    print(
        f"  {name:<{NAME_WIDTH}} "
        f"win {win_mean:6.1%} ± {win_ci:5.1%}   "
        f"points {score_mean:5.2f} ± {score_ci:.2f}"
    )


def print_seed_row(name, seed_score_means, seed_win_means):
    scores = " ".join(f"{s:5.2f}" for s in seed_score_means)
    wins = " ".join(f"{w:5.1%}" for w in seed_win_means)
    print(f"  {name:<{NAME_WIDTH}} points [{scores}]   win [{wins}]")


def print_comparison_row(name, reference, score_diff, score_ci, win_diff, win_ci):
    label = f"{name} vs {reference}"
    print(
        f"  {label:<{NAME_WIDTH + 12}} "
        f"points {score_diff:+6.2f} ± {score_ci:.2f}   "
        f"win {win_diff:+6.1%} ± {win_ci:.1%}"
    )


def print_weights(names, weights):
    width = max(len(n) for n in names)
    for n, w in zip(names, weights):
        print(f"    {n:<{width}}  {w:+.4f}")


def print_weight_table(variant_name, names, weights_per_seed):
    """One row per feature, one column per seed, plus mean, sd and sign check.

    weights_per_seed: list of weight vectors, one per training seed.
    The sign column is "+" or "-" when every seed agrees, "flips" otherwise.
    """
    print_header(f"Weights across seeds: {variant_name}")
    width = max(len(n) for n in names)
    seed_cols = " ".join(f"{'seed ' + str(i):>8}" for i in range(len(weights_per_seed)))
    print(f"    {'feature':<{width}}  {seed_cols}  {'mean':>8} {'sd':>7}  sign")
    for j, n in enumerate(names):
        values = [w[j] for w in weights_per_seed]
        mean = sum(values) / len(values)
        sd = (
            (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
            if len(values) > 1
            else 0.0
        )
        if all(v > 0 for v in values):
            sign = "+"
        elif all(v < 0 for v in values):
            sign = "-"
        else:
            sign = "flips"
        cols = " ".join(f"{v:+8.4f}" for v in values)
        print(f"    {n:<{width}}  {cols}  {mean:+8.4f} {sd:7.4f}  {sign}")
