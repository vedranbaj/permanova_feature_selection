from itertools import combinations
import numpy as np

def permanova_pair_data(X, y, permutations, seed):
    """Precompute per-feature sums of squares using shared label permutations."""
    # Ensure enough permutations exist to calculate a standard deviation later.
    if permutations < 2:
        raise ValueError("At least two permutations are required.")

    def between_group_ss(values, first, overall_mean):
        # Split samples into the two groups using boolean mask.
        group_a = values[first]
        group_b = values[~first]
        # Compute means per feature for each group.
        mean_a = group_a.mean(axis=0)
        mean_b = group_b.mean(axis=0)
        # Between-group sum of squares: 
        # SS_B = n_a * (mean_a - mean)^2 + n_b * (mean_b - mean)^2
        return (
            len(group_a) * (mean_a - overall_mean) ** 2
            + len(group_b) * (mean_b - overall_mean) ** 2
        )

    # Random number generator for reproducible label shuffling.
    rng = np.random.default_rng(seed)
    pair_data = []

    # Loop through each unique pair of classes.
    for a, b in combinations(np.unique(y), 2):
        # Filter the dataset to samples belonging to the two classes.
        mask = (y == a) | (y == b)
        values = X[mask]
        overall_mean = values.mean(axis=0)
        first = y[mask] == a  # True for class a, False for class b.

        # Compute between-group SS (SS_B) and total SS (SS_T = sum((x_i - mean)^2))
        between = between_group_ss(values, first, overall_mean)
        total = ((values - overall_mean) ** 2).sum(axis=0)

        # Repeat the SS_B calculation with shuffled class labels.
        shuffled = np.array([
            between_group_ss(values, rng.permutation(first), overall_mean)
            for _ in range(permutations)
        ])

        # Store computed arrays and degrees of freedom (df = N - 2).
        pair_data.append({
            "between": between, "total": total, "shuffled": shuffled,
            "degrees": len(values) - 2,
        })
    return pair_data


def permanova_z(between, total, shuffled, degrees):
    """Use permutation-standardized Euclidean pseudo-F as a ranking score."""
    # Pseudo-F calculation F = df * SS_B / (SS_T - SS_B)
    # Clamping denominator to avoid division by zero.
    observed_f = degrees * between / np.maximum(total - between, 1e-12)
    shuffled_f = degrees * shuffled / np.maximum(total - shuffled, 1e-12)

    # Z-score calculation z = (F_obs - mean(F_shuffled)) / std(F_shuffled)
    return (observed_f - shuffled_f.mean(axis=0)) / np.maximum(
        shuffled_f.std(axis=0, ddof=1), 1e-12,
    )


def permanova_forward_ranking(X, count, *, pair_data=None):
    """Add the feature that maximizes the weakest class-pair score at each step."""
    # Check if pair_data is provided.
    if pair_data is None:
        print("Pair data is not provided.")
        return None

    # Track running [SS_B, SS_T, SS_B_shuffled] totals for each class pair.
    n_permutations = pair_data[0]["shuffled"].shape[0]
    totals = [[0.0, 0.0, np.zeros(n_permutations)] for _ in pair_data]

    selected = []
    # Exclude constant features (range == 0) since they cannot separate classes.
    eligible = np.ptp(X, axis=0) > 0
    count = min(count, int(eligible.sum()))
    if count < 1:
        raise ValueError("No nonconstant training features are available.")

    # Loop to select features one at a time.
    for _ in range(count):
        # Start at +inf to get the minimum z-score in all pairs.
        score = np.full(X.shape[1], np.inf)

        for pair, (sum_between, sum_total, sum_shuffled) in zip(pair_data, totals):
            # Add each candidate feature's SS to the already-selected subset's SS.
            between = pair["between"] + sum_between
            total = pair["total"] + sum_total
            shuffled = pair["shuffled"] + sum_shuffled[:, None]

            # Keep the weakest (minimum) class-pair z-score for each candidate feature.
            z = permanova_z(between, total, shuffled, pair["degrees"])
            score = np.minimum(score, z)

        # Ignore constant and already selected features, then pick the best candidate.
        score[~eligible] = -np.inf
        score[selected] = -np.inf
        best = int(np.argmax(score))
        selected.append(best)

        # Update running totals with the chosen feature's sums of squares.
        for pair, sums in zip(pair_data, totals):
            sums[0] += pair["between"][best]
            sums[1] += pair["total"][best]
            sums[2] += pair["shuffled"][:, best]

    return np.asarray(selected)