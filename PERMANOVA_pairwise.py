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
