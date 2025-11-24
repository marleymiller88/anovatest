import math
from scipy import stats

def mean_sd_from_counts(counts):
    """
    counts: dict like {1:53, 2:11, 3:47, 4:5, 5:2}
    returns: (mean, sample_sd)
    """
    n = sum(counts.values())

    # weighted mean
    mean = sum(score * c for score, c in counts.items()) / n

    # sample variance (divide by n - 1)
    ss = sum(c * (score - mean) ** 2 for score, c in counts.items())
    var = ss / (n - 1)
    sd = math.sqrt(var)

    return mean, sd

def one_sample_t_from_counts(counts, mu0=3):
    """
    counts: dict of Likert counts
    mu0: neutral midpoint to test against, default 3
    returns: n, mean, sd, t, p
    """
    n = sum(counts.values())
    mean, sd = mean_sd_from_counts(counts)
    se = sd / math.sqrt(n)
    t = (mean - mu0) / se
    p = stats.t.sf(abs(t), df=n - 1) * 2   # two tailed

    return n, mean, sd, t, p

def print_results(label, counts):
    n, mean, sd, t, p = one_sample_t_from_counts(counts, mu0=3)

    print(f"\n{label}")
    print(f"Counts: {counts}")
    print(f"n = {n}")
    print(f"Mean = {mean:.4f}")
    print(f"SD (sample) = {sd:.4f}")
    print(f"t({n-1}) = {t:.3f}")
    print(f"p = {p:.4e}")

if __name__ == "__main__":

    # put your dashboard counts here

    recommendation_counts = {
        1: 53,
        2: 11,
        3: 47,
        4: 5,
        5: 2
    }

    proximity_counts = {
        1: 5,
        2: 15,
        3: 28,
        4: 40,
        5: 30
    }

    ease_counts = {
        1: 6,
        2: 8,
        3: 35,
        4: 53,
        5: 16
    }

    print_results("Recommendation likelihood vs neutral (3)", recommendation_counts)
    print_results("Proximity importance vs neutral (3)", proximity_counts)
    print_results("Rewards program ease of use vs neutral (3)", ease_counts)
