"""Corpus BLEU-1..4 against all reference captions per image, with bootstrap intervals over images."""
import math
import random
from collections import Counter

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

from visionscribe.vocab import tokenize

_WEIGHTS = {
    "bleu1": (1, 0, 0, 0),
    "bleu2": (0.5, 0.5, 0, 0),
    "bleu3": (1 / 3, 1 / 3, 1 / 3, 0),
    "bleu4": (0.25, 0.25, 0.25, 0.25),
}


def bleu_scores(references: list[list[str]], hypotheses: list[str]) -> dict[str, float]:
    refs = [[tokenize(r) for r in rs] for rs in references]
    hyps = [tokenize(h) for h in hypotheses]
    smooth = SmoothingFunction().method1
    return {k: round(corpus_bleu(refs, hyps, weights=w, smoothing_function=smooth), 4)
            for k, w in _WEIGHTS.items()}


def image_stats(references: list[str], hypothesis: str) -> list[int]:
    """What one image adds to corpus BLEU-4: matches and totals for 1- to 4-grams, then both lengths.

    Corpus BLEU is a ratio of sums, not a mean of per-image scores, so resampling images means
    resampling these counts and recomputing the ratio.
    """
    hyp, refs = tokenize(hypothesis), [tokenize(r) for r in references]
    matches, totals = [], []
    for n in range(1, 5):
        def grams(t, n=n):
            return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
        best = Counter()
        for r in refs:
            best |= grams(r)
        got = grams(hyp)
        matches.append(sum((got & best).values()))
        totals.append(max(len(hyp) - n + 1, 0))
    ref_len = min((abs(len(r) - len(hyp)), len(r)) for r in refs)[1]
    return matches + totals + [len(hyp), ref_len]


def bleu4_from(stats) -> float:
    s = [sum(col) for col in zip(*stats)]
    if min(s[:4]) == 0:
        return 0.0
    precision = math.exp(sum(math.log(s[i] / s[4 + i]) for i in range(4)) / 4)
    return precision * (1.0 if s[8] > s[9] else math.exp(1 - s[9] / s[8]))


def bootstrap_bleu4(stats, other=None, n=1000, seed=0) -> list[float]:
    """95% interval for BLEU-4 over resampled images; with `other`, for the paired difference stats - other."""
    rng, idx, vals = random.Random(seed), range(len(stats)), []
    for _ in range(n):
        pick = rng.choices(idx, k=len(stats))
        v = bleu4_from([stats[i] for i in pick])
        vals.append(v - bleu4_from([other[i] for i in pick]) if other else v)
    vals.sort()
    return [round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)]
