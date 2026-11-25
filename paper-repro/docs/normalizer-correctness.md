# The observation normaliser: which implementation is correct, and by how much

Chris asked for this before deciding whether the re-implementation copies the reference's
observation normaliser or keeps ours. The decision only holds if the correctness claim behind
it holds, so this document derives it and then measures it. The executable form is
`tests/test_normalizer_chan.py`, four tests, no GPU, about a tenth of a second.

**The claim.** Our normaliser computes the exact population variance of everything it has
seen, to floating-point round-off. The reference's underestimates it, always, by a factor that
falls out of two lines of algebra. This is not a judgement call about style.

## What both implementations are trying to do

Both keep a running mean and variance over observations so the networks see inputs on a stable
scale, and both update those statistics one batch at a time. Combining the statistics of two
groups without revisiting the data is Chan's parallel algorithm. Write group A for everything
seen so far, count `n_a` and mean `mu_a`, and group B for the incoming batch, count `n_b` and
mean `mu_b`. With `N = n_a + n_b` and `M2` the sum of squared deviations:

    delta  = mu_b - mu_a
    M2_new = M2_a + M2_b + delta^2 * n_a * n_b / N

The cross term is what stops the combined variance from ignoring the distance between the two
group means. `delta` is a difference of the two **group** means, so it has to be read before
either of them moves.

## Where the two implementations part

Ours, `trudi/normalizer.py:33-39`:

    delta    = batch_mean - self.mean          # the running mean, before it moves
    new_mean = self.mean + delta * (batch_count / total)
    m2       = m_a + m_b + delta.square() * self.count * batch_count / total
    self.mean.copy_(new_mean)                  # the mean moves after m2 is formed

The reference, `vendor/trudi-b564c531/src/torchrl/reppo_util.py:452-462`:

    delta = batch_mean - self._mean
    self._mean += (batch_size / new_count) * delta      # the mean moves first
    ...
    delta2 = batch_mean - self._mean                    # so this reads the NEW mean
    M2 = m_a + m_b + (delta2**2) * (self.count * batch_size / new_count)

The comment above those lines cites the Wikipedia parallel algorithm by name. The code does not
implement it. That is worth stating plainly: this is not a variant with a different convention,
it is the cited formula with one term read at the wrong moment.

## The size of the error, derived

Substitute the updated mean into `delta2`:

    mu_new = mu_a + (n_b / N) * delta
    delta2 = mu_b - mu_new = delta - (n_b / N) * delta = delta * (n_a / N)

So the reference's cross term is the correct one multiplied by `(n_a / N)^2`:

    reference_term = delta^2 * (n_a/N)^2 * n_a * n_b / N = correct_term * (n_a / N)^2

`(n_a / N)^2` is strictly less than one for every batch of non-zero size. The reference
therefore adds too little to `M2` on every update, and it can never add too much. Because `M2`
accumulates, each shortfall stays in the estimate permanently. The factor approaches one as the
history grows, so the per-update shortfall shrinks, but the total deficit does not shrink; it
plateaus.

The shortfall is proportional to `delta^2`, so it is zero only when the batch mean equals the
running mean. During training the observation distribution moves as the policy changes, which
is exactly the regime where `delta` stays away from zero.

## The size of the error, measured

Both rules run over the same stream of 200 batches of 1024 samples, drawn from a unit Gaussian
whose mean drifts by a fixed amount per batch. "Exact" is the population variance of the
concatenated stream.

| stream | exact variance | ours | reference |
|---|---|---|---|
| stationary | 1.002723 | error 2e-14 % | -0.004 % |
| mean drifts 0.02 per batch | 2.331404 | error 2e-14 % | -0.850 % |
| mean drifts 0.2 per batch | 134.297517 | error 1e-13 % | -1.474 % |

The bias accumulates rather than washing out. On the drifting stream the reference's error after
5 updates is -0.18 %, after 50 it is -0.45 %, after 200 it is -0.85 %.

Because the normaliser divides by `sqrt(var + eps)`, an underestimated variance makes the
normalised observations slightly **larger** than intended. At -0.85 % on the variance the
networks see inputs scaled up by a factor of 1.0043.

## What this does and does not explain

It does not explain the campaign. A 0.4 % change in input scale is not a candidate cause of a
10 % gap in return, and nothing here should be written up as if it were. The reason to care is
narrower and still real: the re-implementation has to choose one of these rules, and choosing
the wrong one for a stated reason is worse than choosing either one for a good one.

## The decision

Keep ours, on both paths. Recorded in `.agent/decisions.md`, 2026-08-29, Chris's call. The flag
still exists so a reference-parity rerun can switch, and the register entry says which way it
defaults and why, which is the no-silent-fixes rule.

The justification rests on the first test above: ours does not merely look right, it reproduces
the variance you would get by holding every observation in memory and computing it in one pass,
to twelve significant figures. If that test ever fails, this decision is the first thing to
revisit.

## Re-checking it

    cd paper-repro && uv run python -m unittest tests.test_normalizer_chan -v
