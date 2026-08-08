"""Exact-length bucketing for HealthGym on variable-length cohorts.

HealthGym's architecture is already length-agnostic: MyLSTM loops over
range(x0.shape[1]), the discriminator reduces a sequence to the final hidden
states of its forward and reverse passes, and generate_data takes seq_len as
an argument. The only fixed-length component is Execute_C003, whose blind
reshape(n_seq, cur_len, feats) works on the ART cohort solely because every
patient there has exactly 60 timesteps (DEVIATION D1).

So the training loop `for Cur_Len in sorted(lengths)` is preserved exactly;
only the length set changes, from their hardcoded prefix curriculum
[10, 20, 30, 40, 50, 60] to the visit counts the ALS cohort exhibits
(DEVIATION D2). No padding, no truncation, no masking.

DEVIATION D20 restores HealthGym's prefix curriculum as a second, selectable
loader (`make_curriculum_loaders`), because exact-length bucketing turns out to
starve the critic. HealthGym V1 is a WGAN-GP: `Execute_D004._critic_train_iteration`
estimates both the Wasserstein distance and the gradient penalty from
`data_real.shape[0]` samples, five times per bucket visit. Measured on this
cohort, exact-length bucketing yields 29 buckets and 30 batches per epoch with
median batch 15.5, minimum 1, and 19 of the 30 batches under 32 patients --
so most critic updates estimate a distributional distance from single digits of
patients. The prefix curriculum (1, 2, 4, 8, 16, 20) yields 18 batches with
median 256, minimum 10 and exactly 1 batch under 32, at higher per-epoch
exposure besides: 10,726 visit-rows against 7,265. Both loaders are kept, and
`make_length_bucket_loaders` is untouched, so the exact-length run (Run A)
stays reproducible.

The curriculum is dyadic rather than HealthGym's evenly-spaced
[10, 20, 30, 40, 50, 60] because the ALS length distribution is geometric where
ART's is a point mass at 60: 336 of 1,370 patients have a single visit and only
19 have 22 or more. Even spacing reproduces the pathology it is meant to fix --
[10, 20, 30, 40, 50, 60] on this cohort qualifies 216, 32 and 2 patients at its
first three lengths and nobody at all at the last three, so it is refused by the
empty-bucket guard below rather than being trained on. Doubling tracks the
survival function, which is what keeps every bucket large.

D20, continued: `batches_per_bucket` and the length-balance regression
--------------------------------------------------------------------
Fixing critic starvation introduced a second defect, in the *weight* each
curriculum length carries. Bucket L holds N(>=L) patients and, at drop_last=False,
yields ceil(N(>=L) / batch_size) batches. N(>=L) is a survival function on a
geometric-ish length distribution, so it decays fast and the batch counts decay
with it: the (1, 2, 4, 8, 16, 20) curriculum gives [6, 5, 3, 2, 1, 1], i.e. 11 of
the 18 gradient steps in an epoch (61%) are taken on sequences of length <= 2.
Under exact-length bucketing that figure is 10%. Every step is one generator
update and five critic updates, so the loss the generator minimises is, in
expectation, dominated by what one- and two-visit patients look like.

Measured on this cohort, Run C (curriculum, unbalanced) against Run A
(exact-length): the static marginals and the categoricals improved -- Weight KS
0.396 -> 0.321, dispersion 2.7x -> 1.6x, mean TVD 0.210 -> 0.167 -- while the
longitudinal signal regressed, ALSFRS-R slope falling from 59% to 36% of real
and the total-score drop from 41% to 28%. That split is what a length-weighting
defect looks like: statics are visible at every length and are learned from the
short buckets that dominate the step count, progression is only visible in the
long buckets that almost never take a step.

HealthGym's own curriculum does not have this defect, and not by accident: their
ART cohort holds 300 patients at every one of [10, 20, 30, 40, 50, 60], and at
batch_size=256 with drop_last=True each length yields exactly ONE batch per
epoch. Equal weight per curriculum length is a property their design has by
construction, and it is invisible in their code because their length
distribution makes it free. `batches_per_bucket=k` reproduces that property here
-- k batches per length per epoch, every length, whatever N(>=L) is. Neither it
nor the proportional schedule is "the faithful" one; the temperature section
below says why. What the balanced schedule necessarily gives up is per-epoch
coverage: a batch of 256 out of the 1,370 patients qualifying at L=1 sees 19% of
that bucket per epoch, so the sampler draws without replacement across epochs
(below) and the bucket is covered every ceil(N / batch_size) epochs instead of
every epoch.

Default is None, which is the proportional schedule above, unchanged: Run C
stays reproducible for the same reason Run A does.

D20, continued: sqrt weighting, and why a weighting has to be chosen at all
--------------------------------------------------------------------------
Proportional and uniform are the two ends of one knob, and on this cohort they
trade the same two quantities against each other in opposite directions
(200 epochs, batch_size=256; Run C on (1, 2, 4, 8, 16, 20), Run E on the twelve
lengths of BALANCED_CURRICULUM):

    arm     weighting                       steps at L>=8   ALSFRS-R slope   Weight dispersion
    Run C   proportional (None)             22% (4 of 18)   36% of real      1.6x (over)
    Run E   uniform (batches_per_bucket=1)  58% (7 of 12)   79% of real      0.6x (under)

Ideal is a slope at 100% of real and a dispersion of 1.0x, so neither end is the
answer and the schedules worth measuring are between them.
`sqrt_weighted_batches` places one there: batches per bucket proportional to
sqrt(N(>=L)), the temperature-0.5 compromise between drawing in proportion to a
bucket's size and drawing from every bucket equally.

None of the three is "the faithful" schedule, and it is worth being exact about
why. Every ART patient contributes to all six of HealthGym's lengths, so N(>=L)
is 300 flat; at batch_size=256 with drop_last=True each length yields exactly one
batch per epoch under ANY of the three rules. Proportional, uniform and sqrt
COINCIDE on their cohort. The choice does not exist there, their code takes no
position on it, and nothing in it can be read as taking one. It exists here only
because ALS visit counts vary, which turns N(>=L) from a constant into a decaying
survival function. Whichever schedule we run is our decision and is reported as
ours.

What the balanced sampler can actually express
----------------------------------------------
`BalancedBatchSampler` draws k batches of min(batch_size, N) per epoch WITHOUT
replacement inside the epoch, so a bucket can supply at most
floor(N / min(batch_size, N)) batches -- at batch_size=256 that is floor(N/256),
or a single batch whenever N < 256. On this cohort that capacity, not the
weighting rule, is what binds:

     L      N(>=L)    sqrt target   capacity   realised
     1        1370         4            5          4
     2        1034         3            4          3
     3         865         3            3          3
     4         726         3            2          2   <- capped
     6         492         2            1          1   <- capped
     8         322         2            1          1   <- capped
    10         216         2            1          1   <- capped
    12..20  148..32        1            1          1

The uncapped sqrt target [4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1] totals 24 batches
and puts 9 of them (37.5%) at L >= 8, but four of its twelve buckets cannot be
drawn at all: three batches of 256 need 768 distinct patients and bucket 4 holds
726; two need 512 and buckets 6 and 8 hold 492 and 322; bucket 10 holds 216, so
its one batch already IS the whole bucket and a second has nobody left to draw.
Passing the uncapped counts raises rather than trains -- shrinking a batch to
make it fit is precisely the silent degradation the guard exists to refuse, and
it would also change the critic's batch size, which is the one thing the three
arms are supposed to hold constant. Capped at capacity the schedule is
[4, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1]: 20 steps per epoch, 7 of them (35.0%) at
L >= 8, on batch sizes [256 x 6, 216, 148, 107, 73, 51, 32] -- identical to
Run E's, and none under 32.

"Between the endpoints" is an aggregate statement, not a per-length one
----------------------------------------------------------------------
Capped, every length satisfies 1 <= k(L) <= ceil(N(>=L)/256), so the realised
schedule does sit between uniform and proportional at every single length. The
uncapped target does not, and the failure is not a rounding artefact. At L=10,
N=216 < 256: the proportional loader gives that bucket ONE batch and uniform
gives it one too -- the two endpoints coincide -- while sqrt asks for two.

Temperature interpolation is not monotone coordinate by coordinate. With shares
p_i^t / sum_j p_j^t, d/dt log(share_i) = log p_i - E_t[log p], and E_t[log p]
rises with t, so any bucket whose log-share sits between the two ends' means
rises and then falls as t goes 0 -> 1. Bucket 6 is one of those: its exact
shares are 0.0833 uniform, 0.0905 proportional and 0.0989 sqrt, i.e. above BOTH
ends. The claim that survives is the aggregate one, which is also the one the
ablation turns on: 28.6% of steps at L >= 8 under proportional on this
curriculum (22.2% under Run C's six-length one), 35.0% realised here, 58.3%
under uniform.
"""

import math
from collections import defaultdict
from collections.abc import Mapping
from typing import Dict, Iterator, List, Optional, Sequence, Set, Union

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Sampler, TensorDataset


def make_length_bucket_loaders(
    sequences: List[Tensor], batch_size: int = 256, seed: int = 42
) -> Dict[int, DataLoader]:
    """One loader per observed sequence length, batches homogeneous in length.

    drop_last is False (DEVIATION D3): 28 of the 29 ALS buckets are smaller
    than batch_size=256, so HealthGym's drop_last=True would silently train on
    the single-visit bucket alone and discard 81% of the cohort.
    """
    by_length = defaultdict(list)
    for sequence in sequences:
        by_length[int(sequence.shape[0])].append(sequence)

    generator = torch.Generator().manual_seed(seed)
    loaders: Dict[int, DataLoader] = {}
    for length in sorted(by_length):
        stacked = torch.stack(by_length[length])
        lengths = torch.full((stacked.shape[0],), length, dtype=torch.long)
        loaders[length] = DataLoader(
            TensorDataset(stacked, lengths),
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,   # DEVIATION D3
            generator=generator,
        )
    return loaders


class BalancedBatchSampler(Sampler[List[int]]):
    """Exactly `batches_per_bucket` batches per epoch, whatever the bucket size.

    Every epoch yields `batches_per_bucket` batches of `batch_size` indices,
    with no index repeated inside an epoch, so a bucket of 1,370 and a bucket of
    32 contribute the same number of gradient steps (see the module docstring,
    D20 continued).

    Draws come off a shuffled cycle rather than being resampled per epoch. The
    difference matters: independent per-epoch draws of 256 from 1,370 leave each
    patient unseen after ten epochs with probability 0.81^10 = 13%, i.e. ~180
    patients of that bucket contributing nothing to a 10-epoch run and a few
    still unseen after 200. Walking a permutation instead guarantees every
    patient is drawn once per ceil(N / batch_size) epochs. When the cycle runs
    out mid-epoch it is refilled from a fresh permutation with the indices
    already drawn *this epoch* removed, so the within-epoch no-replacement
    property survives the seam; those indices simply wait for the next cycle.

    `__len__` is the batch count, so `len(loader)` and `Execute_D004.train`'s
    `batch_idx + 1 == len(Cur_loader)` reporting stay correct.
    """

    def __init__(
        self,
        n_items: int,
        batch_size: int,
        batches_per_bucket: int,
        generator: torch.Generator,
    ) -> None:
        if batches_per_bucket < 1:
            raise ValueError(
                f"batches_per_bucket must be >= 1, got {batches_per_bucket}; "
                f"a bucket that yields no batch is a curriculum stage that "
                f"trains on nothing"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if batch_size * batches_per_bucket > n_items:
            raise ValueError(
                f"{batches_per_bucket} batches of {batch_size} need "
                f"{batch_size * batches_per_bucket} distinct patients per epoch, "
                f"but this bucket holds {n_items}. Drawing without replacement "
                f"within an epoch is impossible; lower batches_per_bucket or "
                f"batch_size"
            )
        self.n_items = n_items
        self.batch_size = batch_size
        self.batches_per_bucket = batches_per_bucket
        self.generator = generator
        self._pool: List[int] = []

    def __len__(self) -> int:
        return self.batches_per_bucket

    def _refill(self, exclude: Set[int]) -> List[int]:
        order = torch.randperm(self.n_items, generator=self.generator).tolist()
        if exclude:
            order = [index for index in order if index not in exclude]
        return order

    def __iter__(self) -> Iterator[List[int]]:
        need = self.batch_size * self.batches_per_bucket
        drawn: List[int] = []
        while len(drawn) < need:
            if not self._pool:
                self._pool = self._refill(exclude=set(drawn))
            take = need - len(drawn)
            drawn.extend(self._pool[:take])
            del self._pool[:take]
        for start in range(0, need, self.batch_size):
            yield drawn[start:start + self.batch_size]


def sqrt_weighted_batches(
    sequences: List[Tensor],
    curriculum: Sequence[int],
    total_batches: int = 24,
    batch_size: Optional[int] = None,
) -> Dict[int, int]:
    """Batches per bucket proportional to sqrt(N(>=L)), floor 1.

    counts[L] = max(1, round(total_batches * sqrt(N_L) / sum(sqrt(N)))), the
    temperature-0.5 point between the proportional schedule (temperature 1,
    `batches_per_bucket=None`) and the uniform one (temperature 0,
    `batches_per_bucket=1`). See the module docstring for why a temperature has
    to be chosen here and does not have to be chosen on HealthGym's own cohort.

    `total_batches` is a target, not a guarantee: the floor of 1 can push the
    total above it when the curriculum has many small buckets, and `round` is
    Python's banker's rounding, so an exact .5 goes to the even count. On the
    ALS cohort at curriculum (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20) and
    total_batches=24 neither bites: sum sqrt(N) = 224.199, the scaled targets are
    3.962, 3.442, 3.148, 2.884, 2.374, 1.921, 1.573, 1.302, 1.107, 0.915, 0.765,
    0.606, and the counts come out [4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1] totalling
    exactly 24, 9 of them (37.5%) at L >= 8.

    `batch_size` caps each count at the number of batches the bucket can supply
    without replacement inside one epoch, floor(N / min(batch_size, N)) -- which
    is what `BalancedBatchSampler` will accept, and which on this cohort binds on
    four of the twelve lengths (module docstring). Omit it for the uncapped
    ideal; the uncapped counts are what the balance-versus-capacity table is
    argued from, and passing them to `make_curriculum_loaders` at
    batch_size=256 raises rather than quietly shrinking a batch.

    Raises ValueError on an empty curriculum, a non-positive length or
    total_batches, or a length no sequence is long enough to fill -- the same
    conditions `make_curriculum_loaders` refuses, checked here so a weighting is
    never computed against a bucket that does not exist.
    """
    wanted = sorted(set(curriculum))
    if not wanted:
        raise ValueError("curriculum is empty; there is nothing to weight")
    non_positive = [length for length in wanted if length < 1]
    if non_positive:
        raise ValueError(
            f"curriculum lengths must be >= 1, got {non_positive}; a prefix of "
            f"{non_positive[0]} visits is not a sequence"
        )
    if total_batches < 1:
        raise ValueError(
            f"total_batches must be >= 1, got {total_batches}; an epoch of no "
            f"batches trains on nothing"
        )

    tails = {
        length: sum(1 for s in sequences if int(s.shape[0]) >= length)
        for length in wanted
    }
    empty = [length for length in wanted if tails[length] == 0]
    if empty:
        longest = max((int(s.shape[0]) for s in sequences), default=0)
        raise ValueError(
            f"curriculum lengths {empty} qualify no sequence: the longest of the "
            f"{len(sequences)} given is {longest} visits. Those buckets would "
            f"train on nothing, so there is no weight to give them"
        )

    roots = {length: math.sqrt(tails[length]) for length in wanted}
    total_root = sum(roots.values())
    counts = {
        length: max(1, round(total_batches * roots[length] / total_root))
        for length in wanted
    }
    if batch_size is None:
        return counts
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    return {
        length: min(counts[length], tails[length] // min(batch_size, tails[length]))
        for length in wanted
    }


def make_curriculum_loaders(
    sequences: List[Tensor],
    curriculum: Sequence[int] = (1, 2, 4, 8, 16, 20),
    batch_size: int = 256,
    seed: int = 42,
    batches_per_bucket: Union[int, Mapping[int, int], None] = None,
) -> Dict[int, DataLoader]:
    """One loader per curriculum length, batches homogeneous in length.

    DEVIATION D20: bucket L holds the first L visits of every patient with at
    least L of them -- HealthGym's `slice_by_len(df, L)`, plus the `>= L`
    restriction their cohort does not need. Every ART patient has exactly 60
    timesteps, so their prefix slice is always full; ours would otherwise emit a
    ragged sequence for every patient shorter than L.

    A patient therefore appears in every bucket up to their visit count and
    nowhere above it, which is what makes the batches large (see the module
    docstring for the measured profile). It is a genuine deviation from D2 and
    not a free lunch: bucket L is conditioned on surviving to L visits, so its
    patients are systematically slower progressors, and the length-conditional
    distribution the model sees at large L is biased toward slow progression.
    That is HealthGym's own bias, inherited deliberately; D2's exact-length
    loader is kept unchanged so the trade can be measured rather than argued.

    drop_last is False, as in D3, though it binds far less here: only the two
    largest lengths yield a single short batch.

    `batches_per_bucket=k` switches the epoch schedule from proportional to
    balanced: every bucket yields exactly k batches of min(batch_size, N(>=L))
    patients per epoch, drawn without replacement within the epoch and
    reshuffled across epochs, so all curriculum lengths carry equal weight in
    the gradient. The module docstring gives the measured regression this
    repairs. Default None leaves the proportional schedule exactly as it was.

    It may instead be a Mapping from curriculum length to batch count --
    `sqrt_weighted_batches` produces one -- taking the identical code path, an
    int k being exactly {L: k for L in curriculum}. The mapping must name every
    curriculum length and no other: a length silently absent would be a stage
    that trains on nothing, and a key that is not a curriculum length is a
    weighting computed against a different curriculum than the one being loaded.

    The per-bucket batch size stays min(batch_size, N(>=L)) whatever the count
    is, so a bucket that cannot supply k * min(batch_size, N) distinct patients
    raises rather than shrinking its batches. Batch size is what the critic's
    Wasserstein and gradient-penalty estimates are computed from, so letting it
    vary with the weighting would confound the comparison the weighting is being
    varied for.

    Raises ValueError on an empty curriculum, a non-positive length, a length
    no sequence is long enough to fill, a mapping that does not match the
    curriculum, or a batch count a bucket cannot supply without replacement. A
    silently-empty bucket would be a curriculum stage that trains on nothing
    while the epoch count says it did.
    """
    wanted = sorted(set(curriculum))
    if not wanted:
        raise ValueError("curriculum is empty; there is nothing to train on")
    non_positive = [length for length in wanted if length < 1]
    if non_positive:
        raise ValueError(
            f"curriculum lengths must be >= 1, got {non_positive}; a prefix of "
            f"{non_positive[0]} visits is not a sequence"
        )

    # An int is the mapping that gives every length the same count, resolved
    # here so that exactly one code path builds the samplers below.
    if batches_per_bucket is None:
        per_bucket: Optional[Dict[int, int]] = None
    elif isinstance(batches_per_bucket, Mapping):
        per_bucket = {}
        for length, count in batches_per_bucket.items():
            if not isinstance(length, int) or isinstance(length, bool):
                raise TypeError(
                    f"batches_per_bucket keys are curriculum lengths and must be "
                    f"int, got {length!r} ({type(length).__name__})"
                )
            if not isinstance(count, int) or isinstance(count, bool):
                raise TypeError(
                    f"batches_per_bucket[{length}] must be an int batch count, "
                    f"got {count!r} ({type(count).__name__})"
                )
            per_bucket[length] = count
        missing = [length for length in wanted if length not in per_bucket]
        extra = sorted(set(per_bucket) - set(wanted))
        if missing or extra:
            raise ValueError(
                f"batches_per_bucket must name every curriculum length and no "
                f"other: curriculum {wanted} vs keys {sorted(per_bucket)}"
                + (f"; missing {missing}" if missing else "")
                + (f"; unexpected {extra}" if extra else "")
                + ". A length with no count is a curriculum stage that trains on "
                  "nothing; a count with no length is a weighting computed "
                  "against a different curriculum"
            )
    elif isinstance(batches_per_bucket, int) and not isinstance(batches_per_bucket, bool):
        per_bucket = {length: batches_per_bucket for length in wanted}
    else:
        raise TypeError(
            f"batches_per_bucket must be None, an int, or a Mapping from "
            f"curriculum length to batch count, got "
            f"{batches_per_bucket!r} ({type(batches_per_bucket).__name__})"
        )

    generator = torch.Generator().manual_seed(seed)
    loaders: Dict[int, DataLoader] = {}
    for length in wanted:
        prefixes = [
            sequence[:length] for sequence in sequences if sequence.shape[0] >= length
        ]
        if not prefixes:
            longest = max((int(s.shape[0]) for s in sequences), default=0)
            raise ValueError(
                f"curriculum length {length} qualifies no sequence: the longest "
                f"of the {len(sequences)} given is {longest} visits. That bucket "
                f"would train on nothing"
            )
        stacked = torch.stack(prefixes)
        lengths = torch.full((stacked.shape[0],), length, dtype=torch.long)
        dataset = TensorDataset(stacked, lengths)
        if per_bucket is None:
            loaders[length] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                drop_last=False,   # DEVIATION D3
                generator=generator,
            )
            continue
        # One generator per bucket, drawn from the seeded master, so that a
        # bucket's stream does not depend on how many batches the buckets before
        # it happened to consume -- the training loop visits every bucket every
        # epoch, but a check that iterates one bucket alone must see the same
        # draws it would see there.
        bucket_seed = int(torch.randint(0, 2 ** 62, (1,), generator=generator).item())
        try:
            sampler = BalancedBatchSampler(
                n_items=stacked.shape[0],
                batch_size=min(batch_size, stacked.shape[0]),
                batches_per_bucket=per_bucket[length],
                generator=torch.Generator().manual_seed(bucket_seed),
            )
        except ValueError as error:
            raise ValueError(f"curriculum length {length}: {error}") from error
        loaders[length] = DataLoader(dataset, batch_sampler=sampler)
    return loaders


def pooled_correlation_target(sequences: List[Tensor]) -> Tensor:
    """Feature correlation over every valid patient-timestep.

    DEVIATION D8: HealthGym pools all sequences at L=60, which has no analogue
    when no fixed length exists. Pooling all valid timesteps uses the whole
    cohort and introduces no padding.
    """
    from timehealthgan.baselines.healthgym_v1 import correlation

    return correlation(torch.cat(sequences, dim=0))
