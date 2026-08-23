# Health Gym V1 baseline: deviations from the reference implementation

The Health Gym baseline in `timehealthgan/baselines/` is a port of the reference
WGAN-GP notebook released with [Kuo et al.
(2022)](https://doi.org/10.1038/s41597-022-01784-7). This document lists every
change we made to it, and why.

Health Gym was written for a cohort in which every patient has exactly 60
visits. Our ALS cohort is ragged: patients have between 1 and 31 visits. Most
changes below follow from that, or from putting both models on the same data and
the same training budget.

The hyperparameters are not among the changes. The baseline runs at Health
Gym's own published values, once, with no tuning on our part.

## Changes that affect the comparison

Numbered as in the paper's supplementary table. The effect column says which way
the change moves the baseline's own results, so changes that favour it can be
told apart from changes that constrain it.

| # | Component | Change | Why | Effect |
|---|---|---|---|---|
| 1 | Data loading | Batches are grouped by patient instead of by reshaping consecutive rows into fixed-length blocks | Their reshape splices one patient's tail onto the next when lengths differ. It is correct on their cohort only because every patient there has 60 visits | Required |
| 2 | Training budget | Added a generator-step budget, so training stops at 100,000 steps | Matches TimeHealthGAN's joint phase, the only phase the two models share | Helps |
| 3 | Correlation target | The reference correlation matrix is pooled over all 7,265 valid patient-visits, instead of over fixed-length sequences | No single fixed sequence length exists here. It feeds the correlation-matching term at weight 10, so the target has to be right | Neutral |
| 4 | Static features | All 28 statics are emitted at every visit, and read at the first visit for evaluation | Health Gym has no static-feature concept. The first-visit rule is how real static values are read too, so both are treated alike | Constrains |
| 5 | Continuous decode | Generated values are inverted out of Health Gym's Box-Cox space to raw units, then passed through the data module's scaler | Lets both models be evaluated by the same code. The round trip is exact to float tolerance on the three static continuous features, and within 21 seconds on the visit-date feature | Neutral |
| 6 | Training data | Tensors, category vocabularies, and the split come from the same data module as TimeHealthGAN | Both models see the same patients, and one-hot index *j* is the same category for both | Required |
| 7 | Sequence length | Their prefix-truncation ladder is rescaled from 10-60 visits down to 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, one batch per length. A batch is also kept when fewer than 256 patients reach its length | No patient here reaches 40 visits, so their ladder cannot run at all. Only 73 patients reach 16 visits and 32 reach 20, so their loader would discard those batches | Helps |

Item 7 rescales a mechanism rather than replacing one: the ladder, the
truncation, and the one-batch-per-length structure are Health Gym's own. On
their cohort all patients qualify at all six lengths, so keeping every batch is
what their loader already does there.

## Smaller changes

These are fixes, ports, and guards. None of them bears on the comparison
between the two models.

- **Gradient penalty sizing.** The reference sizes its interpolation weights by
  the configured batch size rather than the actual batch. Fixed sizes hid the
  bug; our partial batches expose it.
- **Device.** `.cuda()` was hardcoded at seven sites, now a `device` argument,
  so the checks can run on CPU.
- **Feature layout.** A stored permutation maps our feature order to the
  reals-first layout Health Gym requires.
- **Box-Cox fit weighting.** Static continuous features are fitted once per
  visit, not once per patient, because that is the column the model consumes.
  The question does not arise in the reference, where the two coincide.
- **Input validation.** Encoded continuous values are clipped to [0, 1] with a
  warning, and categorical codes outside the vocabulary are refused. An
  unknown code would otherwise one-hot another feature's column and stay a
  well-formed design matrix.
- **Seeding.** The reference reseeds at the top of every notebook cell. We seed
  once, before the data module. The backend flags are reproduced, including
  TF32 off, which matters on Ampere cards.
- **Checkpointing.** The generator holds its output activations as closures,
  which cannot be pickled. The wrapper serialises the state dict and rebuilds
  the generator on load, checking that the rebuilt model reproduces the saved
  one bit for bit.
- **Generation batching.** Sampling batches by sequence length, since Health
  Gym emits fixed-length sequences and cannot mix lengths in one forward pass.
  Row *i* still corresponds to `seq_lengths[i]`.
- **Divide-by-zero guard** on the logging interval, which evaluates to 0 for
  single-batch buckets.
- **Plotting imports** dropped; the port contains no plotting code.
- **SciPy pinned** in `setup.py`. `scipy.stats.boxcox` supplies the lambda for
  all four continuous features, and a release that changes the optimiser would
  move the whole design matrix.

## Verification

Twelve checks pin the behaviour the changes above depend on:

```bash
python -m timehealthgan.baselines.healthgym_checks
```

Seven of them read the real ALS cohort, whose directory comes from the
`TIMEHEALTHGAN_ALS_DATA` environment variable or `--data-dir`; the rest are
self-contained. Each check is mutation-tested: the fault it exists to catch is
introduced, the check is confirmed to fail, and the fault reverted.
