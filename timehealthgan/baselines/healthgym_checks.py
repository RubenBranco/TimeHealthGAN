"""Verification checks for the HealthGym V1 baseline.

Each check raises AssertionError on failure and prints a short report on
success. Run them all with:

    python -m timehealthgan.baselines.healthgym_checks

or one at a time with `--only <name>`. They are also imported by
train_notebooks/train_healthgym.ipynb so the evidence is visible in the
committed notebook output.

Most of the checks read the real ALS cohort. Its location is NOT hardcoded:
it comes from the `TIMEHEALTHGAN_ALS_DATA` environment variable, or from
`--data-dir`, defaulting to the author's own path so the committed notebook
output reproduces. Anyone reproducing this verification elsewhere sets one of
the two; a missing directory names the variable in the error.

`check_model_forward_and_gp`, `check_train_budget` and `check_generate_contract`
take a `device`; the rest are pure CPU data checks over the cohort and take no
arguments, so no signature here promises a device it does not honour.
"""

import argparse
import contextlib
import io
import os
import warnings
from pathlib import Path

import torch
from torch import autograd
from torch.utils.data import DataLoader, TensorDataset

#: Environment variable naming the directory `BrainteaserDataModule` reads.
DATA_DIR_ENV = "TIMEHEALTHGAN_ALS_DATA"

#: Fallback used when the variable is unset, so the committed notebook output
#: reproduces on the machine it was produced on.
DEFAULT_DATA_DIR = (
    Path.home() / "Research" / "Virtual-ALS-Patients" / "data" / "no_labels_no_birth_year"
)


def als_data_dir() -> Path:
    """Where the ALS cohort lives, from the environment or the default."""
    raw = os.environ.get(DATA_DIR_ENV)
    path = Path(raw).expanduser() if raw else DEFAULT_DATA_DIR
    if not path.is_dir():
        raise FileNotFoundError(
            f"ALS cohort directory not found: {path}\n"
            f"Set the {DATA_DIR_ENV} environment variable (or pass --data-dir) "
            f"to the directory BrainteaserDataModule reads -- the "
            f"'no_labels_no_birth_year' export of the Virtual ALS Patients "
            f"cohort. Every check except check_model_forward_and_gp and "
            f"check_train_budget reads the real cohort and cannot run without "
            f"it; those two are self-contained and can be run with "
            f"--only model_forward_and_gp / --only train_budget."
        )
    return path


def check_model_forward_and_gp(device: str = "cpu") -> None:
    """Ported Generator/Discriminator produce well-formed output, and the
    gradient penalty survives a batch of one (DEVIATION D4)."""
    from timehealthgan.baselines.healthgym_v1 import (
        Execute_D004,
        Generator,
        Discriminator,
        build_dtype,
        correlation,
    )

    dtype = build_dtype(["a", "b"], {"c": 3, "d": 2})
    total = int(dtype["index_end"].max())
    assert total == 7, f"toy schema should be 7 wide, got {total}"

    g = Generator(8, 16, dtype).to(device)
    d = Discriminator(16, dtype).to(device)

    z = torch.rand((5, 4, 8), device=device)
    x = g(z)
    assert x.shape == (5, 4, 7), f"generator shape {tuple(x.shape)}"
    assert (x[..., :2] >= 0).all() and (x[..., :2] <= 1).all(), "reals must be in [0, 1]"
    for start, end in ((2, 5), (5, 7)):
        block = x[..., start:end]
        assert torch.allclose(
            block.sum(-1), torch.ones(5, 4, device=device), atol=1e-5
        ), f"block {start}:{end} is not a simplex"

    assert d(x).shape == (5, 1), f"discriminator shape {tuple(d(x).shape)}"

    # A batch of one is what four of the 29 ALS length buckets will produce.
    trainer = Execute_D004(
        Hyper001_BatchSize=4,
        Hyper002_Epochs=1,
        Hyper003_G_iter=1,
        Hyper004_GP_Lambda=10,
        Hyper005_C_Lambda=10,
        Hyper006_ID=8,
        Hyper007_HD=16,
        Hyper008_LR=1e-3,
        Hyper009_Betas=(0.9, 0.99),
        data_types=dtype,
        correlation_real=correlation(torch.rand(50, 7)),
        device=device,
    )
    single = torch.rand((1, 4, 7), device=device)
    fake = trainer.generate_data(4, 1)
    torch.manual_seed(42)
    penalty = trainer._gradient_penalty(single, fake)
    assert penalty.numel() == 1 and torch.isfinite(penalty), "gradient penalty on batch of 1"

    # Pin the value, not just the shape: D4 has two halves (`alpha` sizing and
    # `gradients.view` sizing) and a shape-only assertion is blind to the
    # second. With batch_size=4 and 1*4*7=28 gradient elements, a reverted
    # `.view(self.batch_size, -1)` is a legal reshape to (4, 7) and yields a
    # wrong-but-finite penalty over 4 fabricated rows. Recompute the penalty
    # from the single real sample and require agreement.
    torch.manual_seed(42)
    alpha = torch.rand((1, 1, 1), device=device).expand_as(single)
    interpolated = alpha * single + (1 - alpha) * fake
    prob = trainer.D(interpolated)
    grad = autograd.grad(
        outputs=prob,
        inputs=interpolated,
        grad_outputs=torch.ones_like(prob),
        create_graph=True,
        retain_graph=True,
    )[0]
    norm = torch.sqrt(torch.sum(grad.reshape(1, -1) ** 2, dim=1) + 1e-12)
    expected = trainer.gp_weight * ((norm - 1) ** 2).mean()
    assert torch.allclose(penalty, expected, atol=1e-6), (
        f"gradient penalty {float(penalty)} != single-sample penalty {float(expected)}"
    )

    print("check_model_forward_and_gp: OK")


def check_train_budget(device: str = "cpu") -> None:
    """`train` honours max_generator_steps and counts one step per generator
    iteration (DEVIATION D5); a single-batch bucket trains without a numpy
    invalid-value warning (DEVIATION D7) and on the requested device
    (DEVIATION D6)."""
    from timehealthgan.baselines.healthgym_v1 import (
        Execute_D004,
        build_dtype,
        correlation,
    )

    dtype = build_dtype(["a", "b"], {"c": 3, "d": 2})

    def bucket(num_seqs, seq_len):
        x = torch.rand(num_seqs, seq_len, 7)
        lengths = torch.full((num_seqs,), seq_len, dtype=torch.long)
        return DataLoader(TensorDataset(x, lengths), batch_size=4, shuffle=False)

    # L=4 holds one sequence, so it yields a single batch of size 1 -- the
    # bucket shape that exercises D4 and for which HealthGym's unguarded
    # round(len(Cur_loader) / 5) is 0. Four batches per epoch in total.
    loaders = {4: bucket(1, 4), 6: bucket(9, 6)}

    def make(epochs):
        return Execute_D004(
            Hyper001_BatchSize=4,
            Hyper002_Epochs=epochs,
            Hyper003_G_iter=1,
            Hyper004_GP_Lambda=10,
            Hyper005_C_Lambda=10,
            Hyper006_ID=8,
            Hyper007_HD=16,
            Hyper008_LR=1e-3,
            Hyper009_Betas=(0.9, 0.99),
            data_types=dtype,
            correlation_real=correlation(torch.rand(50, 7)),
            device=device,
        )

    torch.manual_seed(42)
    trainer = make(3)

    want = torch.device(device).type
    assert trainer.CUDA == (want == "cuda"), "self.CUDA must follow the requested device"
    assert trainer.correlation_real.device.type == want, "correlation_real device"
    assert next(trainer.G.parameters()).device.type == want, "generator device"
    assert next(trainer.D.parameters()).device.type == want, "discriminator device"

    # HealthGym's loop prints; capture it so check output stays clean, and so
    # the D7 report cadence can be asserted on.
    log = io.StringIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(log):
            steps = trainer.train(loaders, max_generator_steps=5)
    assert not caught, f"training warned: {[str(w.message) for w in caught]}"
    assert steps == 5, f"budget of 5 generator steps returned {steps}"
    assert trainer.generator_steps == 5, f"counter is {trainer.generator_steps}"
    assert "L=4 step 1/1" in log.getvalue(), "single-batch bucket never reported"

    # The counter persists across calls, so re-entering with the same budget
    # performs exactly one more step. Deliberate; see the deviation register.
    with contextlib.redirect_stdout(io.StringIO()):
        again = trainer.train(loaders, max_generator_steps=5)
    assert again == 6, f"re-entered train with the same budget returned {again}"

    # Unbounded: 2 epochs x (1 + 3) batches, one generator step per batch.
    torch.manual_seed(42)
    unbounded = make(2)
    with contextlib.redirect_stdout(io.StringIO()):
        total = unbounded.train(loaders)
    assert total == 8, f"2 epochs over 4 batches should be 8 steps, got {total}"
    assert unbounded.generator_steps == 8, f"counter is {unbounded.generator_steps}"

    print("check_train_budget: OK")


def _load_datamodule():
    from timehealthgan.data import BrainteaserDataModule

    ds = BrainteaserDataModule(42, 32, als_data_dir())
    ds.setup("fit")
    return ds


def check_schema_layout() -> None:
    """The flat layout satisfies HealthGym's reals-first invariant and agrees
    with the datamodule's own feature list."""
    from timegan_pytorch import CategoricalFeature

    from timehealthgan.baselines.healthgym_schema import build_layout
    from timehealthgan.baselines.healthgym_v1 import validate_dtype

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    d = layout.dtype

    types = d["type"].tolist()
    n_real = types.count("real")
    assert types[:n_real] == ["real"] * n_real, "reals must lead the layout"
    assert n_real == 4, f"expected 4 continuous features, got {n_real}"

    starts, ends = d["index_start"].tolist(), d["index_end"].tolist()
    assert starts[0] == 0, "layout must start at 0"
    assert starts[1:] == ends[:-1], "spans must be contiguous"
    assert layout.total_dim == 172, f"expected 172 flat dims, got {layout.total_dim}"
    assert layout.n_static == 28 and layout.n_temporal == 13

    # total_dim is a dataclass field; the width the models actually consume is the
    # dtype's last index_end. Assert on Task 1's own consumer contract, not just
    # on the field that happens to agree with it by construction.
    assert validate_dtype(d, expected_total=172) == layout.total_dim, (
        f"dtype width {validate_dtype(d)} != layout.total_dim {layout.total_dim}"
    )

    # `ds_index` is only usable as a tensor column index while the datamodule's
    # two independent temporal orderings agree: patient_dfs_to_tensors builds the
    # temporal tensor from ds._temporal_features (a constructor argument), while
    # temporal_features() order comes from df.columns in encode_features. They
    # match for this cohort by coincidence, not by construction.
    assert [f.name for f in ds.features.temporal_features()] == list(
        ds._temporal_features
    ), (
        f"temporal_features() {[f.name for f in ds.features.temporal_features()]} "
        f"!= tensor column order {list(ds._temporal_features)}"
    )

    # Cardinality and level order must come from the datamodule, not a hardcoded map.
    # Every feature is checked, real included: a real slot carrying the wrong
    # ds_index would read every height from the weight column, silently.
    for group, temporality in (
        (ds.features.static_features(), "static"),
        (ds.features.temporal_features(), "temporal"),
    ):
        for i, feature in enumerate(group):
            is_cat = isinstance(feature, CategoricalFeature)
            kinds = ("bin", "cat") if is_cat else ("real",)
            slot = next(
                (
                    s
                    for s in layout.slots
                    if s.temporality == temporality
                    and s.ds_index == i
                    and s.kind in kinds
                ),
                None,
            )
            assert slot is not None, (
                f"no {'|'.join(kinds)} slot for {temporality} ds_index {i} "
                f"({feature.name})"
            )
            assert slot.name == feature.name, (
                f"{temporality} ds_index {i}: layout says {slot.name!r}, "
                f"datamodule says {feature.name!r}"
            )
            if is_cat:
                assert slot.n_classes == len(feature.values), (
                    f"{feature.name}: layout says {slot.n_classes}, "
                    f"datamodule says {len(feature.values)}"
                )
            else:
                assert slot.n_classes == 1, (
                    f"{feature.name}: real slot must be 1 wide, "
                    f"got n_classes {slot.n_classes}"
                )
            assert slot.end - slot.start == slot.n_classes, (
                f"{feature.name}: span [{slot.start}, {slot.end}) is "
                f"{slot.end - slot.start} wide, n_classes is {slot.n_classes}"
            )

    gender = next(s for s in layout.slots if s.name == "Gender")
    assert gender.n_classes == 3, "Gender should have 3 levels including Unknown"

    print(f"check_schema_layout: OK ({layout.total_dim} dims, {n_real} real, "
          f"{len(layout.slots) - n_real} categorical blocks)")


def check_encoding() -> None:
    """The encoded design matrix is well-formed: reals in [0, 1], every
    categorical block a one-hot simplex, statics constant within a patient.
    The Box-Cox fit for static continuous features is visit-weighted, and an
    out-of-vocabulary categorical code is refused rather than one-hotted onto
    a neighbouring feature."""
    import numpy as np

    from timehealthgan.baselines.healthgym_schema import (
        build_layout,
        encode_dataset,
        encode_from_tensors,
    )

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    sequences, params = encode_dataset(ds, layout)

    assert len(sequences) == 1370, f"expected 1370 patients, got {len(sequences)}"
    assert sum(s.shape[0] for s in sequences) == 7265, "expected 7265 visits"
    assert all(s.shape[1] == layout.total_dim for s in sequences)
    assert all(s.dtype == torch.float32 for s in sequences)

    pooled = torch.cat(sequences, dim=0)
    # Derived, not hardcoded: build_layout emits every real slot before every
    # categorical one (D11), so the reals are exactly the leading n_real
    # columns -- and a layout that stopped satisfying that invariant would make
    # a hardcoded 4 read a one-hot column and call it a real.
    n_real = sum(1 for s in layout.slots if s.kind == "real")
    assert [s.kind for s in layout.slots[:n_real]] == ["real"] * n_real, (
        "reals no longer lead the layout; the slice below would read one-hot columns"
    )
    reals = pooled[:, :n_real]
    assert reals.min() >= -1e-6 and reals.max() <= 1 + 1e-6, (
        f"reals outside [0, 1]: [{reals.min():.4f}, {reals.max():.4f}]"
    )

    for slot in layout.slots:
        if slot.kind == "real":
            continue
        block = pooled[:, slot.start:slot.end]
        assert ((block == 0) | (block == 1)).all(), f"{slot.name} is not one-hot"
        assert (block.sum(-1) == 1).all(), f"{slot.name} rows do not sum to 1"

    static_slots = [s for s in layout.slots if s.temporality == "static"]
    for seq in sequences:
        if seq.shape[0] < 2:
            continue
        for slot in static_slots:
            block = seq[:, slot.start:slot.end]
            assert (block == block[0]).all(), (
                f"static feature {slot.name} varies within a patient"
            )

    for name in ("Age_onset", "Height (m)", "Weight", "medianDate"):
        assert name in params, f"missing Box-Cox parameters for {name}"
        assert params[name]["range"] > 0

    # Well-formedness is not placement. The assertions above all survive a
    # one-column block shift, a rotated categorical code, and a mask dropped
    # from the Box-Cox gather alone -- every one of which silently rewrites
    # the cohort. Re-derive the pooled rows from the datamodule tensors by a
    # path that shares no code with the encoder and demand agreement.
    x_s, x_t, lengths = ds.train_dataset[:]
    valid = torch.arange(x_t.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    assert int(valid.sum()) == pooled.shape[0], "pooled rows != valid timesteps"

    for slot in layout.slots:
        if slot.temporality == "static":
            source = torch.repeat_interleave(x_s[:, slot.ds_index], lengths)
        else:
            source = x_t[:, :, slot.ds_index][valid]

        if slot.kind != "real":
            got = pooled[:, slot.start:slot.end].argmax(-1)
            assert torch.equal(got, source.long()), (
                f"{slot.name}: one-hot column disagrees with the datamodule code "
                f"at {int((got != source.long()).sum())} of {got.numel()} rows"
            )
        else:
            # Box-Cox o min-max o the datamodule's own scaler is strictly
            # increasing, so the encoded column must be a non-decreasing image
            # of the value it claims to encode. Ties are fine; a wrong column
            # or a misaligned window is not.
            column = pooled[:, slot.start]
            order = torch.argsort(source, stable=True)
            steps = column[order].diff()
            assert bool((steps >= -1e-6).all()), (
                f"{slot.name}: column {slot.start} is not monotone in the "
                f"datamodule value it encodes (worst drop {float(steps.min()):.3e})"
            )
            # Monotonicity alone is vacuous for a column nothing was written
            # to: a real shifted onto its neighbour leaves an all-zero column
            # that is trivially non-decreasing. The min-max half of the
            # transform is fitted on exactly these values, so a column that
            # was written must span [0, 1] end to end.
            assert float(column.min()) <= 1e-6 and float(column.max()) >= 1 - 1e-6, (
                f"{slot.name}: column {slot.start} spans "
                f"[{float(column.min()):.6f}, {float(column.max()):.6f}], not [0, 1]"
            )

    # The static Box-Cox fit is VISIT-weighted (healthgym_schema.py:218): the
    # static column is repeated once per visit before lambda is fitted, because
    # that is the column the model consumes. Repetition changes neither min nor
    # range, so *only lambda moves* between the two weightings -- and every
    # assertion above (well-formedness, monotonicity, [0, 1] span, agreement
    # with the datamodule codes) survives either one. Re-derive both candidate
    # columns from the datamodule tensors and say which was used.
    import pandas as pd

    from timehealthgan.baselines.healthgym_v1 import compute_boxcox_params

    lambdas = {}
    for slot in layout.slots:
        if slot.kind != "real" or slot.temporality != "static":
            continue
        feature = ds.features.static_features()[slot.ds_index]
        per_patient = feature.scaler.inverse_transform(
            x_s[:, slot.ds_index].numpy().reshape(-1, 1)
        ).ravel()
        per_visit = np.repeat(per_patient, lengths.tolist())
        assert per_patient.size == len(sequences)
        assert per_visit.size == pooled.shape[0]

        lam_visit = compute_boxcox_params(
            pd.DataFrame({slot.name: per_visit}), columns=[slot.name]
        )[slot.name]["lambda"]
        lam_patient = compute_boxcox_params(
            pd.DataFrame({slot.name: per_patient}), columns=[slot.name]
        )[slot.name]["lambda"]

        assert params[slot.name]["lambda"] == lam_visit, (
            f"{slot.name}: fitted lambda {params[slot.name]['lambda']!r} is not "
            f"the visit-weighted one {lam_visit!r} (patient-weighted would be "
            f"{lam_patient!r}); the static Box-Cox fit changed weighting"
        )
        # Without this the assertion above would be vacuous on any cohort where
        # the two weightings coincide -- which is exactly the ART cohort, every
        # patient having 60 visits, and is why upstream never had to choose.
        assert abs(lam_visit - lam_patient) > 1e-2, (
            f"{slot.name}: the two weightings agree to {abs(lam_visit - lam_patient):.3e}, "
            f"so the assertion above cannot tell them apart"
        )
        lambdas[slot.name] = (lam_visit, lam_patient)

    # `_validate_codes` (healthgym_schema.py:131-163) has no upstream analogue:
    # HealthGym never meets an out-of-vocabulary code. data.py:359-361 emits -1
    # for a level unseen when ds.features was fitted, and -1 lies outside every
    # [start, end) span, so `seq[:, slot.start + code]` would one-hot the column
    # *before* the block -- another feature's level -- and every assertion above
    # would still pass, the design matrix still being a well-formed simplex.
    # No -1 occurs in the training tensors, so the guard needs a planted one.
    cat_static = next(s for s in layout.slots if s.temporality == "static" and s.kind != "real")
    cat_temporal = next(
        s for s in layout.slots if s.temporality == "temporal" and s.kind != "real"
    )
    for slot, bad_code in (
        (cat_static, -1),                       # the case data.py actually emits
        (cat_static, cat_static.n_classes),     # the other end of the span
        (cat_temporal, -1),
        (cat_temporal, cat_temporal.n_classes),
    ):
        bad_s, bad_t = x_s.clone(), x_t.clone()
        if slot.temporality == "static":
            bad_s[0, slot.ds_index] = float(bad_code)
        else:
            # Timestep 0 of patient 0, which is valid for every patient: a code
            # planted in padding is deliberately NOT validated.
            bad_t[0, 0, slot.ds_index] = float(bad_code)
        try:
            encode_from_tensors(bad_s, bad_t, lengths, layout, ds.features, params)
        except ValueError as error:
            assert slot.name in str(error), (
                f"the guard fired but does not name {slot.name}: {error}"
            )
        else:
            raise AssertionError(
                f"encode_from_tensors accepted {slot.name} code {bad_code}, "
                f"outside [0, {slot.n_classes}); it would have one-hotted a "
                f"neighbouring feature's column"
            )

    # ... and the padding exclusion is part of the contract, not an oversight:
    # data.py:457-470 zero-fills padded timesteps, so a padded step reads as
    # code 0 and is indistinguishable from an observation by value alone.
    padded = x_t.clone()
    short = int((lengths < x_t.shape[1]).nonzero()[0].item())
    padded[short, int(lengths[short]) :, cat_temporal.ds_index] = -1.0
    encode_from_tensors(x_s, padded, lengths, layout, ds.features, params)

    print(f"check_encoding: OK ({len(sequences)} patients, {pooled.shape[0]} visits, "
          f"{layout.total_dim} dims)")
    for name, (lam_visit, lam_patient) in lambdas.items():
        print(f"  {name:<12} Box-Cox lambda {lam_visit:.6f} visit-weighted "
              f"({lam_patient:.6f} patient-weighted, unused)")


def check_roundtrip() -> None:
    """Encode the real cohort and decode it back. Categorical codes must be
    recovered exactly; continuous features to float tolerance. medianDate's
    QuantileTransformer round-trips bit-exactly, but it maps a tied value to
    the midpoint of its plateau, so the sub-second residual of the Box-Cox
    inverse lands off the tie and shows up as a large jump in quantile-rank
    space. Its error is therefore gated and reported in the time domain,
    with the rank-space residual kept as a labelled diagnostic.

    Measured on the BATCHED-BY-LENGTH path, because that is the one production
    uses: `HealthGymV1Baseline.generate` calls `decode_flat` once per length
    group (healthgym_adapter.py:167-170), never one patient at a time. The two
    are not interchangeable at the last bit -- `torch.pow` inside
    `inverse_boxcox_torch` switches between its vectorised body and its scalar
    tail at a position that depends on the buffer's size, so an (n, L) decode
    and n separate (1, L) decodes differ by up to one ULP. That ULP is worth
    exactly a factor of two on the headline medianDate figure (1.220703e-04
    days decoded one patient at a time, 2.441406e-04 days decoded by length
    group), so the number the register quotes has to come from this path.
    """
    import numpy as np

    from timehealthgan.baselines.healthgym_schema import (
        build_layout,
        decode_flat,
        encode_dataset,
    )

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    sequences, params = encode_dataset(ds, layout)
    x_s_ref, x_t_ref, lengths = ds.train_dataset[:]

    cat_static = [s for s in layout.slots if s.temporality == "static" and s.kind != "real"]
    cat_temporal = [s for s in layout.slots if s.temporality == "temporal" and s.kind != "real"]
    real_static = [s for s in layout.slots if s.temporality == "static" and s.kind == "real"]
    real_temporal = [s for s in layout.slots if s.temporality == "temporal" and s.kind == "real"]

    worst = {s.name: 0.0 for s in real_static + real_temporal}

    md_slot = next(s for s in real_temporal if s.name == "medianDate")
    md_decoded, md_reference = [], []

    # Exactly the grouping HealthGymV1Baseline.generate_flat produces: one
    # (n, L, total_dim) tensor per observed length, decoded in one call.
    by_length = {}
    for i, sequence in enumerate(sequences):
        by_length.setdefault(int(sequence.shape[0]), []).append(i)
    assert sum(len(v) for v in by_length.values()) == len(sequences)

    seen = 0
    for length, patients in sorted(by_length.items()):
        flat = torch.stack([sequences[i] for i in patients])
        assert flat.shape == (len(patients), length, layout.total_dim)
        x_s, x_t = decode_flat(flat, layout, params, ds.features)
        seen += len(patients)

        for row, i in enumerate(patients):
            assert int(lengths[i].item()) == length
            md_decoded.append(x_t[row, :, md_slot.ds_index].numpy())
            md_reference.append(x_t_ref[i, :length, md_slot.ds_index].numpy())

            for slot in cat_static:
                got, want = x_s[row, slot.ds_index].item(), x_s_ref[i, slot.ds_index].item()
                assert got == want, f"patient {i} static {slot.name}: {got} != {want}"
            for slot in cat_temporal:
                got = x_t[row, :, slot.ds_index]
                want = x_t_ref[i, :length, slot.ds_index]
                assert torch.equal(got, want), f"patient {i} temporal {slot.name} mismatch"

            for slot in real_static:
                err = abs(x_s[row, slot.ds_index].item() - x_s_ref[i, slot.ds_index].item())
                worst[slot.name] = max(worst[slot.name], err)
            for slot in real_temporal:
                err = (
                    x_t[row, :, slot.ds_index] - x_t_ref[i, :length, slot.ds_index]
                ).abs().max().item()
                worst[slot.name] = max(worst[slot.name], err)

    assert seen == len(sequences) == 1370, f"decoded {seen} of {len(sequences)} patients"

    for name in ("Age_onset", "Height (m)", "Weight"):
        assert worst[name] < 1e-4, f"{name} round-trip error {worst[name]:.3e} exceeds 1e-4"

    # medianDate is backed by a QuantileTransformer, whose coordinate is a
    # quantile *rank*, not a linear position in days. Multiplying a rank-space
    # error by the day span is dimensionally meaningless -- 18.9% of that
    # coordinate's range covers the single value "0 days" -- so the headline
    # figure is the time-domain one, measured after inverse_transform.
    #
    # Which number a consumer sees depends on whether it inverse-transforms:
    # sample_to_df's continuous inverse is opt-*out* (data.py:550,554) and the
    # metrics path opts out (transform_continuous=False), so it reads the
    # scaler-space column and observes the rank-space residual below, not the
    # day figure. Both are reported; neither describes every consumer.
    median_date = ds.features[ds.features.index_by_name("medianDate")]

    def to_days(chunks):
        return median_date.scaler.inverse_transform(
            np.concatenate(chunks).reshape(-1, 1)
        ).ravel()

    md_days = np.abs(to_days(md_decoded) - to_days(md_reference))
    assert md_days.size == 7265, f"expected 7265 visits, measured {md_days.size}"
    # Nearly four orders of magnitude of headroom over the measured
    # 2.441406e-04, so this cannot go flaky; it exists so the paper-bound
    # figure is proved rather than merely printed. medianDate is otherwise the
    # only decode path with no assertion behind it, and the only
    # temporal-continuous one.
    assert md_days.max() < 1.0, f"medianDate round-trip error {md_days.max():.3e} days exceeds 1 day"

    print("check_roundtrip: OK (decoded by length group, the path generate() uses)")
    for name in ("Age_onset", "Height (m)", "Weight"):
        print(f"  {name:<12} max scaler-space error {worst[name]:.3e}")
    print(f"  medianDate   max round-trip error {md_days.max():.6e} days "
          f"(mean {md_days.mean():.3e}) over {md_days.size} visits")
    # Kept as a diagnostic, deliberately NOT converted to days: the residual is
    # a tie-plateau artefact of QuantileTransformer on an integer-valued,
    # heavily-tied feature, not a loss of time resolution.
    print(f"  medianDate   quantile-space residual {worst['medianDate']:.3e} "
          f"(rank space, not a day count)")


EXPECTED_BUCKETS = {
    1: 336, 2: 169, 3: 139, 4: 130, 5: 104, 6: 102, 7: 68, 8: 61, 9: 45,
    10: 38, 11: 30, 12: 23, 13: 18, 14: 26, 15: 8, 16: 10, 17: 12, 18: 13,
    19: 6, 20: 4, 21: 9, 22: 2, 23: 6, 24: 5, 25: 2, 26: 1, 29: 1, 30: 1, 31: 1,
}


def check_bucket_loaders() -> None:
    """Every patient appears exactly once per epoch, no sequence spans two
    patients, each bucket yields tensors of its own length, and the D8
    correlation target is pooled over the whole cohort."""
    import numpy as np

    from timehealthgan.baselines.healthgym_data import (
        make_length_bucket_loaders,
        pooled_correlation_target,
    )
    from timehealthgan.baselines.healthgym_schema import build_layout, encode_dataset

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    sequences, _ = encode_dataset(ds, layout)

    loaders = make_length_bucket_loaders(sequences, batch_size=256, seed=42)
    census = {L: len(loader.dataset) for L, loader in loaders.items()}
    assert census == EXPECTED_BUCKETS, (
        f"bucket census drifted:\n  got      {census}\n  expected {EXPECTED_BUCKETS}"
    )
    assert len(loaders) == 29
    assert sum(census.values()) == 1370

    batches = 0
    for L, loader in loaders.items():
        seen = 0
        for x, lengths in loader:
            assert x.shape[1] == L, f"bucket {L} yielded sequences of length {x.shape[1]}"
            assert x.shape[2] == layout.total_dim
            assert (lengths == L).all()
            seen += x.shape[0]
            batches += 1
        assert seen == EXPECTED_BUCKETS[L], (
            f"bucket {L}: drop_last discarded {EXPECTED_BUCKETS[L] - seen} patients"
        )

    assert batches == 30, f"expected 30 batches per epoch at batch_size=256, got {batches}"

    # DEVIATION D8. Shape and finiteness are not coverage: a target pooled over
    # ONE patient is (172, 172) and finite too, and it feeds `_correlation_loss`
    # at Hyper005_C_Lambda = 10, so a target fitted on a subset silently trains
    # a different generator with nothing to see. Re-derive the whole thing in
    # float64 by a path that shares no line with `correlation`, over a row count
    # asserted to be every valid patient-timestep in the cohort.
    corr = pooled_correlation_target(sequences)
    assert corr.shape == (layout.total_dim, layout.total_dim)
    assert corr.isfinite().all(), "correlation target contains non-finite values"

    rows = sum(int(s.shape[0]) for s in sequences)
    assert rows == 7265, f"D8 pools every valid patient-timestep; there are {rows}, not 7265"
    stacked = torch.cat(sequences, dim=0).numpy().astype(np.float64)
    assert stacked.shape == (rows, layout.total_dim)
    centred = stacked - stacked.mean(axis=0, keepdims=True)
    # `correlation` substitutes 1.0 for a std below eps=1e-8 rather than
    # dividing by zero (healthgym_v1.py:235-237). No column of this cohort is
    # constant (the count is printed below, and is 0), so the substitution is
    # inert here -- but reproducing it keeps this a re-derivation of the same
    # statistic rather than of a nearby one, on a cohort where it might not be.
    sd = centred.std(axis=0, ddof=1)
    constant = int((sd < 1e-8).sum())
    z = centred / np.where(sd < 1e-8, 1.0, sd)
    expected = z.T @ z / (rows - 1)

    worst_corr = float(np.abs(expected - corr.numpy()).max())
    # float32 accumulation over 7265 x 172 lands at 1.9e-06 against this float64
    # reference; pooling patient 0 alone lands at 1.03, and the first ten
    # patients at 1.23. 1e-4 is two orders clear of the noise and four clear of
    # the mutant.
    assert worst_corr < 1e-4, (
        f"the D8 correlation target disagrees with a Pearson correlation over "
        f"all {rows} pooled patient-timesteps by {worst_corr:.3e}; it was not "
        f"pooled over the whole cohort"
    )
    assert np.allclose(np.diag(expected), np.diag(corr.numpy()), atol=1e-4)

    print(f"check_bucket_loaders: OK ({len(loaders)} buckets, {batches} batches/epoch, "
          f"{sum(census.values())} patients; D8 target reproduced over {rows} "
          f"pooled visits to {worst_corr:.3e}, {constant} constant columns)")


#: DEVIATION D20. Bucket L of the prefix curriculum holds every patient with at
#: least L visits, so its size is the survival function of EXPECTED_BUCKETS
#: evaluated at L. Hardcoded rather than derived, so that a drift in the cohort
#: has to be acknowledged here; the tie to EXPECTED_BUCKETS is asserted below.
EXPECTED_CURRICULUM = {1: 1370, 2: 1034, 4: 726, 8: 322, 16: 73, 20: 32}

#: The realised batch-size profile at batch_size=256, drop_last=False. This is
#: the whole point of D20 and therefore the thing to pin: 18 batches, median
#: 256, minimum 10, exactly one batch under 32 -- against the exact-length
#: loader's 30 batches, median 15.5, minimum 1 and 19 batches under 32.
EXPECTED_CURRICULUM_BATCHES = {
    1: [256, 256, 256, 256, 256, 90],
    2: [256, 256, 256, 256, 10],
    4: [256, 256, 214],
    8: [256, 66],
    16: [73],
    20: [32],
}


def check_curriculum_loaders() -> None:
    """DEVIATION D20: bucket L holds the first L visits of every patient with at
    least L of them, and nothing else.

    The census and the batch profile are the numbers D20 is argued from, so both
    are pinned exactly. But neither can see the property that makes this a
    *prefix* curriculum: a bucket built from each patient's LAST L visits, or
    from L visits resampled anywhere in the record, has exactly the same census
    and exactly the same batch profile, trains without complaint, and would
    quietly make bucket L a model of end-of-record ALS rather than of the first
    L visits -- while every summary statistic this file prints stays identical.
    So the bucket tensor is compared bit-for-bit against the first L rows of the
    patient it claims to be, for every row of every bucket.

    The `>= L` restriction (which HealthGym itself does not need, every ART
    patient having 60 timesteps) gets the same treatment from the other side:
    short patients are searched for in the bucket by content, not merely counted
    out of it, because a padded short patient would satisfy the census.
    """
    import statistics

    from timehealthgan.baselines.healthgym_data import make_curriculum_loaders
    from timehealthgan.baselines.healthgym_schema import build_layout, encode_dataset

    # The two checks' expectations must agree, or one of them is stale: bucket L
    # here is the tail sum of the exact-length census from L upwards. Asserted,
    # not derived, so that a hand-edit of either table is caught rather than
    # propagated.
    for L, expected in EXPECTED_CURRICULUM.items():
        tail = sum(n for length, n in EXPECTED_BUCKETS.items() if length >= L)
        assert expected == tail, (
            f"curriculum bucket {L} is expected to hold {expected} patients, but "
            f"the exact-length census says {tail} have at least {L} visits"
        )

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    sequences, _ = encode_dataset(ds, layout)

    curriculum = (1, 2, 4, 8, 16, 20)
    loaders = make_curriculum_loaders(sequences, curriculum, batch_size=256, seed=42)

    assert sorted(loaders) == sorted(curriculum), (
        f"loaders are keyed {sorted(loaders)}, curriculum is {sorted(curriculum)}"
    )
    census = {L: len(loader.dataset) for L, loader in loaders.items()}
    assert census == EXPECTED_CURRICULUM, (
        f"curriculum census drifted:\n  got      {census}\n  expected {EXPECTED_CURRICULUM}"
    )

    sizes = []
    for L, loader in loaders.items():
        seen, profile = 0, []
        for x, lengths in loader:
            assert x.shape[1] == L, f"bucket {L} yielded sequences of length {x.shape[1]}"
            assert x.shape[2] == layout.total_dim
            assert (lengths == L).all(), f"bucket {L} labelled a sequence {lengths.tolist()}"
            seen += x.shape[0]
            profile.append(x.shape[0])
        assert seen == EXPECTED_CURRICULUM[L], (
            f"bucket {L}: drop_last discarded {EXPECTED_CURRICULUM[L] - seen} patients"
        )
        assert profile == EXPECTED_CURRICULUM_BATCHES[L], (
            f"bucket {L} batch profile {profile}, expected "
            f"{EXPECTED_CURRICULUM_BATCHES[L]}"
        )
        sizes.extend(profile)

    # The headline numbers, stated as the register states them.
    assert len(sizes) == 18, f"expected 18 batches per epoch, got {len(sizes)}"
    assert statistics.median(sizes) == 256, f"median batch size {statistics.median(sizes)}"
    assert min(sizes) == 10, f"smallest batch is {min(sizes)}, expected 10"
    assert sum(1 for n in sizes if n < 32) == 1, (
        f"{sum(1 for n in sizes if n < 32)} batches under 32, expected exactly 1"
    )
    rows = sum(L * EXPECTED_CURRICULUM[L] for L in curriculum)
    assert rows == 10726, f"per-epoch exposure is {rows} visit-rows, expected 10726"

    # NO SHORT PATIENT IN THE BUCKET, by content rather than by arithmetic. The
    # census cannot see a padded short patient swapped in for a qualifying one,
    # and the `>= L` restriction is the one line D20 adds to HealthGym's own
    # `slice_by_len`, so it gets its own evidence: a short patient's WHOLE record
    # must not appear as the opening timesteps of any bucket row, at any padding
    # length. Checked for every short patient against every row, by fingerprint
    # rather than pairwise, since the pairwise tensor runs to 140M elements at
    # L=20. Byte identity is stricter than torch.equal on -0.0 and NaN, neither
    # of which the encoder emits; mutant (d) below confirms it still fires.
    probed = 0
    for L, loader in loaders.items():
        stacked = loader.dataset.tensors[0]
        short = [i for i, s in enumerate(sequences) if int(s.shape[0]) < L]
        assert len(short) == 1370 - EXPECTED_CURRICULUM[L], (
            f"{len(short)} sequences are shorter than {L}, census implies "
            f"{1370 - EXPECTED_CURRICULUM[L]}"
        )
        if not short:
            continue
        openings = {}
        for m in sorted({int(sequences[i].shape[0]) for i in short}):
            for row in range(stacked.shape[0]):
                key = stacked[row, :m, :].contiguous().numpy().tobytes()
                openings.setdefault(key, row)
        for i in short:
            record = sequences[i].contiguous().numpy().tobytes()
            assert record not in openings, (
                f"patient {i} has {int(sequences[i].shape[0])} visits, fewer than "
                f"{L}, but their whole record opens row {openings[record]} of "
                f"bucket {L}; the >= L restriction is not being applied and they "
                f"were padded up to length"
            )
            probed += 1

    # PREFIX FIDELITY. `stacked` is read straight off the dataset rather than
    # from the shuffled loader, so row order is the construction order and can be
    # re-derived here by a path that shares no line with the implementation.
    # torch.equal, not allclose: a prefix is the same bytes, not nearby ones.
    for L, loader in loaders.items():
        stacked = loader.dataset.tensors[0]
        qualified = [i for i, s in enumerate(sequences) if int(s.shape[0]) >= L]
        assert len(qualified) == EXPECTED_CURRICULUM[L], (
            f"{len(qualified)} sequences have >= {L} visits, census says "
            f"{EXPECTED_CURRICULUM[L]}"
        )
        reference = torch.stack([sequences[i][:L] for i in qualified])
        assert stacked.shape == reference.shape, (
            f"bucket {L} is {tuple(stacked.shape)}, the first {L} visits of its "
            f"{len(qualified)} patients are {tuple(reference.shape)}"
        )
        assert torch.equal(stacked, reference), (
            f"bucket {L} is not the first {L} visits of the patients with at "
            f"least {L}: {int((stacked != reference).any(dim=-1).any(dim=-1).sum())} "
            f"of {stacked.shape[0]} rows differ. It is some other slice of the "
            f"record, or a different patient set in the same order"
        )

        # ... and positionally identical is not the same claim as content
        # identical: were the construction order itself wrong, the re-derivation
        # above could reproduce the same wrong order. Re-check a spread sample by
        # content alone, against the whole cohort.
        sample = qualified[:: max(1, len(qualified) // 20)][:20]
        for i in sample:
            row = int(qualified.index(i))
            matches = bool(torch.equal(stacked[row], sequences[i][:L]))
            assert matches, f"bucket {L} row {row} is not patient {i}'s first {L} visits"
            if int(sequences[i].shape[0]) > L:
                # The suffix of a longer patient must NOT be what is stored --
                # otherwise this bucket is a model of end-of-record ALS and the
                # assertion above would be satisfied by coincidence of a
                # patient whose record happens not to change.
                suffix = sequences[i][-L:]
                if not torch.equal(suffix, sequences[i][:L]):
                    assert not torch.equal(stacked[row], suffix), (
                        f"bucket {L} row {row} holds patient {i}'s LAST {L} "
                        f"visits, not their first"
                    )

    # The generator is seeded, so an epoch's batch composition is reproducible
    # and Run B can be re-run. Without `generator=`, DataLoader falls back to the
    # global RNG and the two constructions below would disagree -- and nothing
    # above would notice, every assertion so far being order-blind.
    def first_batch(seed):
        loaders = make_curriculum_loaders(sequences, curriculum, batch_size=256, seed=seed)
        return next(iter(loaders[1]))[0]

    assert torch.equal(first_batch(42), first_batch(42)), (
        "two loaders built with seed=42 shuffle differently; the DataLoader is "
        "not reading the seeded generator"
    )
    assert not torch.equal(first_batch(42), first_batch(7)), (
        "seed=42 and seed=7 shuffle identically; the seed is not reaching the "
        "shuffle, so the assertion above is vacuous"
    )

    # A silently-empty bucket is a curriculum stage that trains on nothing while
    # the epoch count says it did, so it must raise. HealthGym's own
    # [10, 20, 30, 40, 50, 60] is one of these on this cohort: nobody has 40
    # visits. So is every non-positive length -- `sequence[:0]` stacks perfectly
    # happily into a (n, 0, 172) tensor that trains on no timestep at all.
    longest = max(int(s.shape[0]) for s in sequences)
    assert longest == 31, f"longest record is {longest} visits, expected 31"
    for bad in ((), [], (0,), (-1,), (1, 2, 0), (1, -4), (32,), (1, 2, 40),
                (10, 20, 30, 40, 50, 60)):
        try:
            make_curriculum_loaders(sequences, bad, batch_size=256, seed=42)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"make_curriculum_loaders accepted curriculum {bad!r}; it "
                f"produces a stage that trains on nothing"
            )

    print(
        f"check_curriculum_loaders: OK ({len(loaders)} buckets, {len(sizes)} "
        f"batches/epoch, median {statistics.median(sizes):.0f}, min {min(sizes)}, "
        f"{sum(1 for n in sizes if n < 32)} under 32, {rows} visit-rows; prefix "
        f"fidelity bit-exact on all {sum(census.values())} bucket rows, "
        f"{probed} short patients searched for by content and absent)"
    )


#: DEVIATION D20, balanced schedule. The curriculum Run E trains on: twelve
#: lengths spanning the cohort rather than six, which the proportional schedule
#: could not afford (each extra length is another bucket whose batch count is
#: proportional to its size, so adding long lengths barely moves the weighting)
#: and the balanced one can, every length costing exactly one step.
BALANCED_CURRICULUM = (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20)

#: The realised batch sizes at batch_size=256, batches_per_bucket=1: one batch
#: per length, of min(256, N(>=L)) patients. Hardcoded to be re-derived below
#: from EXPECTED_BUCKETS *and* from the loaders built on the real cohort, so a
#: hand-edit of any one of the three is caught rather than propagated.
EXPECTED_BALANCED_BATCHES = [256, 256, 256, 256, 256, 256, 216, 148, 107, 73, 51, 32]

#: Epochs simulated when checking that the sampler starves nobody. Bucket 1 is
#: 1370 patients drawn 256 at a time, so a cycle takes ceil(1370/256) = 6 epochs;
#: 10 gives that room and then some.
BALANCE_SIMULATED_EPOCHS = 10


def _simulate_balanced_draws(loaders, curriculum, counts, sizes, epochs):
    """Index-level simulation of `epochs` epochs of the balanced sampler.

    Shared by `check_curriculum_balance` (equal counts) and
    `check_curriculum_sqrt_weighting` (counts that vary by length) so that both
    schedules are held to the identical two properties, and neither can drift
    into a weaker version of them:

    * WITHIN an epoch no index is drawn twice -- a repeat means the batch is
      smaller than it looks and the critic sees the same patient twice in one
      Wasserstein estimate;
    * ACROSS epochs every index is drawn, in exactly ceil(N / draws-per-epoch)
      epochs. Independent per-epoch resampling satisfies every count and size
      assertion elsewhere while leaving 13% of bucket 1 unseen after ten epochs,
      so coverage has to be simulated rather than argued from the batch counts.

    `loaders[L].batch_sampler` is the object DataLoader itself iterates; that the
    indices it yields are the rows the loader returns is asserted by the caller
    rather than assumed here. Returns {length: epochs to full coverage}.
    """
    epochs_to_cover = {}
    for L in curriculum:
        sampler = loaders[L].batch_sampler
        n = len(loaders[L].dataset)
        per_epoch = counts[L] * sizes[L]
        seen, epoch_draws = set(), []
        covered_at = None
        for epoch in range(epochs):
            batches = [list(batch) for batch in sampler]
            assert len(batches) == counts[L], (
                f"bucket {L} epoch {epoch + 1}: sampler yielded {len(batches)} "
                f"batches, expected {counts[L]}"
            )
            drawn_sizes = [len(batch) for batch in batches]
            assert drawn_sizes == [sizes[L]] * counts[L], (
                f"bucket {L} epoch {epoch + 1}: batch sizes {drawn_sizes}, "
                f"expected {[sizes[L]] * counts[L]}"
            )
            drawn = [index for batch in batches for index in batch]
            assert len(drawn) == per_epoch, (
                f"bucket {L} epoch {epoch + 1}: drew {len(drawn)} patients, "
                f"expected {per_epoch}"
            )
            assert all(0 <= index < n for index in drawn), (
                f"bucket {L} epoch {epoch + 1}: index out of range for a bucket of {n}"
            )
            repeats = len(drawn) - len(set(drawn))
            assert repeats == 0, (
                f"bucket {L} epoch {epoch + 1}: {repeats} of {len(drawn)} draws "
                f"are repeats of a patient already drawn this epoch. The sampler "
                f"is drawing with replacement, so the batch is smaller than it "
                f"looks and the critic sees the same patient twice"
            )
            seen |= set(drawn)
            epoch_draws.append(drawn)
            if covered_at is None and len(seen) == n:
                covered_at = epoch + 1
        starved = n - len(seen)
        assert starved == 0, (
            f"bucket {L}: {starved} of {n} patients were never drawn in {epochs} "
            f"epochs ({per_epoch} draws/epoch). The sampler is not walking a "
            f"reshuffled cycle -- either it resamples independently each epoch, "
            f"or it never reshuffles at all"
        )
        if n > per_epoch:
            assert epoch_draws[0] != epoch_draws[1], (
                f"bucket {L} drew the identical {len(epoch_draws[0])} patients in "
                f"epochs 1 and 2 out of {n}; the pool is never reshuffled"
            )
        epochs_to_cover[L] = covered_at
        expected_cover = -(-n // per_epoch)
        assert covered_at == expected_cover, (
            f"bucket {L} took {covered_at} epochs to draw all {n} patients; a "
            f"shuffled cycle of {per_epoch} per epoch covers it in exactly "
            f"{expected_cover}"
        )
    return epochs_to_cover


def check_curriculum_balance() -> None:
    """DEVIATION D20, balanced schedule: every curriculum length contributes the
    same number of gradient steps per epoch.

    `check_curriculum_loaders` pins the proportional schedule, which is
    length-*imbalanced* by construction: bucket L yields ceil(N(>=L)/256)
    batches, N(>=L) is a survival function, and on (1, 2, 4, 8, 16, 20) that is
    [6, 5, 3, 2, 1, 1] -- 11 of 18 steps per epoch (61%) taken on sequences of
    at most two visits, against 10% under exact-length bucketing. Run C measured
    the consequence against Run A: statics and categoricals improved (Weight KS
    0.396 -> 0.321, dispersion 2.7x -> 1.6x, mean TVD 0.210 -> 0.167) while
    ALSFRS-R progression regressed (slope 59% -> 36% of real, total-score drop
    41% -> 28%).

    `batches_per_bucket=k` restores the property HealthGym's own curriculum has
    by construction -- 300 ART patients at each of six lengths, batch_size=256,
    drop_last=True, exactly one batch per length per epoch -- so this check
    pins the balanced schedule the same way, and additionally pins the two
    properties a batch-count assertion cannot see:

    * the sampler must change only HOW MUCH is drawn from a bucket, never WHAT
      is in it, so prefix fidelity is re-asserted bit-exactly against a
      re-derivation and the balanced bucket tensors are compared byte-for-byte
      against the unbalanced ones;
    * drawing 256 of 1,370 per epoch is only acceptable because the draws walk a
      shuffled cycle. Independent per-epoch resampling passes every count and
      size assertion here while leaving each patient of bucket 1 unseen after
      ten epochs with probability 0.81^10 = 13%, so coverage and within-epoch
      distinctness are simulated over `BALANCE_SIMULATED_EPOCHS` epochs at the
      index level.
    """
    from timehealthgan.baselines.healthgym_data import make_curriculum_loaders
    from timehealthgan.baselines.healthgym_schema import build_layout, encode_dataset

    # N(>=L) re-derived from the exact-length census, then checked against the
    # pinned profile. Loud, because the pinned list is a human's arithmetic.
    tails = {
        L: sum(n for length, n in EXPECTED_BUCKETS.items() if length >= L)
        for L in BALANCED_CURRICULUM
    }
    derived = [min(256, tails[L]) for L in BALANCED_CURRICULUM]
    if derived != EXPECTED_BALANCED_BATCHES:
        disagreements = [
            f"L={L}: N(>=L)={tails[L]}, so min(256, N)={got}, but "
            f"EXPECTED_BALANCED_BATCHES says {want}"
            for L, got, want in zip(BALANCED_CURRICULUM, derived, EXPECTED_BALANCED_BATCHES)
            if got != want
        ]
        raise AssertionError(
            "EXPECTED_BALANCED_BATCHES disagrees with the survival function of "
            "the exact-length census EXPECTED_BUCKETS:\n  "
            + "\n  ".join(disagreements)
            + f"\n  derived  {derived}\n  expected {EXPECTED_BALANCED_BATCHES}"
        )

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    sequences, _ = encode_dataset(ds, layout)

    loaders = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=256, seed=42, batches_per_bucket=1
    )
    assert sorted(loaders) == sorted(BALANCED_CURRICULUM), (
        f"loaders are keyed {sorted(loaders)}, curriculum is {sorted(BALANCED_CURRICULUM)}"
    )

    # The census ties the pinned arithmetic to the cohort actually on disk: the
    # bucket sizes are what the loaders hold, not what the table remembers.
    census = {L: len(loader.dataset) for L, loader in loaders.items()}
    assert census == tails, (
        f"curriculum census drifted from the exact-length survival function:\n"
        f"  got      {census}\n  expected {tails}"
    )

    # (1) ONE BATCH PER LENGTH, (2) OF THE SIZE THE ARITHMETIC SAYS, (3) NONE
    # UNDER 32. Realised by iterating, not by len(): `len(loader)` is the
    # sampler's own claim about itself and would agree with a sampler that
    # yields something else entirely.
    realised = []
    for L in BALANCED_CURRICULUM:
        loader = loaders[L]
        assert len(loader) == 1, f"bucket {L} reports len(loader)={len(loader)}, expected 1"
        profile = []
        for x, lengths in loader:
            assert x.shape[1] == L, f"bucket {L} yielded sequences of length {x.shape[1]}"
            assert x.shape[2] == layout.total_dim
            assert (lengths == L).all(), f"bucket {L} labelled a sequence {lengths.tolist()}"
            profile.append(int(x.shape[0]))
        assert len(profile) == 1, (
            f"bucket {L} yielded {len(profile)} batches {profile} in one epoch, "
            f"expected exactly 1; batches_per_bucket is not being honoured"
        )
        realised.extend(profile)

    assert len(realised) == len(BALANCED_CURRICULUM), (
        f"expected {len(BALANCED_CURRICULUM)} batches per epoch, one per "
        f"curriculum length, got {len(realised)}"
    )
    assert realised == EXPECTED_BALANCED_BATCHES, (
        f"balanced batch profile drifted:\n  got      {realised}\n"
        f"  expected {EXPECTED_BALANCED_BATCHES}"
    )
    under = [n for n in realised if n < 32]
    assert not under, (
        f"{len(under)} batches under 32 patients ({under}); the balanced "
        f"schedule is supposed to leave the critic no starved update"
    )

    # (4) PREFIX FIDELITY, unchanged and bit-exact. A balanced sampler must not
    # change what is in a bucket, only how much of it is drawn, so this is the
    # same assertion check_curriculum_loaders makes, re-derived by a path that
    # shares no line with the implementation...
    for L, loader in loaders.items():
        stacked = loader.dataset.tensors[0]
        qualified = [i for i, s in enumerate(sequences) if int(s.shape[0]) >= L]
        assert len(qualified) == tails[L], (
            f"{len(qualified)} sequences have >= {L} visits, census says {tails[L]}"
        )
        reference = torch.stack([sequences[i][:L] for i in qualified])
        assert stacked.shape == reference.shape, (
            f"bucket {L} is {tuple(stacked.shape)}, the first {L} visits of its "
            f"{len(qualified)} patients are {tuple(reference.shape)}"
        )
        assert torch.equal(stacked, reference), (
            f"bucket {L} is not the first {L} visits of the patients with at "
            f"least {L}: "
            f"{int((stacked != reference).any(dim=-1).any(dim=-1).sum())} of "
            f"{stacked.shape[0]} rows differ"
        )
        if L < max(BALANCED_CURRICULUM):
            longer = [i for i in qualified if int(sequences[i].shape[0]) > L]
            row = qualified.index(longer[len(longer) // 2])
            suffix = sequences[qualified[row]][-L:]
            if not torch.equal(suffix, sequences[qualified[row]][:L]):
                assert not torch.equal(stacked[row], suffix), (
                    f"bucket {L} row {row} holds that patient's LAST {L} visits"
                )

    # ... and byte-identical to the buckets the unbalanced loader builds, which
    # is the sharper statement of the same thing: the ONLY difference between
    # the two schedules must be the sampler.
    unbalanced = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=256, seed=42
    )
    for L in BALANCED_CURRICULUM:
        for name, index in (("sequences", 0), ("lengths", 1)):
            balanced_bytes = loaders[L].dataset.tensors[index].contiguous().numpy().tobytes()
            plain_bytes = unbalanced[L].dataset.tensors[index].contiguous().numpy().tobytes()
            assert balanced_bytes == plain_bytes, (
                f"bucket {L}: batches_per_bucket changed the bucket's {name} "
                f"tensor, not just how much of it is drawn"
            )
    # and the unbalanced schedule must still be the imbalanced one, or the
    # comparison above is between two identical things and proves nothing.
    plain_counts = [len(unbalanced[L]) for L in BALANCED_CURRICULUM]
    assert plain_counts != [1] * len(BALANCED_CURRICULUM), (
        f"batches_per_bucket=None already yields one batch per bucket "
        f"({plain_counts}); the balanced schedule is indistinguishable from the "
        f"proportional one and this check cannot see the argument working"
    )
    assert sum(plain_counts) > len(BALANCED_CURRICULUM), sum(plain_counts)

    # (5) NOBODY IS STARVED, AND NOBODY IS DRAWN TWICE IN AN EPOCH. At the index
    # level, on a fresh set of loaders, over BALANCE_SIMULATED_EPOCHS epochs.
    simulated = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=256, seed=42, batches_per_bucket=1
    )
    epochs_to_cover = _simulate_balanced_draws(
        simulated,
        BALANCED_CURRICULUM,
        counts={L: 1 for L in BALANCED_CURRICULUM},
        sizes=dict(zip(BALANCED_CURRICULUM, EXPECTED_BALANCED_BATCHES)),
        epochs=BALANCE_SIMULATED_EPOCHS,
    )

    # The indices above are only evidence about training if they are the indices
    # the DataLoader hands the training loop. Two loaders on the same seed: one
    # iterated as data, one as indices.
    by_data = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=256, seed=42, batches_per_bucket=1
    )
    by_index = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=256, seed=42, batches_per_bucket=1
    )
    for L in BALANCED_CURRICULUM:
        batch = next(iter(by_data[L]))[0]
        indices = next(iter(by_index[L].batch_sampler))
        rows = by_index[L].dataset.tensors[0][torch.as_tensor(indices)]
        assert torch.equal(batch, rows), (
            f"bucket {L}: the rows the DataLoader yielded are not the rows the "
            f"batch sampler selected, so the index-level evidence above says "
            f"nothing about what the critic is trained on"
        )

    # (6) DETERMINISM. Same seed, same epoch-1 draw; different seed, different.
    def first_epoch(seed):
        built = make_curriculum_loaders(
            sequences, BALANCED_CURRICULUM, batch_size=256, seed=seed, batches_per_bucket=1
        )
        return {L: next(iter(built[L]))[0] for L in BALANCED_CURRICULUM}

    same_a, same_b, other = first_epoch(42), first_epoch(42), first_epoch(7)
    for L in BALANCED_CURRICULUM:
        assert torch.equal(same_a[L], same_b[L]), (
            f"bucket {L}: two loaders built with seed=42 drew different epoch-1 "
            f"batches; the balanced sampler is not reading the seeded generator"
        )
    differing = [L for L in BALANCED_CURRICULUM if not torch.equal(same_a[L], other[L])]
    assert differing, (
        "seed=42 and seed=7 drew identical epoch-1 batches in every bucket; the "
        "seed does not reach the balanced sampler, so the assertion above is vacuous"
    )
    # Buckets 10..20 are drawn whole (batch size == N), so only their ORDER can
    # differ; the buckets that are sampled must differ in membership too.
    for L in [L for L in BALANCED_CURRICULUM if census[L] > 256]:
        assert not torch.equal(same_a[L], other[L]), (
            f"bucket {L} holds {census[L]} patients and 256 are drawn, yet seed 7 "
            f"drew exactly what seed 42 drew"
        )

    # A bucket cannot supply more distinct patients than it holds, and a bucket
    # that yields no batch is a stage that trains on nothing. Both must raise
    # rather than quietly shrink a batch or skip a length.
    for bad in (0, -1, 2, 3):
        try:
            make_curriculum_loaders(
                sequences, BALANCED_CURRICULUM, batch_size=256, seed=42,
                batches_per_bucket=bad,
            )
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"make_curriculum_loaders accepted batches_per_bucket={bad}; at "
                f"batch_size=256 the 32-patient bucket cannot supply it without "
                f"replacement"
            )
    # ... but a k the buckets CAN supply must work, or the guard above is just
    # refusing everything.
    small = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=16, seed=42, batches_per_bucket=2
    )
    small_profile = [[int(x.shape[0]) for x, _ in small[L]] for L in BALANCED_CURRICULUM]
    assert small_profile == [[16, 16]] * len(BALANCED_CURRICULUM), small_profile

    print(
        f"check_curriculum_balance: OK ({len(loaders)} lengths, "
        f"{len(realised)} batches/epoch, one per length, sizes {realised}, "
        f"min {min(realised)}, 0 under 32, "
        f"{sum(L * n for L, n in zip(BALANCED_CURRICULUM, realised))} visit-rows/epoch; "
        f"prefix fidelity bit-exact and buckets byte-identical to the "
        f"proportional schedule's {sum(plain_counts)}-batch epoch; over "
        f"{BALANCE_SIMULATED_EPOCHS} epochs no patient drawn twice in an epoch "
        f"and every bucket fully covered in "
        f"{max(epochs_to_cover.values())} epochs or fewer)"
    )


#: DEVIATION D20, sqrt schedule. The temperature-0.5 point between the
#: proportional schedule (temperature 1) and the uniform one (temperature 0),
#: which are the two arms already measured; this is the third, Run G's.
SQRT_TOTAL_BATCHES = 24

#: `sqrt_weighted_batches(sequences, BALANCED_CURRICULUM, 24)` -- the weighting
#: alone, before any question of whether a bucket can supply it. 24 batches, 9 of
#: them (37.5%) at L >= 8, between the proportional 28.6% and the uniform 58.3%.
EXPECTED_SQRT_TARGET = [4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1]

#: The same call with batch_size=256, i.e. each count capped at the batches its
#: bucket can supply without replacement inside one epoch. FOUR of the twelve are
#: capped, which is why this is not the list above; 20 batches, 7 (35.0%) at
#: L >= 8. Every batch size is unchanged from EXPECTED_BALANCED_BATCHES, so the
#: critic sees exactly Run E's batch sizes and only the step counts differ.
EXPECTED_SQRT_COUNTS = [4, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1]

#: The lengths where capacity binds. Pinned by name because the whole argument
#: for Run G being a weighting experiment rather than a batch-size experiment is
#: that these four lose STEPS and keep their batch size.
SQRT_CAPPED_LENGTHS = (4, 6, 8, 10)

#: A SECOND budget, and the counts it must produce. At 24 batches every scaled
#: target rounds to at least one, so the floor of 1 never binds and
#: `total_batches` is only ever seen at one value -- a weighting that ignored its
#: argument, or that dropped the floor and gave the four longest buckets zero
#: batches each, would satisfy every assertion made at 24. Ten is below the point
#: where the floor bites (L=14, 16, 18 and 20 all scale to under 0.5), so this
#: pair is what makes those two properties observable at all.
SQRT_FLOOR_PROBE_TOTAL = 10
EXPECTED_SQRT_FLOOR_PROBE = [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]


def check_curriculum_sqrt_weighting() -> None:
    """DEVIATION D20, sqrt schedule: batches per curriculum length proportional
    to sqrt(N(>=L)), the temperature-0.5 compromise between the proportional and
    uniform schedules the other two arms train on.

    `check_curriculum_loaders` pins temperature 1 and `check_curriculum_balance`
    pins temperature 0. Those two arms bracket the trade the revision reports --
    proportional gives 22% of steps to L >= 8, an ALSFRS-R slope at 36% of real
    and Weight dispersion 1.6x; uniform gives 58%, 79% and 0.6x -- so the
    schedule worth measuring is between them, and this check pins it.

    Three properties the arithmetic alone does not show, and the reason this is
    a check rather than a comment:

    * the weighting is a CHOICE, not a reconstruction. Every ART patient
      contributes to all six of HealthGym's lengths, so proportional, uniform and
      sqrt coincide on their cohort and their code takes no position between
      them. Nothing below should be read as pinning "the faithful" schedule.
    * the sqrt weighting cannot be run as derived. `BalancedBatchSampler` draws
      k batches of min(256, N) without replacement inside an epoch, so a bucket
      supplies at most floor(N / min(256, N)) of them, and four of the twelve
      lengths want more than they hold. The refusal is asserted here as
      executable evidence, per length, because "shrink the batch to fit" is the
      tempting repair and it would silently make Run G a batch-size experiment.
    * "between the endpoints" is an aggregate property, not a per-length one.
      Temperature interpolation is not monotone coordinate by coordinate, and
      both counterexamples on this cohort are pinned below so that a later
      "tidy-up" cannot quietly assert something false.
    """
    import math

    from timehealthgan.baselines.healthgym_data import (
        make_curriculum_loaders,
        sqrt_weighted_batches,
    )
    from timehealthgan.baselines.healthgym_schema import build_layout, encode_dataset

    # (0) THE PINNED COUNTS, RE-DERIVED. From the exact-length census rather than
    # from the cohort, by a path that shares no line with the implementation, so
    # a hand-edit of either list is caught rather than propagated.
    tails = {
        L: sum(n for length, n in EXPECTED_BUCKETS.items() if length >= L)
        for L in BALANCED_CURRICULUM
    }
    roots = {L: math.sqrt(tails[L]) for L in BALANCED_CURRICULUM}
    total_root = sum(roots.values())
    derived_target = [
        max(1, round(SQRT_TOTAL_BATCHES * roots[L] / total_root))
        for L in BALANCED_CURRICULUM
    ]
    if derived_target != EXPECTED_SQRT_TARGET:
        raise AssertionError(
            "EXPECTED_SQRT_TARGET disagrees with sqrt(N(>=L)) re-derived from "
            "the exact-length census EXPECTED_BUCKETS:\n"
            + "\n".join(
                f"  L={L}: N={tails[L]}, sqrt={roots[L]:.4f}, "
                f"{SQRT_TOTAL_BATCHES} * {roots[L]:.4f} / {total_root:.4f} = "
                f"{SQRT_TOTAL_BATCHES * roots[L] / total_root:.4f} -> {got}, "
                f"but EXPECTED_SQRT_TARGET says {want}"
                for L, got, want in zip(
                    BALANCED_CURRICULUM, derived_target, EXPECTED_SQRT_TARGET
                )
                if got != want
            )
            + f"\n  derived  {derived_target}\n  expected {EXPECTED_SQRT_TARGET}"
        )
    capacity = {L: tails[L] // min(256, tails[L]) for L in BALANCED_CURRICULUM}
    derived_counts = [
        min(target, capacity[L])
        for L, target in zip(BALANCED_CURRICULUM, EXPECTED_SQRT_TARGET)
    ]
    assert derived_counts == EXPECTED_SQRT_COUNTS, (
        f"EXPECTED_SQRT_COUNTS is not EXPECTED_SQRT_TARGET capped at each "
        f"bucket's without-replacement capacity {[capacity[L] for L in BALANCED_CURRICULUM]}:"
        f"\n  derived  {derived_counts}\n  expected {EXPECTED_SQRT_COUNTS}"
    )
    capped = tuple(
        L for L, target in zip(BALANCED_CURRICULUM, EXPECTED_SQRT_TARGET)
        if capacity[L] < target
    )
    assert capped == SQRT_CAPPED_LENGTHS, (
        f"capacity binds at lengths {capped}, SQRT_CAPPED_LENGTHS says "
        f"{SQRT_CAPPED_LENGTHS}"
    )

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    sequences, _ = encode_dataset(ds, layout)

    # (1) THE WEIGHTING ITSELF, on the real cohort.
    target = sqrt_weighted_batches(sequences, BALANCED_CURRICULUM, SQRT_TOTAL_BATCHES)
    assert sorted(target) == sorted(BALANCED_CURRICULUM), (
        f"sqrt_weighted_batches keyed {sorted(target)}, curriculum is "
        f"{sorted(BALANCED_CURRICULUM)}"
    )
    target_list = [target[L] for L in BALANCED_CURRICULUM]
    assert target_list == EXPECTED_SQRT_TARGET, (
        f"sqrt weighting drifted:\n  got      {target_list}\n"
        f"  expected {EXPECTED_SQRT_TARGET}"
    )
    assert sum(target_list) == SQRT_TOTAL_BATCHES, (
        f"the sqrt target totals {sum(target_list)} batches, not the requested "
        f"{SQRT_TOTAL_BATCHES}; the floor of 1 or the rounding has started to bite"
    )
    long_target = sum(
        n for L, n in zip(BALANCED_CURRICULUM, EXPECTED_SQRT_TARGET) if L >= 8
    )
    assert long_target == 9, long_target

    # THE BUDGET IS READ, AND THE FLOOR IS REAL. Both are invisible at 24
    # batches: every scaled target there rounds to 1 or more, so a
    # `sqrt_weighted_batches` that ignored `total_batches` and one that dropped
    # the max(1, ...) would both return EXPECTED_SQRT_TARGET and pass everything
    # above. At 10 the four longest buckets scale to 0.461, 0.381, 0.319 and
    # 0.252, which is where a missing floor becomes four curriculum stages that
    # train on nothing.
    zeroed = [
        L for L in BALANCED_CURRICULUM
        if round(SQRT_FLOOR_PROBE_TOTAL * roots[L] / total_root) == 0
    ]
    assert zeroed == [14, 16, 18, 20], (
        f"at total_batches={SQRT_FLOOR_PROBE_TOTAL} the buckets rounding to zero "
        f"are {zeroed}, not [14, 16, 18, 20]; this probe no longer exercises the "
        f"floor and the mutation it is here to catch would pass"
    )
    probe = sqrt_weighted_batches(
        sequences, BALANCED_CURRICULUM, SQRT_FLOOR_PROBE_TOTAL
    )
    probe_list = [probe[L] for L in BALANCED_CURRICULUM]
    assert probe_list == EXPECTED_SQRT_FLOOR_PROBE, (
        f"at total_batches={SQRT_FLOOR_PROBE_TOTAL} the weighting returned\n"
        f"  got      {probe_list}\n  expected {EXPECTED_SQRT_FLOOR_PROBE}\n"
        f"Either the budget is not being read (the {SQRT_TOTAL_BATCHES}-batch "
        f"answer is {EXPECTED_SQRT_TARGET}) or lengths {zeroed} were given zero "
        f"batches, which is four curriculum stages that train on nothing"
    )
    assert min(probe.values()) >= 1, probe
    assert probe_list != EXPECTED_SQRT_TARGET, probe_list

    counts = sqrt_weighted_batches(
        sequences, BALANCED_CURRICULUM, SQRT_TOTAL_BATCHES, batch_size=256
    )
    count_list = [counts[L] for L in BALANCED_CURRICULUM]
    assert count_list == EXPECTED_SQRT_COUNTS, (
        f"capped sqrt weighting drifted:\n  got      {count_list}\n"
        f"  expected {EXPECTED_SQRT_COUNTS}"
    )
    long_steps = sum(n for L, n in zip(BALANCED_CURRICULUM, count_list) if L >= 8)
    long_share = long_steps / sum(count_list)

    # The weighting must be a weighting: a rule that happens to return uniform,
    # or the proportional counts, would satisfy the per-length bounds in (6)
    # while measuring nothing new.
    proportional = [-(-tails[L] // 256) for L in BALANCED_CURRICULUM]
    assert count_list != [1] * len(BALANCED_CURRICULUM), (
        f"the sqrt schedule IS the uniform one ({count_list}); Run G and Run E "
        f"would train the same arm"
    )
    assert count_list != proportional, (
        f"the sqrt schedule IS the proportional one ({count_list}); Run G and "
        f"Run C would train the same arm"
    )

    # (2) THE UNCAPPED TARGET IS REFUSED, per length. Three of the four capped
    # buckets want more full 256-batches than they hold; bucket 10 holds 216, so
    # its single batch already is the whole bucket. Asserted one length at a time
    # because a whole-curriculum raise proves only that SOMETHING was refused.
    try:
        make_curriculum_loaders(
            sequences, BALANCED_CURRICULUM, batch_size=256, seed=42,
            batches_per_bucket=target,
        )
    except ValueError as error:
        assert "without replacement" in str(error), (
            f"the uncapped sqrt target was refused, but not for the capacity "
            f"reason: {error}"
        )
    else:
        raise AssertionError(
            f"make_curriculum_loaders accepted the uncapped sqrt target "
            f"{target_list} at batch_size=256. Lengths {SQRT_CAPPED_LENGTHS} "
            f"cannot supply it without replacement, so either the sampler is "
            f"now drawing with replacement or it silently shrank a batch"
        )
    for L in BALANCED_CURRICULUM:
        one = {L: target[L]}
        try:
            make_curriculum_loaders(
                sequences, (L,), batch_size=256, seed=42, batches_per_bucket=one
            )
        except ValueError:
            assert L in SQRT_CAPPED_LENGTHS, (
                f"length {L} holds {tails[L]} patients and was refused "
                f"{target[L]} batch(es) of {min(256, tails[L])}, which fits; the "
                f"guard is refusing more than capacity"
            )
        else:
            assert L not in SQRT_CAPPED_LENGTHS, (
                f"length {L} holds {tails[L]} patients but accepted {target[L]} "
                f"batches of {min(256, tails[L])} = "
                f"{target[L] * min(256, tails[L])} distinct draws per epoch"
            )

    # (3) THE REALISED SCHEDULE, again by iterating rather than by len(), which
    # is only the sampler's own claim about itself.
    loaders = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=256, seed=42, batches_per_bucket=counts
    )
    assert sorted(loaders) == sorted(BALANCED_CURRICULUM), (
        f"loaders are keyed {sorted(loaders)}, curriculum is {sorted(BALANCED_CURRICULUM)}"
    )
    census = {L: len(loader.dataset) for L, loader in loaders.items()}
    assert census == tails, (
        f"curriculum census drifted from the exact-length survival function:\n"
        f"  got      {census}\n  expected {tails}"
    )

    realised_counts, realised_sizes = [], []
    for L in BALANCED_CURRICULUM:
        loader = loaders[L]
        assert len(loader) == counts[L], (
            f"bucket {L} reports len(loader)={len(loader)}, expected {counts[L]}"
        )
        profile = []
        for x, lengths in loader:
            assert x.shape[1] == L, f"bucket {L} yielded sequences of length {x.shape[1]}"
            assert x.shape[2] == layout.total_dim
            assert (lengths == L).all(), f"bucket {L} labelled a sequence {lengths.tolist()}"
            profile.append(int(x.shape[0]))
        assert len(profile) == counts[L], (
            f"bucket {L} yielded {len(profile)} batches {profile} in one epoch, "
            f"expected {counts[L]}; the per-length batch counts are not honoured"
        )
        assert len(set(profile)) == 1, (
            f"bucket {L} yielded batches of differing sizes {profile}; the "
            f"balanced sampler is supposed to draw min(256, N) every time"
        )
        realised_counts.append(len(profile))
        realised_sizes.append(profile[0])

    assert realised_counts == EXPECTED_SQRT_COUNTS, (
        f"realised batch counts drifted:\n  got      {realised_counts}\n"
        f"  expected {EXPECTED_SQRT_COUNTS}"
    )
    assert sum(realised_counts) == sum(EXPECTED_SQRT_COUNTS) == 20, sum(realised_counts)
    # The batch SIZES must be exactly Run E's, or the arms differ in what the
    # critic estimates from and the comparison is not about weighting at all.
    assert realised_sizes == EXPECTED_BALANCED_BATCHES, (
        f"batch sizes drifted from the balanced schedule's, so Run G varies the "
        f"critic's batch size as well as the weighting:\n"
        f"  got      {realised_sizes}\n  expected {EXPECTED_BALANCED_BATCHES}"
    )
    assert realised_sizes == [min(256, tails[L]) for L in BALANCED_CURRICULUM]
    under = [n for n in realised_sizes if n < 32]
    assert not under, (
        f"{len(under)} batches under 32 patients ({under}); the balanced sampler "
        f"is supposed to leave the critic no starved update"
    )
    realised_long = sum(
        n for L, n in zip(BALANCED_CURRICULUM, realised_counts) if L >= 8
    )
    assert realised_long == long_steps == 7, (realised_long, long_steps)

    # (4) PREFIX FIDELITY, unchanged and bit-exact. The weighting must change only
    # HOW MANY batches come off a bucket, never what is in it.
    for L, loader in loaders.items():
        stacked = loader.dataset.tensors[0]
        qualified = [i for i, s in enumerate(sequences) if int(s.shape[0]) >= L]
        assert len(qualified) == tails[L], (
            f"{len(qualified)} sequences have >= {L} visits, census says {tails[L]}"
        )
        reference = torch.stack([sequences[i][:L] for i in qualified])
        assert stacked.shape == reference.shape, (
            f"bucket {L} is {tuple(stacked.shape)}, the first {L} visits of its "
            f"{len(qualified)} patients are {tuple(reference.shape)}"
        )
        assert torch.equal(stacked, reference), (
            f"bucket {L} is not the first {L} visits of the patients with at "
            f"least {L}: "
            f"{int((stacked != reference).any(dim=-1).any(dim=-1).sum())} of "
            f"{stacked.shape[0]} rows differ"
        )
        if L < max(BALANCED_CURRICULUM):
            longer = [i for i in qualified if int(sequences[i].shape[0]) > L]
            row = qualified.index(longer[len(longer) // 2])
            suffix = sequences[qualified[row]][-L:]
            if not torch.equal(suffix, sequences[qualified[row]][:L]):
                assert not torch.equal(stacked[row], suffix), (
                    f"bucket {L} row {row} holds that patient's LAST {L} visits"
                )
    # ... and byte-identical to the buckets BOTH other schedules build, which is
    # the sharper statement: across all three arms the ONLY difference is how
    # many batches each bucket contributes.
    for name, other in (
        ("proportional", make_curriculum_loaders(
            sequences, BALANCED_CURRICULUM, batch_size=256, seed=42)),
        ("uniform", make_curriculum_loaders(
            sequences, BALANCED_CURRICULUM, batch_size=256, seed=42, batches_per_bucket=1)),
    ):
        for L in BALANCED_CURRICULUM:
            for what, index in (("sequences", 0), ("lengths", 1)):
                mine = loaders[L].dataset.tensors[index].contiguous().numpy().tobytes()
                theirs = other[L].dataset.tensors[index].contiguous().numpy().tobytes()
                assert mine == theirs, (
                    f"bucket {L}: the sqrt schedule's {what} tensor differs from "
                    f"the {name} schedule's, so the arms differ in their data and "
                    f"not only in their weighting"
                )

    # (5) NOBODY IS STARVED, AND NOBODY IS DRAWN TWICE IN AN EPOCH. The same
    # simulation `check_curriculum_balance` runs, on a fresh set of loaders.
    simulated = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=256, seed=42, batches_per_bucket=counts
    )
    epochs_to_cover = _simulate_balanced_draws(
        simulated,
        BALANCED_CURRICULUM,
        counts=counts,
        sizes=dict(zip(BALANCED_CURRICULUM, EXPECTED_BALANCED_BATCHES)),
        epochs=BALANCE_SIMULATED_EPOCHS,
    )
    # Those indices are evidence about training only if they are the indices the
    # DataLoader hands the training loop.
    by_data = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=256, seed=42, batches_per_bucket=counts
    )
    by_index = make_curriculum_loaders(
        sequences, BALANCED_CURRICULUM, batch_size=256, seed=42, batches_per_bucket=counts
    )
    for L in BALANCED_CURRICULUM:
        for batch, indices in zip(by_data[L], by_index[L].batch_sampler):
            rows = by_index[L].dataset.tensors[0][torch.as_tensor(indices)]
            assert torch.equal(batch[0], rows), (
                f"bucket {L}: the rows the DataLoader yielded are not the rows "
                f"the batch sampler selected, so the index-level evidence above "
                f"says nothing about what the critic is trained on"
            )

    # (6) BETWEEN THE ENDPOINTS -- and exactly where it is not.
    for L, k in zip(BALANCED_CURRICULUM, EXPECTED_SQRT_COUNTS):
        assert 1 <= k <= -(-tails[L] // 256), (
            f"length {L}: the realised sqrt count {k} is outside "
            f"[uniform 1, proportional {-(-tails[L] // 256)}]"
        )
    strictly_inside = [
        L for L, k in zip(BALANCED_CURRICULUM, EXPECTED_SQRT_COUNTS)
        if 1 < k < -(-tails[L] // 256)
    ]
    assert strictly_inside, (
        "no length has a sqrt count strictly between the two endpoints, so the "
        "bounds above are satisfied by copying one of them"
    )
    # The aggregate statement the ablation turns on, on ONE curriculum so the
    # three numbers are comparable. Run C trained the proportional schedule on
    # the six-length curriculum, where the same figure is 4/18 = 22.2%.
    prop_long = sum(n for L, n in zip(BALANCED_CURRICULUM, proportional) if L >= 8)
    shares = (
        prop_long / sum(proportional),
        long_share,
        sum(1 for L in BALANCED_CURRICULUM if L >= 8) / len(BALANCED_CURRICULUM),
    )
    assert shares[0] < shares[1] < shares[2], (
        f"the share of steps at L >= 8 is not monotone in the temperature: "
        f"proportional {shares[0]:.1%}, sqrt {shares[1]:.1%}, uniform "
        f"{shares[2]:.1%}. That ordering is the entire premise of the three-arm "
        f"comparison"
    )
    # The two documented failures of the per-length version of that statement,
    # pinned so a later tidy-up cannot quietly assert something false. First: the
    # UNCAPPED target exceeds BOTH endpoints at L=10, where N=216 < 256 makes the
    # proportional and uniform counts coincide at 1.
    assert tails[10] < 256 and -(-tails[10] // 256) == 1, tails[10]
    assert target[10] == 2, (
        f"the uncapped sqrt target at L=10 is {target[10]}, not 2; the "
        f"non-monotonicity documented in healthgym_data is gone and the "
        f"docstring is now wrong"
    )
    # Second: even before rounding, the exact sqrt SHARE at L=6 is above both the
    # uniform and the proportional share. Temperature interpolation is monotone
    # in the aggregate, not coordinate by coordinate.
    total_tail = sum(tails.values())
    uniform_share = 1 / len(BALANCED_CURRICULUM)
    over = [
        L for L in BALANCED_CURRICULUM
        if roots[L] / total_root > max(uniform_share, tails[L] / total_tail)
    ]
    assert over == [6], (
        f"the exact sqrt shares exceed both endpoints at lengths {over}, not "
        f"[6]; healthgym_data's temperature argument names bucket 6 and would "
        f"need rewriting"
    )

    print(
        f"check_curriculum_sqrt_weighting: OK ({len(loaders)} lengths, "
        f"sqrt target {EXPECTED_SQRT_TARGET} = {SQRT_TOTAL_BATCHES} batches "
        f"({long_target / SQRT_TOTAL_BATCHES:.1%} at L>=8) refused at lengths "
        f"{list(SQRT_CAPPED_LENGTHS)}; realised {realised_counts} = "
        f"{sum(realised_counts)} batches/epoch, sizes {realised_sizes}, min "
        f"{min(realised_sizes)}, 0 under 32, "
        f"{sum(L * n * s for L, n, s in zip(BALANCED_CURRICULUM, realised_counts, realised_sizes))} "
        f"visit-rows/epoch, {long_share:.1%} of steps at L>=8 between "
        f"proportional {shares[0]:.1%} and uniform {shares[2]:.1%}; prefix "
        f"fidelity bit-exact and buckets byte-identical to both other schedules; "
        f"over {BALANCE_SIMULATED_EPOCHS} epochs no patient drawn twice in an "
        f"epoch and every bucket fully covered in "
        f"{max(epochs_to_cover.values())} epochs or fewer)"
    )


def check_static_collapse() -> None:
    """DEVIATION D9: `decode_flat` collapses a per-timestep static block by
    reading TIMESTEP 0, not by averaging it, not by taking its mode, not by
    reading the last visit.

    Nothing else on this branch can see that rule. `check_roundtrip` is blind
    to it because the real cohort's static block is constant across a patient's
    visits by construction (`encode_from_tensors` broadcasts one value), so
    every candidate rule returns the same answer; `check_generate_contract`
    is blind to it because it builds its reference through the same
    `decode_flat`. A reviewer replaced `scaled[:, 0]` / `codes[:, 0]` with a
    mean-plus-modal collapse and with the last timestep, and BOTH mutants
    passed both checks.

    That is not an ordinary coverage gap. D9 is the capability gap under test:
    HealthGym has no static-feature concept and re-emits every static at every
    timestep, and the register's fairness argument is that we apply to the
    generated patient exactly the rule `patient_dfs_to_tensors` applies to the
    real one -- read `patient_df.loc[0]`. A modal or mean collapse would launder
    a drifting generator into a self-consistent patient, hiding the very
    capability gap the baseline is meant to expose, and would FLATTER the
    baseline with every check green.

    So: decode a hand-built flat tensor whose static block deliberately
    disagrees with itself across timesteps, and demand the timestep-0 value.
    """
    import numpy as np

    from timehealthgan.baselines.healthgym_schema import (
        build_layout,
        decode_flat,
        encode_dataset,
    )
    from timehealthgan.baselines.healthgym_v1 import inverse_boxcox_torch

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    sequences, params = encode_dataset(ds, layout)

    static_slots = [s for s in layout.slots if s.temporality == "static"]
    assert len(static_slots) == 28

    # Two real 3-visit patients. Three timesteps is the shortest length at which
    # "first", "last" and "most common" can all disagree, and two patients keep
    # the decode a genuine (n, L, D) batch rather than the n=1 special case.
    ids = [i for i, s in enumerate(sequences) if s.shape[0] == 3][:2]
    assert len(ids) == 2, "cohort has fewer than two 3-visit patients"
    base = torch.stack([sequences[i] for i in ids]).clone()
    assert base.shape == (2, 3, layout.total_dim)

    # Plant disagreement in EVERY static, at timesteps 1 and 2, so that the
    # timestep-0 value is neither the last value nor the modal/mean one:
    #   categorical  codes become [a, b, b] -- mode b, last b, first a
    #   continuous   values become [v, w, w] with w = (v + 0.5) mod 1, so the
    #                mean (v + 2w)/3 is neither v nor w
    drift = base.clone()
    for slot in static_slots:
        if slot.kind == "real":
            first = drift[:, 0, slot.start]
            other = (first + 0.5) % 1.0
            drift[:, 1, slot.start] = other
            drift[:, 2, slot.start] = other
        else:
            assert slot.n_classes >= 2, (
                f"{slot.name} has {slot.n_classes} level(s); rotating it plants nothing"
            )
            first = drift[:, 0, slot.start:slot.end].argmax(dim=-1)
            other = (first + 1) % slot.n_classes
            for step in (1, 2):
                drift[:, step, slot.start:slot.end] = 0.0
                drift[torch.arange(2), step, slot.start + other] = 1.0

    def pinned(source_step) -> torch.Tensor:
        """`drift` with every static block frozen at one timestep's value."""
        out = drift.clone()
        for slot in static_slots:
            block = drift[:, source_step, slot.start:slot.end]
            out[:, :, slot.start:slot.end] = block.unsqueeze(1)
        return out

    def collapsed() -> torch.Tensor:
        """`drift` with every static block frozen at its mean / modal value."""
        out = drift.clone()
        for slot in static_slots:
            if slot.kind == "real":
                out[:, :, slot.start] = drift[:, :, slot.start].mean(dim=1, keepdim=True)
            else:
                mode = drift[:, :, slot.start:slot.end].argmax(dim=-1).mode(dim=1).values
                out[:, :, slot.start:slot.end] = 0.0
                for row in range(out.shape[0]):
                    out[row, :, slot.start + int(mode[row])] = 1.0
        return out

    # Every reference below is CONSTANT across time in its static block, so
    # "first", "last", "mode" and "mean" all agree on it. That is what makes
    # them usable as references even though they are decoded by the same
    # decode_flat: the reference cannot inherit the mutation.
    first_s, first_t = decode_flat(pinned(0), layout, params, ds.features)
    last_s, _ = decode_flat(pinned(2), layout, params, ds.features)
    mid_s, _ = decode_flat(collapsed(), layout, params, ds.features)
    got_s, got_t = decode_flat(drift, layout, params, ds.features)

    assert got_s.shape == (2, layout.n_static)

    # The rule, positively.
    assert torch.equal(got_s, first_s), (
        "decode_flat did not collapse the static block to timestep 0: "
        f"{int((got_s != first_s).sum())} of {got_s.numel()} static values "
        f"differ from the same tensor pinned at timestep 0"
    )
    # Statics must not bleed into the temporal columns; the two tensors differ
    # only in static columns, so their temporal decode must be bit-identical.
    assert torch.equal(got_t, first_t), "the static block moved a temporal column"

    # The rule, negatively -- these are the two mutants, and they must differ in
    # EVERY static column, not merely somewhere.
    for j, feature in enumerate(ds.features.static_features()):
        assert (got_s[:, j] != last_s[:, j]).all(), (
            f"{feature.name}: the timestep-0 collapse is indistinguishable from "
            f"a last-timestep collapse, so this check cannot see the difference"
        )
        assert (got_s[:, j] != mid_s[:, j]).all(), (
            f"{feature.name}: the timestep-0 collapse is indistinguishable from "
            f"a mean/modal collapse, so this check cannot see the difference"
        )

    # An independent positive value for every static, computed without
    # decode_flat: the categorical code read straight off timestep 0, and the
    # continuous value pushed through the inverse Box-Cox and the datamodule's
    # own scaler by hand.
    static_group = ds.features.static_features()
    for slot in static_slots:
        if slot.kind != "real":
            want = drift[:, 0, slot.start:slot.end].argmax(dim=-1).float()
            assert torch.equal(got_s[:, slot.ds_index], want), (
                f"{slot.name}: decoded codes {got_s[:, slot.ds_index].tolist()} "
                f"!= timestep-0 codes {want.tolist()}"
            )
        else:
            p = params[slot.name]
            raw = inverse_boxcox_torch(
                drift[:, 0, slot.start] * p["range"] + p["min"], p["lambda"], p["eps"]
            )
            want = static_group[slot.ds_index].scaler.transform(
                raw.reshape(-1, 1).numpy()
            ).ravel()
            got = got_s[:, slot.ds_index].numpy()
            assert np.abs(got - np.clip(want, 0.0, 1.0)).max() < 1e-6, (
                f"{slot.name}: decoded {got.tolist()} != timestep-0 value "
                f"{want.tolist()}"
            )

    n_cat = sum(1 for s in static_slots if s.kind != "real")
    print(
        f"check_static_collapse: OK (all {len(static_slots)} statics planted with "
        f"a first/last/modal disagreement over 3 timesteps; {n_cat} categorical "
        f"and {len(static_slots) - n_cat} continuous recovered at timestep 0)"
    )


def check_generate_contract(device: str = "cpu") -> None:
    """generate() matches TimeGAN.generate's contract, and its output survives
    the datamodule round-trip the evaluation notebooks perform."""
    import tempfile

    from timegan_pytorch import CategoricalFeature

    from timehealthgan.baselines.healthgym_adapter import HealthGymV1Baseline
    from timehealthgan.baselines.healthgym_schema import (
        build_layout,
        decode_flat,
        encode_dataset,
    )
    from timehealthgan.baselines.healthgym_v1 import Generator, build_dtype

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    _, params = encode_dataset(ds, layout)

    latent_dim = 128
    # Seeded so every assertion below is reproducible, in particular the ones
    # that read generated values rather than only their shape.
    torch.manual_seed(42)
    baseline = HealthGymV1Baseline(
        Generator(latent_dim, 32, layout.dtype),
        layout,
        params,
        ds.features,
        ds.train_max_steps,
        latent_dim,
    ).to(device).eval()

    assert baseline.device.type == device

    seq_lengths = torch.tensor([1, 1, 4, 7, 31, 4], dtype=torch.long)
    torch.manual_seed(42)
    x_s, x_t = baseline.generate(len(seq_lengths), seq_lengths, batch_size=4)

    assert x_s.shape == (6, 28), f"x_s shape {tuple(x_s.shape)}"
    assert x_t.shape == (6, ds.train_max_steps, 13), f"x_t shape {tuple(x_t.shape)}"
    assert x_s.dtype == torch.float32 and x_t.dtype == torch.float32
    # Only discriminating when the two devices can differ; see the CUDA block.
    assert x_s.device == seq_lengths.device and x_t.device == seq_lengths.device

    for i, length in enumerate(seq_lengths.tolist()):
        tail = x_t[i, length:, :]
        assert (tail == 0).all(), f"patient {i} has non-zero padding beyond length {length}"

    for j, feature in enumerate(ds.features.static_features()):
        column = x_s[:, j]
        if isinstance(feature, CategoricalFeature):
            assert (column == column.round()).all(), f"{feature.name} is not index-valued"
            assert (column >= 0).all() and (column < len(feature.values)).all(), (
                f"{feature.name} code out of range"
            )
        else:
            # decode_flat clamps continuous output to [0, 1]
            # (healthgym_schema.py:338), so this bound cannot fail: it is
            # documentation of the contract, not coverage of it. What can fail
            # is that the column was written at all -- a continuous slot the
            # adapter never scatters into keeps its allocation value and is
            # constant across patients.
            assert (column >= 0).all() and (column <= 1).all()
            assert column.unique().numel() > 1, (
                f"{feature.name} is constant across all 6 patients; its "
                f"continuous column was probably never written"
            )

    for j, feature in enumerate(ds.features.temporal_features()):
        for i, length in enumerate(seq_lengths.tolist()):
            column = x_t[i, :length, j]
            if isinstance(feature, CategoricalFeature):
                assert (column == column.round()).all()
                assert (column >= 0).all() and (column < len(feature.values)).all()
            else:
                assert (column >= 0).all() and (column <= 1).all()   # clamped; see above
        if not isinstance(feature, CategoricalFeature):
            # Pooled, not per patient: three of the six patients have a single
            # visit, for which "varies" is meaningless.
            pooled = torch.cat(
                [x_t[i, :length, j] for i, length in enumerate(seq_lengths.tolist())]
            )
            assert pooled.unique().numel() > 1, (
                f"{feature.name} is constant across all 48 visits; its "
                f"continuous column was probably never written"
            )

    # Per-row correspondence. Every assertion above survives a permutation of
    # the generated rows within a length group, yet TimeGAN.generate's contract
    # is that row i is the patient whose length is seq_lengths[i]. Rebuild the
    # expected grouping from seq_lengths alone -- never from what generate_flat
    # reports -- and replay the same noise, so a mis-ordered scatter is caught
    # whichever of the two methods introduces it.
    expected_groups = {}
    for i, length in enumerate(seq_lengths.tolist()):
        expected_groups.setdefault(length, []).append(i)

    torch.manual_seed(42)
    groups = baseline.generate_flat(seq_lengths, batch_size=4)
    assert set(groups) == set(expected_groups), (
        f"generate_flat returned lengths {sorted(groups)}, expected "
        f"{sorted(expected_groups)}"
    )

    reference_s, reference_t = torch.zeros_like(x_s.cpu()), torch.zeros_like(x_t.cpu())
    for length, (flat, indices) in groups.items():
        want = expected_groups[length]
        assert indices.tolist() == want, (
            f"length {length}: generate_flat claims rows {indices.tolist()}, "
            f"seq_lengths says {want}"
        )
        # Raw, pre-collapse design matrix: what Task 8's static-drift measure
        # consumes, so its width is the flat 172 and not the 28/13 pair.
        assert flat.shape == (len(want), length, layout.total_dim), (
            f"length {length}: raw design matrix {tuple(flat.shape)}, expected "
            f"{(len(want), length, layout.total_dim)}"
        )
        decoded_s, decoded_t = decode_flat(flat, layout, params, ds.features)
        reference_s[want] = decoded_s
        reference_t[want, :length] = decoded_t

    assert torch.equal(x_s.cpu(), reference_s), (
        "static rows do not correspond to their seq_lengths entry"
    )
    assert torch.equal(x_t.cpu(), reference_t), (
        "temporal rows do not correspond to their seq_lengths entry"
    )

    # Pin the noise distribution. HealthGym V1 draws UNIFORM noise
    # (Execute_D004.generate_data, healthgym_v1.py:392); swapping in randn is a
    # plausible, silent "improvement" that changes the model and that nothing
    # above can see, because Gaussian noise produces output just as well-formed.
    torch.manual_seed(42)
    drawn = baseline.generate_flat(torch.tensor([4, 4], dtype=torch.long), batch_size=8)
    torch.manual_seed(42)
    uniform = baseline.G(torch.rand((2, 4, latent_dim), device=baseline.device)).cpu()
    assert torch.equal(drawn[4][0], uniform), (
        "generate_flat does not draw uniform noise the way "
        "Execute_D004.generate_data does"
    )

    # A batch_size below a group's size: the chunking loop is otherwise dead
    # code here, since the largest length group above holds 2 patients.
    torch.manual_seed(42)
    chunked = baseline.generate_flat(seq_lengths, batch_size=1)
    for length, (flat, indices) in chunked.items():
        want = expected_groups[length]
        assert indices.tolist() == want, f"length {length} at batch_size=1: {indices.tolist()}"
        assert flat.shape == (len(want), length, layout.total_dim), (
            f"length {length} at batch_size=1: {tuple(flat.shape)}, expected "
            f"{(len(want), length, layout.total_dim)}"
        )

    # Output is allocated by sample_size but written by indices derived from
    # seq_lengths. Disagreement must raise: a surplus row stays all-zero, which
    # decodes to an entirely legal patient made of level-0 codes and would
    # corrupt Task 10's datasets with nothing to see.
    for bad in (len(seq_lengths) + 1, len(seq_lengths) - 1):
        try:
            baseline.generate(bad, seq_lengths, batch_size=4)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"generate accepted sample_size={bad} against "
                f"{len(seq_lengths)} sequence lengths"
            )

    # A generator built from a different data_types frame than the layout would
    # make every decode_flat column read the wrong feature, and would make the
    # generator __setstate__ rebuilds from layout.dtype a different model than
    # the one that was saved. Nothing else here ever constructs a mismatched
    # pair, so the constructor's guard needs its own case.
    try:
        HealthGymV1Baseline(
            Generator(latent_dim, 32, build_dtype(["a", "b"], {"c": 3})),
            layout,
            params,
            ds.features,
            ds.train_max_steps,
            latent_dim,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "constructor accepted a generator whose width disagrees with the layout"
        )

    # The harder half of the same problem: a frame of the *same* total width but
    # different block boundaries. The width guard cannot see it, the generator
    # still emits 172 well-formed columns, and every value would be wrong --
    # this feeds paper numbers. Swap two adjacent categorical blocks of unequal
    # cardinality, which moves a boundary while keeping the total at 172.
    reals = [s.name for s in layout.slots if s.kind == "real"]
    cats = [(s.name, s.n_classes) for s in layout.slots if s.kind != "real"]
    swap = next(
        (k for k in range(len(cats) - 1) if cats[k][1] != cats[k + 1][1]), None
    )
    assert swap is not None, "no adjacent categorical blocks of unequal cardinality"
    cats[swap], cats[swap + 1] = cats[swap + 1], cats[swap]
    shifted = build_dtype(reals, dict(cats))
    assert int(shifted["index_end"].max()) == layout.total_dim, (
        f"the shifted frame is {int(shifted['index_end'].max())} wide, not "
        f"{layout.total_dim}; it no longer tests what it claims to"
    )
    try:
        HealthGymV1Baseline(
            Generator(latent_dim, 32, shifted),
            layout,
            params,
            ds.features,
            ds.train_max_steps,
            latent_dim,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "constructor accepted a generator whose block boundaries disagree "
            "with the layout"
        )

    # The module docstring promises `torch.load(path).to(device).eval()` behaves
    # as it does for a TimeHealthGAN checkpoint, and Task 10 relies on it.
    # healthgym_v1.Generator holds its output activations in a list of closures,
    # which pickle refuses, so the adapter serialises the generator by
    # constructor arguments plus state_dict and rebuilds it on load. Prove the
    # promise end to end, including that the reloaded object generates
    # bit-identical data from the same seed -- a rebuild that got the
    # sigmoid/softmax block boundaries wrong would still load, and still
    # produce output passing every assertion above.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "healthgym_baseline.pt"
        torch.save(baseline, path)
        bare = torch.load(path)
        # A bare load must be internally consistent: __setstate__ rebuilds the
        # generator through its constructor, and a freshly constructed Module
        # defaults to train mode regardless of the mode that was saved.
        assert bare.G.training == bare.training, (
            f"reloaded baseline is training={bare.training} but its rebuilt "
            f"generator is training={bare.G.training}"
        )
        reloaded = bare.to(device).eval()
    assert isinstance(reloaded.G, Generator), f"reloaded generator is {type(reloaded.G)}"
    torch.manual_seed(42)
    reloaded_s, reloaded_t = reloaded.generate(len(seq_lengths), seq_lengths, batch_size=4)
    assert torch.equal(reloaded_s, x_s) and torch.equal(reloaded_t, x_t), (
        "the reloaded baseline does not reproduce the saved one's output"
    )

    # The device contract is vacuous while everything is on the CPU: x_s.device
    # equals seq_lengths.device whether or not generate honours it. Where a GPU
    # exists, make it discriminating -- this is the arrangement the notebooks
    # use, a CUDA model asked for output next to a CUDA seq_lengths.
    if torch.cuda.is_available():
        cuda_lengths = seq_lengths.cuda()
        cuda_s, cuda_t = baseline.to("cuda").eval().generate(
            len(seq_lengths), cuda_lengths, batch_size=4
        )
        assert cuda_s.device == cuda_lengths.device, (
            f"x_s returned on {cuda_s.device}, seq_lengths is on {cuda_lengths.device}"
        )
        assert cuda_t.device == cuda_lengths.device, (
            f"x_t returned on {cuda_t.device}, seq_lengths is on {cuda_lengths.device}"
        )
        assert cuda_s.shape == x_s.shape and cuda_t.shape == x_t.shape
        assert cuda_s.dtype == torch.float32 and cuda_t.dtype == torch.float32
        baseline.to(device)

    # Smoke test: the exact path every evaluation notebook takes.
    gen_df = ds.sample_to_df(x_s, x_t, seq_lengths)
    encoded = ds.encode_features(
        gen_df.copy(), reassign_seq_lengths_weights=False, requires_median_delta_calc=False
    )
    static_tensor, temporal_tensor, _ = ds.patient_dfs_to_tensors(encoded)
    assert static_tensor.shape[1] == 28 and temporal_tensor.shape[2] == 13

    print(f"check_generate_contract: OK (x_s {tuple(x_s.shape)}, x_t {tuple(x_t.shape)}, "
          f"{static_tensor.shape[0]}/{len(seq_lengths)} patients survived re-encoding)")


def check_static_drift() -> None:
    """Drift is measured, not assumed: a hand-built tensor with known drift
    must produce the rates we planted, the real cohort must measure 0, and a
    measurement with no multi-visit patient must refuse to report at all."""
    import numpy as np
    import pandas as pd

    from timehealthgan.baselines.healthgym_adapter import measure_static_drift
    from timehealthgan.baselines.healthgym_schema import build_layout, encode_dataset
    from timehealthgan.baselines.healthgym_v1 import apply_boxcox_minmax_transform

    ds = _load_datamodule()
    layout = build_layout(ds.features)
    sequences, params = encode_dataset(ds, layout)
    x_s_ref, _, _ = ds.train_dataset[:]

    static_slots = [s for s in layout.slots if s.temporality == "static"]

    # Five real 4-visit patients, held constant, then drift planted so that all
    # four patient-level summaries come out to *different* numbers. A fixture
    # that collides any two of them lets an implementation alias, swap or
    # conflate the pair and still pass -- and Task 10 reads all four, so a
    # conflation puts a wrong number in the paper.
    #
    #   patient 0   Gender, Onset, Ethnicity   + 6.00 kg of Weight
    #   patient 1   PEG, NIV
    #   patient 2                              + 0.12 m of Height (m)
    #   patients 3, 4   untouched
    #
    #   patients_with_any_change                  3/5 = 0.6
    #   mean_features_changed                 (4+2+1)/5 = 1.4
    #   patients_with_any_categorical_change      2/5 = 0.4
    #   mean_categorical_features_changed       (3+2)/5 = 1.0
    #   every planted feature's change_rate       1/5 = 0.2
    #
    # Patient 2 is what separates the categorical-only pair from the all-feature
    # pair: it moves, but not categorically. Patient 0 carrying three
    # categoricals is what separates a patient *count* from a feature *count*
    # within each pair.
    #
    # Patient 1 carries *two* categoricals for a subtler reason: distinctness
    # alone is not enough. With one, the counts came out 1.2 = 2 x 0.6 and
    # 0.8 = 2 x 0.4 -- a fixed 2:1 ratio inside each family, under which
    # `mean_* = 2.0 * patients_with_any_*` is indistinguishable from the real
    # thing and every assertion still passed. A second plant here breaks both
    # ratios at once (1.4 != 2 x 0.6, 1.0 != 2 x 0.4); mutants M17 and M18
    # exist to keep it that way.
    #
    # The full value set is {0.2, 0.4, 0.6, 1.0, 1.4} for the rates and attrs,
    # 5 for multi_visit_patients, and 1.2 kg / 0.024 m for the two spreads --
    # pairwise distinct, so nothing here can stand in for anything else. The
    # Weight plant is 6.00 kg rather than 5.00 precisely to keep its mean spread
    # (1.2) off mean_categorical_features_changed (1.0).
    four_visit_ids = [i for i, s in enumerate(sequences) if s.shape[0] == 4][:5]
    assert len(four_visit_ids) == 5, "cohort has fewer than five 4-visit patients"
    flat = torch.stack([sequences[i] for i in four_visit_ids]).clone()

    # Timesteps deliberately differ per plant: the comparison is against
    # timestep 0, and drift parked at a single fixed index would not notice an
    # implementation that hardcoded one.
    planted_codes = [
        (0, 2, "Gender"), (0, 2, "Onset"), (0, 3, "Ethnicity"),
        (1, 1, "PEG"), (1, 3, "NIV"),
    ]
    # The continuous branch -- the `spread > 1e-6` test, the
    # mean_spread_raw_units column and the inverse-Box-Cox path -- has no other
    # coverage, and Task 10 reports that column. Plant known clinical
    # quantities, forwards through HealthGym's own transform, and require the
    # measurement to hand them back in raw units.
    planted_values = [(0, 2, "Weight", 6.0), (2, 3, "Height (m)", 0.12)]

    written = []
    for row, step, name in planted_codes:
        slot = next(s for s in static_slots if s.name == name and s.kind != "real")
        assert slot.n_classes >= 2, f"{name} has one level; rotating it plants nothing"
        original = int(flat[row, 0, slot.start:slot.end].argmax())
        flat[row, step, slot.start:slot.end] = 0.0
        flat[row, step, slot.start + (original + 1) % slot.n_classes] = 1.0
        written.append((row, step, slot, original))

    for row, step, name, delta in planted_values:
        slot = next(s for s in static_slots if s.name == name and s.kind == "real")
        feature = ds.features.static_features()[slot.ds_index]
        base = float(
            feature.scaler.inverse_transform(
                np.array([[float(x_s_ref[four_visit_ids[row], slot.ds_index])]])
            )[0, 0]
        )
        scaled = float(
            apply_boxcox_minmax_transform(
                pd.DataFrame({name: [base + delta]}), params, columns=[name]
            )[name].to_numpy(dtype=np.float32)[0]
        )
        assert 0.0 <= scaled <= 1.0, (
            f"planted {name} {base + delta:.4f} scales to {scaled:.4f}, outside "
            f"the [0, 1] range the Box-Cox min-max was fitted on; the fixture "
            f"would be planting a value the encoder cannot emit"
        )
        flat[row, step, slot.start] = scaled
        written.append((row, step, slot, scaled))

    # Every write must have survived every other write. build_layout emits all
    # real slots before all categorical ones, so a continuous column that landed
    # inside a categorical span would be silently overwritten by the block write
    # and the assertions below would quietly test fewer features than they name
    # -- the exact trap that hid a bug from every assertion in Task 4.
    for row, step, slot, before in written:
        if slot.kind == "real":
            assert float(flat[row, step, slot.start]) == before, (
                f"the planted {slot.name} value was overwritten; its column lies "
                f"inside another slot's span"
            )
        else:
            assert int(flat[row, step, slot.start:slot.end].argmax()) != before, (
                f"the planted {slot.name} code equals the original; that plant "
                f"was overwritten or rotated onto itself"
            )

    # Single-visit patients cannot drift. Were the `length < 2` filter dropped,
    # they would join the denominator and pull every rate toward zero -- a
    # number that flatters the baseline, which is the direction that matters.
    # Three of them, so a leak shows in the rates (0.2 -> 0.125) and in
    # multi_visit_patients (5 -> 8) alike.
    single_ids = [i for i, s in enumerate(sequences) if s.shape[0] == 1][:3]
    assert len(single_ids) == 3, "cohort has fewer than three single-visit patients"
    singles = torch.stack([sequences[i] for i in single_ids])

    report = measure_static_drift(
        {
            4: (flat, torch.arange(5)),
            1: (singles, torch.arange(5, 8)),
        },
        layout,
        params,
        ds.features,
    )

    assert len(report) == 28, f"expected one row per static feature, got {len(report)}"
    assert set(report["feature"]) == {s.name for s in static_slots}, (
        "report rows are not exactly the static features"
    )
    assert sorted(report["kind"].value_counts().to_dict().items()) == [
        ("categorical", 25),
        ("continuous", 3),
    ], f"kind census {report['kind'].value_counts().to_dict()}"

    disturbed = {"Gender", "Onset", "Ethnicity", "PEG", "NIV", "Weight", "Height (m)"}
    for name in sorted(disturbed):
        rate = report[report["feature"] == name].iloc[0]["change_rate"]
        assert abs(rate - 0.2) < 1e-9, (
            f"{name} was planted in 1 of 5 patients, so its change rate should "
            f"be 0.2, got {rate}"
        )

    others = report[~report["feature"].isin(disturbed)]
    assert len(others) == 21, f"expected 21 undisturbed features, got {len(others)}"
    assert (others["change_rate"] == 0.0).all(), "no other static feature should drift"

    # One of five patients moved by the planted amount, the other four not at
    # all, so the mean spread is the plant divided by five -- in raw clinical
    # units, kilograms and metres, not in the encoded [0, 1] coordinate.
    for name, delta, tol in (("Weight", 6.0, 1e-4), ("Height (m)", 0.12, 1e-6)):
        spread = report[report["feature"] == name].iloc[0]["mean_spread_raw_units"]
        assert abs(spread - delta / 5) < tol, (
            f"planted {delta} of {name} in 1 of 5 patients, so the mean spread "
            f"should be {delta / 5}; got {spread}"
        )
    # The untouched continuous static must report exactly zero: a measurement
    # reading the wrong column, or reading in scaled rather than raw units,
    # would not be silent about it.
    age_spread = report[report["feature"] == "Age_onset"].iloc[0]["mean_spread_raw_units"]
    assert age_spread == 0.0, f"Age_onset was not planted with drift but spreads {age_spread}"
    # A categorical has no spread in raw units.
    for name in ("Gender", "PEG"):
        spread = report[report["feature"] == name].iloc[0]["mean_spread_raw_units"]
        assert spread != spread, f"{name} is categorical and must report NaN, got {spread}"

    assert report.attrs["multi_visit_patients"] == 5, (
        f"single-visit patients entered the denominator: "
        f"multi_visit_patients is {report.attrs['multi_visit_patients']}, not 5"
    )
    # All four are distinct by construction, and no two stand in a fixed ratio,
    # so none can stand in for another -- by aliasing OR by scaling.
    assert abs(report.attrs["patients_with_any_change"] - 0.6) < 1e-9, (
        f"3 of 5 patients drifted in some static, so patients_with_any_change "
        f"should be 0.6, got {report.attrs['patients_with_any_change']}"
    )
    assert abs(report.attrs["mean_features_changed"] - 1.4) < 1e-9, (
        f"7 static features moved across 5 patients, so mean_features_changed "
        f"should be 1.4, got {report.attrs['mean_features_changed']}"
    )
    assert abs(report.attrs["patients_with_any_categorical_change"] - 0.4) < 1e-9, (
        f"2 of 5 patients drifted in a *categorical* static, so "
        f"patients_with_any_categorical_change should be 0.4, got "
        f"{report.attrs['patients_with_any_categorical_change']}"
    )
    assert abs(report.attrs["mean_categorical_features_changed"] - 1.0) < 1e-9, (
        f"5 categorical statics moved across 5 patients, so "
        f"mean_categorical_features_changed should be 1.0, got "
        f"{report.attrs['mean_categorical_features_changed']}"
    )

    # The control the generated numbers are read against, at cohort scale:
    # encode_from_tensors broadcasts one static value across a patient's visits,
    # so the real cohort is 0% drift by construction. Anything else here is a
    # defect in the encoder, not a rounding detail.
    by_length = {}
    for length in sorted({s.shape[0] for s in sequences}):
        group = torch.stack([s for s in sequences if s.shape[0] == length])
        by_length[length] = (group, torch.arange(group.shape[0]))
    real = measure_static_drift(by_length, layout, params, ds.features)

    assert real.attrs["multi_visit_patients"] == 1034, (
        f"expected 1034 multi-visit patients, got "
        f"{real.attrs['multi_visit_patients']}"
    )
    assert (real["change_rate"] == 0.0).all(), (
        "the real cohort drifted: "
        f"{real[real['change_rate'] > 0]['feature'].tolist()}"
    )
    for name in (
        "patients_with_any_change",
        "mean_features_changed",
        "patients_with_any_categorical_change",
        "mean_categorical_features_changed",
    ):
        assert real.attrs[name] == 0.0, f"real cohort {name} is {real.attrs[name]}, not 0"
    real_spreads = real["mean_spread_raw_units"].dropna()
    assert len(real_spreads) == 3 and (real_spreads == 0.0).all(), (
        f"real continuous statics spread within a patient: {real_spreads.tolist()}"
    )

    # An empty denominator must raise, not report. Every rate divides by the
    # multi-visit count, and guarding each division with a 0.0 fallback produced
    # a report that is character for character what a perfectly stable generator
    # produces -- 0.0 on all 28 rows and on all four attrs -- with only
    # multi_visit_patients == 0 to tell them apart. That number goes in the
    # paper and "no drift" is the flattering reading, so it must not be
    # obtainable by accident.
    for empty in ({}, {1: (singles, torch.arange(3))}):
        try:
            measure_static_drift(empty, layout, params, ds.features)
        except ValueError as error:
            assert "no multi-visit patients" in str(error), (
                f"measure_static_drift raised, but not about the denominator: {error}"
            )
        else:
            raise AssertionError(
                f"measure_static_drift returned a report from length groups "
                f"{sorted(empty)}, which contain no multi-visit patient; every "
                f"rate in it is 0/0 and reads as a measured absence of drift"
            )

    print(
        f"check_static_drift: OK (planted 5 categorical + 2 continuous statics "
        f"across 3 of 5 patients recovered exactly: 0.6/1.4 all-feature, "
        f"0.4/1.0 categorical-only; 3 single-visit patients excluded; real "
        f"cohort 0.0% over {real.attrs['multi_visit_patients']} patients)"
    )

CHECKS = {
    "generate_contract": check_generate_contract,
    "static_collapse": check_static_collapse,
    "static_drift": check_static_drift,
    "model_forward_and_gp": check_model_forward_and_gp,
    "train_budget": check_train_budget,
    "schema_layout": check_schema_layout,
    "encoding": check_encoding,
    "roundtrip": check_roundtrip,
    "bucket_loaders": check_bucket_loaders,
    "curriculum_loaders": check_curriculum_loaders,
    "curriculum_balance": check_curriculum_balance,
    "curriculum_sqrt_weighting": check_curriculum_sqrt_weighting,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "HealthGym V1 baseline verification checks. The cohort directory "
            f"comes from ${DATA_DIR_ENV} or --data-dir."
        )
    )
    parser.add_argument("--only", choices=sorted(CHECKS), default=None)
    parser.add_argument(
        "--data-dir",
        default=None,
        help=(
            f"directory BrainteaserDataModule reads; overrides ${DATA_DIR_ENV}. "
            f"Default: {DEFAULT_DATA_DIR}"
        ),
    )
    args = parser.parse_args()
    if args.data_dir is not None:
        os.environ[DATA_DIR_ENV] = args.data_dir
    names = [args.only] if args.only else sorted(CHECKS)
    for name in names:
        CHECKS[name]()


if __name__ == "__main__":
    main()
