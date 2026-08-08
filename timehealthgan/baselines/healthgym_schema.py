"""Bridge between BrainteaserDataModule's FeatureList and HealthGym's flat
per-timestep design matrix.

HealthGym has no static/temporal distinction: every feature is emitted at
every timestep. Its Generator applies sigmoid to `x[..., 0:max_real]` and a
softmax per categorical block, and its Discriminator slices
`x0[..., :self.max_real]`. So the flat layout must place all continuous
features first and contiguously, then the one-hot blocks.

Flat order: static continuous, temporal continuous, static categoricals,
temporal categoricals. `HealthGymLayout.slots` records the permutation back
to FeatureList order (DEVIATION D11).

Categorical cardinality and level order are taken from the datamodule's own
CategoricalFeature.values (DEVIATION D12), never from a hardcoded mapping,
so HealthGym one-hot index j means exactly what datamodule code j means.
"""

import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from timegan_pytorch import CategoricalFeature, ContinuousFeature, FeatureList
from torch import Tensor

from timehealthgan.baselines.healthgym_v1 import EMB_SIZE_FOR


@dataclass(frozen=True)
class FeatureSlot:
    name: str
    kind: str          # "real" | "bin" | "cat"
    temporality: str   # "static" | "temporal"
    ds_index: int      # position within static_features() or temporal_features()
    start: int         # flat column, inclusive
    end: int           # flat column, exclusive
    n_classes: int


@dataclass
class HealthGymLayout:
    slots: List[FeatureSlot]
    dtype: pd.DataFrame
    total_dim: int
    n_static: int
    n_temporal: int

    def of(self, temporality: str, kind_is_real: bool) -> List[FeatureSlot]:
        return [
            s
            for s in self.slots
            if s.temporality == temporality and (s.kind == "real") == kind_is_real
        ]


def build_layout(features: FeatureList) -> HealthGymLayout:
    groups = (
        ("static", features.static_features()),
        ("temporal", features.temporal_features()),
    )

    slots: List[FeatureSlot] = []
    idx = 0

    # DEVIATION D11: all reals first, contiguously, then the one-hot blocks;
    # ds_index on each slot keeps the permutation back to FeatureList order.
    for temporality, group in groups:
        for i, feature in enumerate(group):
            if isinstance(feature, ContinuousFeature):
                slots.append(
                    FeatureSlot(feature.name, "real", temporality, i, idx, idx + 1, 1)
                )
                idx += 1

    for temporality, group in groups:   # DEVIATION D11: second pass, categoricals only
        for i, feature in enumerate(group):
            if isinstance(feature, CategoricalFeature):
                # DEVIATION D12: cardinality and level order from the datamodule,
                # never a hardcoded BINCAT_STR2INT-style map.
                k = len(feature.values)
                slots.append(
                    FeatureSlot(
                        feature.name,
                        "bin" if k == 2 else "cat",
                        temporality,
                        i,
                        idx,
                        idx + k,
                        k,
                    )
                )
                idx += k

    dtype = pd.DataFrame(
        [
            [j, s.name, s.kind, s.n_classes, EMB_SIZE_FOR[s.kind](s.n_classes),
             s.start, s.end]
            for j, s in enumerate(slots)
        ],
        columns=[
            "index", "name", "type", "num_classes",
            "embedding_size", "index_start", "index_end",
        ],
    )

    return HealthGymLayout(
        slots=slots,
        dtype=dtype,
        # NOTE the units differ: total_dim counts flat columns (172 for the ALS
        # cohort), while n_static/n_temporal count features (28/13). A feature
        # spans one column if real, n_classes columns if categorical.
        total_dim=idx,
        n_static=len(features.static_features()),
        n_temporal=len(features.temporal_features()),
    )


# Slack for float32 rounding at the exact [0, 1] endpoints, below which a
# clamp is arithmetic noise rather than an out-of-domain value.
_CLIP_TOL = 1e-6


def _to_raw_units(values: np.ndarray, feature) -> np.ndarray:
    """Undo the datamodule's scaler, recovering raw clinical units."""
    return feature.scaler.inverse_transform(values.reshape(-1, 1)).ravel()


def _validate_codes(
    x_s: Tensor, x_t: Tensor, lengths: Tensor, layout: HealthGymLayout
) -> None:
    """Refuse to encode a categorical code that has no column in its block.

    `data.py:359-361` emits -1 for a level unseen when `ds.features` was
    fitted. -1 lies outside every `[start, end)` span, and
    `seq[:, slot.start + code]` would silently one-hot the column *before*
    the block -- i.e. another feature's level. No -1 occurs in the training
    tensors, but nothing structurally prevents one (a test-split encode
    would produce them), so fail loudly rather than corrupt a neighbour.

    Padded timesteps are excluded here for the same reason they are excluded
    everywhere else: `data.py:457-470` zero-fills them, so a padded step
    reads as code 0, a genuinely valid level, and is not distinguishable
    from an observation by value alone.
    """
    valid = torch.arange(x_t.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    for slot in layout.slots:
        if slot.kind == "real":
            continue
        if slot.temporality == "static":
            codes = x_s[:, slot.ds_index].long()
        else:
            codes = x_t[:, :, slot.ds_index][valid].long()
        bad = (codes < 0) | (codes >= slot.n_classes)
        if bad.any():
            offenders = sorted(set(codes[bad].tolist()))
            raise ValueError(
                f"{slot.name}: categorical codes {offenders} lie outside "
                f"[0, {slot.n_classes}); -1 marks a level unseen when "
                f"ds.features was fitted (timehealthgan/data.py:359-361)"
            )


def encode_from_tensors(
    x_s: Tensor,
    x_t: Tensor,
    lengths: Tensor,
    layout: HealthGymLayout,
    features: FeatureList,
    boxcox_params: Optional[Dict[str, dict]] = None,
) -> Tuple[List[Tensor], Dict[str, dict]]:
    """Encode datamodule-space tensors into HealthGym's flat design matrix.

    Continuous features are returned to raw clinical units, then Box-Cox +
    min-max transformed exactly as HealthGym does. Categorical codes become
    one-hot blocks. Static features are broadcast across the patient's
    timesteps, because HealthGym has no static-feature concept.

    Only valid timesteps (t < length) are ever touched, so padding never
    enters the Box-Cox fit.
    """
    from timehealthgan.baselines.healthgym_v1 import (
        apply_boxcox_minmax_transform,
        compute_boxcox_params,
    )

    static_group = features.static_features()
    temporal_group = features.temporal_features()
    n_patients = x_s.shape[0]
    lengths_list = lengths.tolist()

    _validate_codes(x_s, x_t, lengths, layout)

    # Gather raw-unit values for every continuous feature, valid timesteps only.
    # `raw` holds one value per patient for statics and one per visit for
    # temporals; `fit_values` holds what Box-Cox is fitted on, always one row per
    # visit (see below).
    raw: Dict[str, np.ndarray] = {}
    fit_values: Dict[str, np.ndarray] = {}
    for slot in layout.slots:
        if slot.kind != "real":
            continue
        if slot.temporality == "static":
            feature = static_group[slot.ds_index]
            raw[slot.name] = _to_raw_units(x_s[:, slot.ds_index].numpy(), feature)
            # Fit visit-weighted, not patient-weighted. A static value is
            # broadcast across the patient's visits below, so the column the
            # model consumes has one row per visit; fitting lambda on the
            # deduplicated patient-level distribution would fit a distribution
            # nobody trains on. This matches HealthGym V1, whose flat per-visit
            # table simply repeats a static column per visit (invisible there:
            # every ART patient has exactly 60 timesteps, so the two weightings
            # coincide), and data.py:375, which fits its static MinMaxScaler on
            # the flat per-visit dataframe. min/range are unaffected -- repeats
            # add no new values -- so only lambda moves.
            fit_values[slot.name] = np.repeat(raw[slot.name], lengths_list)
        else:
            feature = temporal_group[slot.ds_index]
            flat = np.concatenate(
                [x_t[i, : lengths_list[i], slot.ds_index].numpy() for i in range(n_patients)]
            )
            raw[slot.name] = _to_raw_units(flat, feature)
            fit_values[slot.name] = raw[slot.name]

    if boxcox_params is None:
        boxcox_params = {}
        for name, values in fit_values.items():
            frame = pd.DataFrame({name: values})
            boxcox_params.update(compute_boxcox_params(frame, columns=[name]))

    scaled: Dict[str, np.ndarray] = {}
    for name, values in raw.items():
        frame = apply_boxcox_minmax_transform(
            pd.DataFrame({name: values}), boxcox_params, columns=[name]
        )
        transformed = frame[name].to_numpy(dtype=np.float32)
        scaled[name] = np.clip(transformed, 0.0, 1.0)
        # Out-of-domain reals must not be swallowed the way out-of-domain codes
        # are not (see _validate_codes). On the fitting path the clip is a
        # no-op by construction; it only bites when `boxcox_params` was fitted
        # elsewhere -- a test-split encode meeting values the fit never saw.
        # Clamping is recoverable where a wrong one-hot column is not, so this
        # warns rather than raises, but it never happens silently.
        outside = (transformed < -_CLIP_TOL) | (transformed > 1.0 + _CLIP_TOL)
        if outside.any():
            warnings.warn(
                f"{name}: {int(outside.sum())} of {transformed.size} values fell "
                f"outside [0, 1] after the Box-Cox + min-max transform (range "
                f"[{float(transformed.min()):.6f}, {float(transformed.max()):.6f}]) "
                f"and were clamped; the supplied boxcox_params were fitted on a "
                f"narrower sample than this one",
                RuntimeWarning,
                stacklevel=2,
            )

    sequences: List[Tensor] = []
    temporal_offset = 0
    for i in range(n_patients):
        length = lengths_list[i]
        seq = torch.zeros((length, layout.total_dim), dtype=torch.float32)

        for slot in layout.slots:
            if slot.kind == "real":
                if slot.temporality == "static":
                    seq[:, slot.start] = float(scaled[slot.name][i])
                else:
                    window = scaled[slot.name][temporal_offset:temporal_offset + length]
                    seq[:, slot.start] = torch.from_numpy(window)
            else:
                if slot.temporality == "static":
                    code = int(x_s[i, slot.ds_index].item())
                    seq[:, slot.start + code] = 1.0
                else:
                    codes = x_t[i, :length, slot.ds_index].long()
                    seq[torch.arange(length), slot.start + codes] = 1.0

        temporal_offset += length
        sequences.append(seq)

    return sequences, boxcox_params


def encode_dataset(ds, layout: HealthGymLayout):
    """Encode ds.train_dataset. DEVIATION D13: training tensors come from
    BrainteaserDataModule rather than the raw CSV, so both models see an
    identical patient set, split and category coding -- and the 34-patient
    all-missing filter and the medianDate deltas come with them."""
    x_s, x_t, lengths = ds.train_dataset[:]
    return encode_from_tensors(x_s.cpu(), x_t.cpu(), lengths.cpu(), layout, ds.features)


def decode_flat(
    flat: Tensor,
    layout: HealthGymLayout,
    boxcox_params: Dict[str, dict],
    features: FeatureList,
) -> Tuple[Tensor, Tensor]:
    """Decode a (N, L, total_dim) HealthGym design matrix into the pair of
    tensors TimeGAN.generate returns.

    Categorical blocks are argmaxed to index-valued columns, mirroring
    timegan_pytorch's GumbelSoftmax(hard=True, collapse=True). Continuous
    features are unscaled, inverse-Box-Cox'd to raw clinical units, then run
    forward through the datamodule's own scaler so sample_to_df works
    untouched (DEVIATION D10). The result is clamped to [0, 1] to match the
    sigmoid-bounded range TimeHealthGAN's recovery heads produce.

    Static features are read at timestep 0, matching how
    patient_dfs_to_tensors reads real statics from patient_df.loc[0].
    """
    from timehealthgan.baselines.healthgym_v1 import inverse_boxcox_torch

    flat = flat.detach().cpu()
    n, length, _ = flat.shape
    static_group = features.static_features()
    temporal_group = features.temporal_features()

    x_s = torch.zeros((n, layout.n_static), dtype=torch.float32)
    x_t = torch.zeros((n, length, layout.n_temporal), dtype=torch.float32)

    for slot in layout.slots:
        if slot.kind == "real":
            # DEVIATION D10: unscale, invert Box-Cox, then forward through the
            # datamodule's own scaler.
            params = boxcox_params[slot.name]
            column = flat[:, :, slot.start]
            bc = column * params["range"] + params["min"]
            raw = inverse_boxcox_torch(bc, params["lambda"], params["eps"])
            feature = (
                static_group[slot.ds_index]
                if slot.temporality == "static"
                else temporal_group[slot.ds_index]
            )
            scaled = feature.scaler.transform(raw.reshape(-1, 1).numpy()).reshape(n, length)
            scaled = torch.from_numpy(scaled).float().clamp(0.0, 1.0)
            if slot.temporality == "static":
                # DEVIATION D9: HealthGym emits every static at every timestep;
                # collapse to timestep 0, the rule patient_dfs_to_tensors applies
                # to real patients. Drift across timesteps is measured before this.
                x_s[:, slot.ds_index] = scaled[:, 0]
            else:
                x_t[:, :, slot.ds_index] = scaled
        else:
            codes = flat[:, :, slot.start:slot.end].argmax(dim=-1).float()
            if slot.temporality == "static":
                # DEVIATION D9: same timestep-0 collapse as the continuous branch.
                x_s[:, slot.ds_index] = codes[:, 0]
            else:
                x_t[:, :, slot.ds_index] = codes

    return x_s, x_t
