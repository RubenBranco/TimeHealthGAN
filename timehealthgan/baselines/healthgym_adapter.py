"""The evaluation contract for the HealthGym V1 baseline.

Wraps a trained HealthGym generator in the interface
timegan_pytorch.TimeGAN exposes, so distribution_plots.ipynb and every
downstream evaluation notebook work with no change beyond a filename.

This is an nn.Module so `torch.load(path).to(device).eval()` behaves exactly
as it does for a TimeHealthGAN checkpoint, and it lives in a module rather
than a notebook because a class defined in a notebook pickles as __main__.X
and will not unpickle elsewhere.
"""

from collections import OrderedDict
from typing import Dict, Tuple

import pandas as pd
import torch
from torch import Tensor, nn

from timehealthgan.baselines.healthgym_schema import HealthGymLayout, decode_flat
from timehealthgan.baselines.healthgym_v1 import inverse_boxcox_torch


class HealthGymV1Baseline(nn.Module):
    def __init__(self, generator, layout, boxcox_params, features, max_seq_len, latent_dim):
        super().__init__()
        self.G = generator
        self.layout = layout
        self.boxcox_params = boxcox_params
        self.features = features
        self.max_seq_len = int(max_seq_len)
        self.latent_dim = int(latent_dim)

        # The generator's per-block output activations are derived from the
        # `data_types` frame it was constructed with, and `__setstate__` below
        # rebuilds them from `self.layout.dtype`. That is only sound while the
        # two are the same frame; the emitted width is the cheapest available
        # witness of it, and a mismatch here would in any case make every
        # `decode_flat` column read the wrong feature.
        width = int(generator.linear3.out_features)
        if width != layout.total_dim:
            raise ValueError(
                f"generator emits {width} columns but the layout describes "
                f"{layout.total_dim}; the generator was not built from "
                f"layout.dtype"
            )

        # Width alone does not identify the frame: two frames of equal total
        # width but different block boundaries both pass the test above, and the
        # generator would then softmax over spans the layout does not describe --
        # silently, because the output stays well-formed and only the values
        # move. A generator built from this layout puts a softmax over exactly
        # these spans, so every categorical block of a probe must be a simplex.
        # Drawn from a private RNG so constructing a baseline leaves the global
        # stream untouched.
        probe_device = next(generator.parameters()).device
        probe_rng = torch.Generator(device=probe_device).manual_seed(0)
        with torch.no_grad():
            probe = generator(
                torch.rand(
                    (1, 2, self.latent_dim), device=probe_device, generator=probe_rng
                )
            )
        for slot in layout.slots:
            if slot.kind == "real":
                continue
            mass = probe[..., slot.start:slot.end].sum(-1)
            if not torch.allclose(mass, torch.ones_like(mass), atol=1e-4):
                raise ValueError(
                    f"the generator does not softmax over [{slot.start}, "
                    f"{slot.end}) ({slot.name}): block mass {float(mass.min()):.6f}"
                    f"..{float(mass.max()):.6f}, not 1. It emits the right total "
                    f"width but was built from a different data_types frame"
                )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    # ------------------------------------------------------------------
    # Pickling. `healthgym_v1.Generator` keeps its output activations in a list
    # of closures (near-verbatim from the published code), which pickle refuses,
    # so `torch.save` on a live baseline dies. The generator is therefore
    # serialised as (class, input dim, hidden dim, state_dict) and rebuilt
    # through its own constructor on load -- via the constructor rather than by
    # re-deriving the activation list, so the sigmoid/softmax layout stays
    # defined in exactly one place.
    # ------------------------------------------------------------------
    def __getstate__(self) -> dict:
        state = super().__getstate__()
        modules = OrderedDict(state["_modules"])   # copy: super() returns a shallow dict
        generator = modules.pop("G")
        state["_modules"] = modules
        state["_generator_spec"] = (
            type(generator),
            generator.rnn_f.ID,
            generator.rnn_f.HD,
            generator.state_dict(),
        )
        return state

    def __setstate__(self, state: dict) -> None:
        spec = state.pop("_generator_spec", None)
        super().__setstate__(state)
        if spec is not None:
            generator_class, input_dim, hidden_dim, weights = spec
            generator = generator_class(input_dim, hidden_dim, self.layout.dtype)
            generator.load_state_dict(weights)
            # A freshly constructed Module is in train mode; inherit the mode the
            # baseline was saved in, so a bare `torch.load` is not internally
            # inconsistent (`self.training is False` while `self.G.training is
            # True`). Behaviourally inert -- Generator has no dropout or
            # batchnorm -- but the inconsistency would mislead anyone reading it.
            generator.train(self.training)
            self.G = generator

    @torch.no_grad()
    def generate_flat(self, seq_lengths: Tensor, batch_size: int) -> Dict[int, Tuple[Tensor, Tensor]]:
        """Generate raw HealthGym design matrices, grouped by sequence length.

        Returned before any static collapse, so measure_static_drift can see
        how much the per-timestep static features move.
        """
        out: Dict[int, Tuple[Tensor, Tensor]] = {}
        for length in torch.unique(seq_lengths).tolist():
            indices = (seq_lengths == length).nonzero(as_tuple=True)[0]
            chunks = []
            for start in range(0, len(indices), batch_size):
                n = len(indices[start:start + batch_size])
                z = torch.rand((n, length, self.latent_dim), device=self.device)
                chunks.append(self.G(z).cpu())
            out[length] = (torch.cat(chunks, dim=0), indices.cpu())
        return out

    @torch.no_grad()
    def generate(
        self, sample_size: int, seq_lengths: Tensor, batch_size: int
    ) -> Tuple[Tensor, Tensor]:
        """Mirrors TimeGAN.generate: (sample_size, n_static) and
        (sample_size, max_seq_len, n_temporal), categoricals index-valued,
        continuous in datamodule-scaler space, zeros beyond each length."""
        # Output is allocated by `sample_size` but written by indices derived
        # from `seq_lengths`, so a mismatch leaves rows silently all-zero rather
        # than raising -- an all-zero patient decodes to valid-looking level-0
        # codes and would corrupt a generated dataset invisibly. TimeGAN.generate
        # has the same requirement implicitly; state it.
        if int(sample_size) != int(seq_lengths.numel()):
            raise ValueError(
                f"sample_size {int(sample_size)} != seq_lengths.numel() "
                f"{int(seq_lengths.numel())}; every generated row is written by "
                f"the index of its own sequence length, so the surplus rows "
                f"would stay all-zero"
            )

        target = seq_lengths.device
        x_s = torch.zeros((sample_size, self.layout.n_static), dtype=torch.float32)
        x_t = torch.zeros(
            (sample_size, self.max_seq_len, self.layout.n_temporal), dtype=torch.float32
        )

        for length, (flat, indices) in self.generate_flat(seq_lengths.cpu(), batch_size).items():
            decoded_s, decoded_t = decode_flat(
                flat, self.layout, self.boxcox_params, self.features
            )
            x_s[indices] = decoded_s
            x_t[indices, :length] = decoded_t

        return x_s.to(target), x_t.to(target)


def measure_static_drift(flat_by_length, layout, boxcox_params, features) -> "pd.DataFrame":
    """How often HealthGym's per-timestep static features move within a patient.

    Measured before the timestep-0 collapse, over multi-visit patients only.
    Categorical features report the share of patients whose argmax changes;
    continuous features report mean within-patient spread in raw clinical
    units. The real cohort and TimeHealthGAN are 0 by construction.

    Five patient-level summaries land on `.attrs`, and WHICH PAIR IS QUOTED
    MATTERS:

      multi_visit_patients
          the denominator of everything below. If it would be 0 -- no length
          group of length >= 2 -- this raises rather than returning a report of
          zeros, which reads exactly like "measured, and there is no drift".

      patients_with_any_change
      mean_features_changed
          over ALL 28 statics, continuous included, and therefore dominated by
          continuous jitter. A continuous static counts as moved at 1e-6 raw
          units, which any generator clears at essentially every patient, so
          patients_with_any_change reads 1.0 and mean_features_changed never
          falls below 3 (this cohort has 3 continuous statics) regardless of
          what the model learned. Neither may be quoted without saying so.

      patients_with_any_categorical_change
      mean_categorical_features_changed
          over the 25 categorical statics only. These are the numbers that
          answer "does a generated patient change gender or onset type between
          visits", i.e. the paper-facing pair.

    Neither categorical-only figure can be recovered from the returned rows.
    The rows are per-*feature* rates; these are per-*patient* aggregates over
    slots, and the flat tensors they are accumulated from are out of scope by
    the time a caller holds the frame.

    `features` is unused -- everything the measurement needs comes from the flat
    tensor and the layout -- and is accepted only to keep the signature parallel
    with `decode_flat`.
    """
    static_slots = [s for s in layout.slots if s.temporality == "static"]

    changed_counts = {slot.name: 0 for slot in static_slots}
    spreads = {slot.name: [] for slot in static_slots}
    patients = 0
    patients_with_any = 0
    features_changed_total = 0
    patients_with_any_categorical = 0
    categorical_features_changed_total = 0

    for length, (flat, _) in flat_by_length.items():
        if length < 2:
            continue
        patients += flat.shape[0]
        per_patient_changed = torch.zeros(flat.shape[0])
        per_patient_categorical_changed = torch.zeros(flat.shape[0])

        for slot in static_slots:
            if slot.kind == "real":
                params = boxcox_params[slot.name]
                column = flat[:, :, slot.start]
                # Take the extremes in encoded space and invert only those two,
                # rather than inverting every timestep and taking extremes of
                # the result. Equivalent in exact arithmetic (`range` > 0 and the
                # Box-Cox inverse is strictly increasing for every lambda), but
                # not in float32: torch.pow over an (n, L) buffer switches
                # between its vectorised body and its scalar tail at a boundary
                # falling at a different position inside each row, so
                # bit-identical inputs come back differing by one ULP. On the
                # real cohort, whose encoded static column IS bit-identical
                # across a patient's visits, that manufactured 3.8e-6 to 7.6e-6
                # kg of Weight -- above the 1e-6 threshold below -- for 15 of
                # 1034 patients, reporting 1.45% drift for a cohort that is 0% by
                # construction. Inverting two separately allocated (n,) tensors
                # puts element i on the same code path in both calls, so a
                # constant column yields exactly 0.0; check_static_drift pins
                # that at cohort scale.
                lo = column.min(dim=1).values
                hi = column.max(dim=1).values
                raw_lo = inverse_boxcox_torch(
                    lo * params["range"] + params["min"], params["lambda"], params["eps"]
                )
                raw_hi = inverse_boxcox_torch(
                    hi * params["range"] + params["min"], params["lambda"], params["eps"]
                )
                spread = (raw_hi - raw_lo).abs()
                spreads[slot.name].extend(spread.tolist())
                moved = spread > 1e-6
            else:
                codes = flat[:, :, slot.start:slot.end].argmax(dim=-1)
                moved = (codes != codes[:, :1]).any(dim=1)
                spreads[slot.name].extend([float("nan")] * flat.shape[0])

            changed_counts[slot.name] += int(moved.sum().item())
            per_patient_changed += moved.float()
            if slot.kind != "real":
                per_patient_categorical_changed += moved.float()

        patients_with_any += int((per_patient_changed > 0).sum().item())
        features_changed_total += float(per_patient_changed.sum().item())
        patients_with_any_categorical += int(
            (per_patient_categorical_changed > 0).sum().item()
        )
        categorical_features_changed_total += float(
            per_patient_categorical_changed.sum().item()
        )

    # Every rate below divides by `patients`. Guarding each division with
    # `if patients else 0.0` produces a report that is character for character
    # what a perfectly stable generator produces, with only
    # multi_visit_patients == 0 to tell the two apart. "No drift" is the
    # flattering reading and these numbers go in the paper; refuse to emit it.
    if patients == 0:
        raise ValueError(
            "measure_static_drift was given no multi-visit patients "
            f"({len(flat_by_length)} length groups, lengths "
            f"{sorted(flat_by_length)}), so every drift rate would be 0/0. "
            f"An all-zero report is indistinguishable from a measured absence "
            f"of drift; pass at least one length group with length >= 2"
        )

    rows = []
    for slot in static_slots:
        values = [v for v in spreads[slot.name] if v == v]  # drop NaN
        rows.append(
            {
                "feature": slot.name,
                "kind": "continuous" if slot.kind == "real" else "categorical",
                "change_rate": changed_counts[slot.name] / patients,
                "mean_spread_raw_units": (sum(values) / len(values)) if values else float("nan"),
            }
        )

    report = pd.DataFrame(rows).sort_values("change_rate", ascending=False).reset_index(drop=True)
    report.attrs["multi_visit_patients"] = patients
    report.attrs["patients_with_any_change"] = patients_with_any / patients
    report.attrs["mean_features_changed"] = features_changed_total / patients
    report.attrs["patients_with_any_categorical_change"] = (
        patients_with_any_categorical / patients
    )
    report.attrs["mean_categorical_features_changed"] = (
        categorical_features_changed_total / patients
    )
    return report
