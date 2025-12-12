from typing import List, Optional, Union, Literal

import torch
from msas_pytorch import msas
from timegan_pytorch import TimeGAN, TrainingStage
from torch import Tensor

from timehealthgan.metrics import PrognosisMetric


class TimeHealthGAN(TimeGAN):
    def __init__(self,
        *args,
        seq_length_weights: Optional[Tensor] = None,
        prognosis_k_days: int = 180,
        eval_targets: Union[Literal["all"], List[Literal["emsas", "C1", "C2", "C3", "C4", "C5"]]] = "all",
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.seq_length_weights = seq_length_weights
        self.prognosis_k_days = prognosis_k_days
        self.save_hyperparameters("seq_length_weights")
        self.save_hyperparameters("prognosis_k_days")

        if eval_targets == "all":
            eval_targets = ["emsas", 1, 2, 3, 4, 5]
            self.eval_targets = eval_targets
        else:
            assert all(x in ["emsas", "C1", "C2", "C3", "C4", "C5"] for x in eval_targets), "Invalid eval_targets"
            eval_targets = list(map(lambda x: x if x == "emsas" else int(x[1:]), eval_targets))
            self.eval_targets = eval_targets
        self.save_hyperparameters("eval_targets")

    def sample_sequence_lengths(self, sample_size: int) -> Tensor:
        return torch.multinomial(
            self.seq_length_weights, sample_size, replacement=True
        ).to(self.device)

    def on_validation_epoch_end(self) -> None:
        if self.training_stage == TrainingStage.JOINT:
            datamodule = self.trainer.datamodule
            train_ds = datamodule.train_dataset
            seq_lengths = train_ds[:][-1].to(self.device)

            with torch.no_grad():
                if self._has_static_data:
                    x_s_hat, x_t_hat = self.generate(
                        len(train_ds),
                        seq_lengths,
                        datamodule.batch_size,
                    )
                else:
                    x_t_hat = self.generate(
                        len(train_ds),
                        seq_lengths,
                        datamodule.batch_size,
                    )
                    x_s_hat = None
            
            x_t_hat[:, 0, -1] = 0.0

            seq_lengths_cpu = seq_lengths.cpu()

            metrics = {}

            for eval_type in self.hparams["eval_targets"]:
                if eval_type == "emsas":
                    discrete_temporal_features_indices = torch.LongTensor(
                        self.hparams["features"]
                        .temporal_features()
                        .categorical_features_indices()
                    )
                    discrete_temporal_features_num_categories = torch.LongTensor(
                        self.hparams["features"]
                        .temporal_features()
                        .categorical_features_num_categories()
                    )
                    discrete_static_features_indices = torch.LongTensor(
                        self.hparams["features"]
                        .static_features()
                        .categorical_features_indices()
                    )
                    discrete_static_features_num_categories = torch.LongTensor(
                        self.hparams["features"]
                        .static_features()
                        .categorical_features_num_categories()
                    )            
                    emsas = msas(
                        train_ds[:][1].cpu(),
                        x_t_hat.cpu(),
                        [torch.mean, torch.std, torch.median, torch.max, torch.min],
                        discrete_temporal_features_indices=discrete_temporal_features_indices
                        if discrete_temporal_features_indices.size(0)
                        else None,
                        discrete_temporal_features_num_categories=discrete_temporal_features_num_categories
                        if discrete_temporal_features_num_categories.size(0)
                        else None,
                        real_static_data=train_ds[:][0].cpu(),
                        synthetic_static_data=x_s_hat.cpu(),
                        discrete_static_features_indices=discrete_static_features_indices
                        if discrete_static_features_indices.size(0)
                        else None,
                        discrete_static_features_num_categories=discrete_static_features_num_categories
                        if discrete_static_features_num_categories.size(0)
                        else None,
                        enforce_temporal_shape=False,
                    ).item()
                    metrics["emsas"] = emsas
                else:
                    try:
                        train_ds_prog = datamodule.df_to_endpoint_tensor_dataset(
                            datamodule.sample_to_df(
                                x_s_hat.cpu(),
                                x_t_hat.cpu(),
                                seq_lengths_cpu,
                                transform_categorical=False,
                                transform_continuous=False,
                            ),
                            self.hparams["prognosis_k_days"],
                            eval_type,
                            scale_time_delta=True,
                        )
                        test_ds_prog = datamodule.df_to_endpoint_tensor_dataset(
                            datamodule.sample_to_df(
                                datamodule.test_dataset[:][0].cpu(),
                                datamodule.test_dataset[:][1].cpu(),
                                datamodule.test_dataset[:][-1].cpu(),
                                transform_categorical=False,
                                transform_continuous=False,
                            ),
                            self.hparams["prognosis_k_days"],
                            eval_type,
                            scale_time_delta=True,
                        )
                        p_metric = PrognosisMetric.compute(
                            train_ds_prog,
                            test_ds_prog,
                            enable_progress_bar=True,
                        )
                        metrics[eval_type] = p_metric
                    except Exception:
                        metrics[eval_type] = 0.0

            if "emsas" in self.hparams["eval_targets"] and len(self.hparams["eval_targets"]) > 1:
                self.log(
                    "val_metrics_agg",
                    0.5 * metrics["emsas"] + 0.5 * torch.mean(
                        torch.FloatTensor(
                            [metrics[eval_type] for eval_type in self.hparams["eval_targets"] if eval_type != "emsas"]
                        )
                    ),
                    prog_bar=True,
                )

            for key, value in metrics.items():
                suffix = ("C" if key != "emsas" else "") + str(key)
                self.log(f"val_{suffix}", value, prog_bar=True)
