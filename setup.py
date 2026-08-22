from setuptools import setup
import re
from pathlib import Path


def get_version():
    with open(Path(__file__).parent / "timehealthgan" / "__init__.py") as f:
        for line in f:
            if line.startswith("__version__"):
                return re.split(r"['\"]", line)[1]


setup(
    name="timehealthgan",
    version=get_version(),
    description="A package containing TimeGAN models to generate mixed-type longitudinal clinical data.",
    author="Ruben Branco, Piero Fariselli, Sara Madeira",
    author_email="rmbranco@fc.ul.pt",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
    ],
    keywords="mixed-type longitudinal clinical data, generative models, deep learning",
    packages=[
        "timehealthgan",
        "timehealthgan.baselines",
    ],
    install_requires=[
        "torch==2.3.1",
        "lightning==2.2.2",
        "numpy==1.23.5",
        "pandas==1.5.3",
        "scikit-learn==1.4.2",
        # Pinned, not bare: scipy.stats.boxcox supplies the MLE lambda for all
        # four continuous features of the HealthGym V1 baseline
        # (timehealthgan/baselines/healthgym_v1.py:71), so a scipy release that
        # changes the optimiser moves lambda, moves the whole design matrix, and
        # moves every number the baseline reports. 1.15.2 is the version every
        # figure on this branch was produced with.
        "scipy==1.15.2",
        "timegan-pytorch",
        "torchmetrics",
    ],
    extras_require={
        "experiments": [
            "wandb==0.17.4",
            "rpy2==3.5.16",
            "seaborn==0.13.2",
            "msas-pytorch",
            "matplotlib==3.9.0",
            "tslearn==0.6.3",
            "optuna==4.3.0",
            "statsmodels==0.14.4",
            "ipykernel",
            "joblib",
            "tqdm",
            "openpyxl",
        ],
    },
    url="https://github.com/RubenBranco/TimeHealthGAN",
)
