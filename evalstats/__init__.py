"""Statistics for model evals: intervals, paired comparisons, clustering, power."""
from .agreement import agreement_rate, cohens_kappa
from .clustered import ClusteredMean, clustered_mean, per_cluster_means
from .power import (
    minimum_detectable_difference,
    sample_size_for_margin,
    sample_size_paired,
    sample_size_two_proportions,
)
from .proportions import binomial_cdf, clopper_pearson_interval, wald_interval, wilson_interval, z_value
from .records import load_records, outcomes
from .report import Comparison, compare, format_report
from .resampling import bootstrap_ci, cluster_bootstrap_ci, paired_bootstrap
from .significance import mcnemar_exact, sign_flip_test

__all__ = [
    "ClusteredMean",
    "Comparison",
    "agreement_rate",
    "binomial_cdf",
    "bootstrap_ci",
    "clopper_pearson_interval",
    "cluster_bootstrap_ci",
    "clustered_mean",
    "cohens_kappa",
    "compare",
    "format_report",
    "load_records",
    "mcnemar_exact",
    "minimum_detectable_difference",
    "outcomes",
    "paired_bootstrap",
    "per_cluster_means",
    "sample_size_for_margin",
    "sample_size_paired",
    "sample_size_two_proportions",
    "sign_flip_test",
    "wald_interval",
    "wilson_interval",
    "z_value",
]
