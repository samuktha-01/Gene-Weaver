"""Evaluation metrics for experimental CHANGE-seq recovery and ranking agreement.

Important Negative-Site Limitation:
Experimentally detected CHANGE-seq sites represent cleavage events observed above assay read
thresholds (min 6 reads in Table 3). Undetected genomic loci are NOT confirmed true negatives.
Accordingly, this module computes recall, stratified recall, ranking recall@K, and Spearman
rank correlation between predicted scores and read counts, while deliberately omitting
precision, F1, and false-positive rates.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from geneweaver.evaluation.dataset_models import RecordClassification
from geneweaver.evaluation.prediction_comparator import ComparisonResult


@dataclass(frozen=True)
class StratifiedRecoveryMetric:
    """Recovery counts and recall within a single stratum (mismatch, PAM, or guide)."""

    stratum: str
    recoverable_count: int
    recovered_count: int
    missed_count: int
    recall: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "stratum": self.stratum,
            "recoverable_count": self.recoverable_count,
            "recovered_count": self.recovered_count,
            "missed_count": self.missed_count,
            "recall": round(self.recall, 6),
        }


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation summary for a single EvaluationProfile run."""

    profile_name: str
    total_experimental_records: int
    structural_exclusion_counts: Dict[str, int]
    out_of_profile_gapless_count: int
    recoverable_count: int
    recovered_count: int
    missed_count: int
    overall_recall: float
    sequence_discrepancy_count: int
    by_mismatch_count: Dict[int, StratifiedRecoveryMetric]
    by_pam_category: Dict[str, StratifiedRecoveryMetric]
    by_guide: Dict[str, StratifiedRecoveryMetric]
    recall_at_k: Dict[int, float]
    spearman_rho: Optional[float]
    spearman_p_value: Optional[float]
    spearman_sample_size: int
    spearman_note: str
    negative_site_caveat: str = (
        "Precision, F1, and false-positive rates are omitted because genomic loci absent "
        "from CHANGE-seq Table 3 are unconfirmed negatives rather than verified non-cleavage sites."
    )

    def to_dict(self) -> Dict[str, object]:
        return {
            "profile_name": self.profile_name,
            "total_experimental_records": self.total_experimental_records,
            "structural_exclusion_counts": dict(self.structural_exclusion_counts),
            "out_of_profile_gapless_count": self.out_of_profile_gapless_count,
            "recoverable_count": self.recoverable_count,
            "recovered_count": self.recovered_count,
            "missed_count": self.missed_count,
            "overall_recall": round(self.overall_recall, 6),
            "sequence_discrepancy_count": self.sequence_discrepancy_count,
            "by_mismatch_count": {
                str(k): v.to_dict() for k, v in self.by_mismatch_count.items()
            },
            "by_pam_category": {k: v.to_dict() for k, v in self.by_pam_category.items()},
            "by_guide": {k: v.to_dict() for k, v in self.by_guide.items()},
            "recall_at_k": {str(k): round(v, 6) for k, v in self.recall_at_k.items()},
            "spearman_rho": round(self.spearman_rho, 6) if self.spearman_rho is not None else None,
            "spearman_p_value": (
                round(self.spearman_p_value, 6) if self.spearman_p_value is not None else None
            ),
            "spearman_sample_size": self.spearman_sample_size,
            "spearman_note": self.spearman_note,
            "negative_site_caveat": self.negative_site_caveat,
        }

    def format_summary(self) -> str:
        """Formats a concise human-readable evaluation report."""
        lines = [
            f"=== GeneWeaver CHANGE-seq Evaluation ({self.profile_name}) ===",
            f"Total Table 3 records loaded  : {self.total_experimental_records:,}",
            f"Excluded structural/region    : {sum(self.structural_exclusion_counts.values()):,} "
            f"({self.structural_exclusion_counts})",
            f"Valid gapless out-of-profile  : {self.out_of_profile_gapless_count:,}",
            f"Recoverable denominator       : {self.recoverable_count:,}",
            f"Recovered / Missed            : {self.recovered_count:,} / {self.missed_count:,} "
            f"(Recall: {self.overall_recall:.4f})",
        ]
        if self.sequence_discrepancy_count:
            lines.append(f"Sequence discrepancies        : {self.sequence_discrepancy_count}")
        if self.recall_at_k:
            ratk = ", ".join(f"R@{k}={v:.4f}" for k, v in sorted(self.recall_at_k.items()))
            lines.append(f"Ranking Recall@K              : {ratk}")
        if self.spearman_rho is not None:
            lines.append(
                f"Spearman (score vs reads)     : rho={self.spearman_rho:.4f} "
                f"(n={self.spearman_sample_size}, p={self.spearman_p_value:.4g})"
            )
        else:
            lines.append(f"Spearman (score vs reads)     : N/A ({self.spearman_note})")
        lines.append(f"Note: {self.negative_site_caveat}")
        return "\n".join(lines)


def _rank_with_ties(values: Sequence[float]) -> np.ndarray:
    """Computes average ranks (1-based) matching SciPy Spearman tie handling."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_spearman_correlation(
    scores: Sequence[float],
    reads: Sequence[float],
    min_samples: int = 3,
) -> Tuple[Optional[float], Optional[float], int, str]:
    """Computes tie-aware Spearman correlation between predicted scores and CHANGE-seq reads."""
    n = len(scores)
    if n != len(reads):
        raise ValueError(f"Length mismatch: scores ({n}) vs reads ({len(reads)})")
    if n < min_samples:
        return None, None, n, f"Insufficient matched samples (n={n} < {min_samples})"

    if len(set(scores)) < 2 or len(set(reads)) < 2:
        return None, None, n, "Constant input values prevent correlation calculation"

    try:
        from scipy.stats import spearmanr  # type: ignore

        res = spearmanr(scores, reads)
        rho = float(res.statistic)
        pval = float(res.pvalue)
        if math.isnan(rho):
            return None, None, n, "Spearman correlation undefined (NaN)"
        return rho, None if math.isnan(pval) else pval, n, "Computed via scipy.stats.spearmanr"
    except ImportError:
        rx = _rank_with_ties(scores)
        ry = _rank_with_ties(reads)
        rx_c = rx - rx.mean()
        ry_c = ry - ry.mean()
        denom = float(np.sqrt(np.sum(rx_c * rx_c) * np.sum(ry_c * ry_c)))
        if denom == 0.0:
            return None, None, n, "Zero rank variance"
        rho = float(np.sum(rx_c * ry_c) / denom)
        return rho, None, n, "Computed via pure-NumPy average-rank Pearson (scipy unavailable)"


def _build_stratified_metric(
    key: str,
    total_count: int,
    recovered_count: int,
) -> StratifiedRecoveryMetric:
    recall = recovered_count / total_count if total_count > 0 else 0.0
    return StratifiedRecoveryMetric(
        stratum=key,
        recoverable_count=total_count,
        recovered_count=recovered_count,
        missed_count=total_count - recovered_count,
        recall=recall,
    )


def compute_evaluation_metrics(
    comparison: ComparisonResult,
    k_values: Tuple[int, ...] = (1, 5, 10, 20, 50, 100),
    min_spearman_samples: int = 3,
) -> EvaluationReport:
    """Computes overall recall, stratified recall, Recall@K, and Spearman correlation."""
    matched_keys = {
        pair.experimental.site_key.coordinate_key for pair in comparison.matched_pairs
    }

    mm_totals: Dict[int, int] = defaultdict(int)
    mm_recov: Dict[int, int] = defaultdict(int)
    pam_totals: Dict[str, int] = defaultdict(int)
    pam_recov: Dict[str, int] = defaultdict(int)
    guide_totals: Dict[str, int] = defaultdict(int)
    guide_recov: Dict[str, int] = defaultdict(int)

    for exp in comparison.recoverable_records:
        is_hit = exp.site_key.coordinate_key in matched_keys
        mm = exp.spacer_mismatch_count if exp.spacer_mismatch_count is not None else -1
        pam_label = exp.pam_category.value
        gid = exp.guide_id

        mm_totals[mm] += 1
        pam_totals[pam_label] += 1
        guide_totals[gid] += 1
        if is_hit:
            mm_recov[mm] += 1
            pam_recov[pam_label] += 1
            guide_recov[gid] += 1

    by_mm = {
        mm: _build_stratified_metric(str(mm), mm_totals[mm], mm_recov[mm])
        for mm in sorted(mm_totals.keys())
    }
    by_pam = {
        pam: _build_stratified_metric(pam, pam_totals[pam], pam_recov[pam])
        for pam in sorted(pam_totals.keys())
    }
    by_guide = {
        gid: _build_stratified_metric(gid, guide_totals[gid], guide_recov[gid])
        for gid in sorted(guide_totals.keys())
    }

    # Recall@K across recoverable records: fraction whose matched prediction has per-guide rank <= K
    recoverable_n = comparison.recoverable_count
    recall_at_k: Dict[int, float] = {}
    for k in sorted(k_values):
        if k <= 0:
            continue
        if recoverable_n == 0:
            recall_at_k[k] = 0.0
        else:
            hits_in_k = sum(
                1 for pair in comparison.matched_pairs if pair.prediction.rank <= k
            )
            recall_at_k[k] = hits_in_k / recoverable_n

    scores = [pair.prediction.score for pair in comparison.matched_pairs]
    reads = [float(pair.experimental.changeseq_reads) for pair in comparison.matched_pairs]
    rho, pval, sample_n, note = compute_spearman_correlation(
        scores=scores,
        reads=reads,
        min_samples=min_spearman_samples,
    )

    overall_recall = comparison.recovered_count / recoverable_n if recoverable_n > 0 else 0.0
    excl_str = {k.value: v for k, v in comparison.excluded_structural_counts.items()}

    return EvaluationReport(
        profile_name=comparison.profile.name,
        total_experimental_records=comparison.total_experimental_records,
        structural_exclusion_counts=excl_str,
        out_of_profile_gapless_count=len(comparison.excluded_out_of_profile_records),
        recoverable_count=recoverable_n,
        recovered_count=comparison.recovered_count,
        missed_count=comparison.missed_count,
        overall_recall=overall_recall,
        sequence_discrepancy_count=len(comparison.sequence_discrepancies),
        by_mismatch_count=by_mm,
        by_pam_category=by_pam,
        by_guide=by_guide,
        recall_at_k=recall_at_k,
        spearman_rho=rho,
        spearman_p_value=pval,
        spearman_sample_size=sample_n,
        spearman_note=note,
    )
