"""AI prevalence distributions and ground-truth detector calibration metrics."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from reelscope.models import AI_POSITIVE_LABELS, VALID_AI_LABELS
from reelscope.storage.db import Database
from reelscope.utils import clamp


@dataclass(slots=True)
class CalibrationMetrics:
    """Validation metrics comparing automated detector predictions against human ground truth."""

    sample_size: int
    accuracy: float
    macro_f1: float
    cohens_kappa: float
    binary_precision: float
    binary_recall: float
    binary_f1: float
    specificity: float
    rogan_gladen_adjusted_prevalence: float | None
    per_class_metrics: pd.DataFrame
    confusion_matrix: pd.DataFrame


@dataclass(slots=True)
class AIAnalyticsResult:
    """Aggregated AI classification metrics across all assessed Reels."""

    detector_version: str | None
    total_assessed: int
    overall_ai_share: float
    overall_ai_share_excluding_uncertain: float | None
    label_distribution: pd.DataFrame
    by_source_distribution: pd.DataFrame
    confidence_by_label: pd.DataFrame
    signal_coverage: dict[str, float]
    calibration: CalibrationMetrics | None


def _compute_calibration(
    paired: list[tuple[str, str]],
    apparent_binary_rate: float | None,
) -> CalibrationMetrics:
    """Compute 5-class confusion matrix, macro F1, Cohen's kappa, and Rogan-Gladen estimate."""
    labels = list(VALID_AI_LABELS)
    cm = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for true_lbl, pred_lbl in paired:
        if true_lbl in cm.index and pred_lbl in cm.columns:
            cm.loc[true_lbl, pred_lbl] += 1

    n = len(paired)
    correct = sum(1 for t, p in paired if t == p)
    accuracy = correct / n if n > 0 else 0.0

    # Cohen's kappa
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    expected_agree = (
        sum(float(row_sums[lbl]) * float(col_sums[lbl]) for lbl in labels) / float(n * n)
        if n > 0
        else 0.0
    )
    cohens_kappa = (
        (accuracy - expected_agree) / (1.0 - expected_agree)
        if (1.0 - expected_agree) > 1e-12
        else 1.0
    )

    # Per-class precision, recall, F1
    per_class_rows = []
    f1_for_present_classes: list[float] = []
    for lbl in labels:
        tp = int(cm.loc[lbl, lbl])
        support = int(row_sums[lbl])
        pred_total = int(col_sums[lbl])
        precision = tp / pred_total if pred_total > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class_rows.append(
            {
                "label": lbl,
                "support": support,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
        if support > 0 or pred_total > 0:
            f1_for_present_classes.append(f1)

    macro_f1 = (
        sum(f1_for_present_classes) / len(f1_for_present_classes) if f1_for_present_classes else 0.0
    )

    # Binary AI-positive vs human (excluding uncertain ground truth)
    tp_bin = fp_bin = tn_bin = fn_bin = 0
    for true_lbl, pred_lbl in paired:
        if true_lbl == "uncertain":
            continue
        true_ai = true_lbl in AI_POSITIVE_LABELS
        pred_ai = pred_lbl in AI_POSITIVE_LABELS
        if true_ai and pred_ai:
            tp_bin += 1
        elif not true_ai and pred_ai:
            fp_bin += 1
        elif not true_ai and not pred_ai:
            tn_bin += 1
        else:
            fn_bin += 1

    bin_precision = tp_bin / (tp_bin + fp_bin) if (tp_bin + fp_bin) > 0 else 0.0
    bin_recall = tp_bin / (tp_bin + fn_bin) if (tp_bin + fn_bin) > 0 else 0.0
    bin_f1 = (
        (2.0 * bin_precision * bin_recall) / (bin_precision + bin_recall)
        if (bin_precision + bin_recall) > 0
        else 0.0
    )
    specificity = tn_bin / (tn_bin + fp_bin) if (tn_bin + fp_bin) > 0 else 0.0

    # Rogan-Gladen prevalence adjustment when detector is informative (sens + spec > 1.05)
    rg_prevalence: float | None = None
    denom = bin_recall + specificity - 1.0
    if apparent_binary_rate is not None and denom > 0.05:
        rg_prevalence = round(clamp((apparent_binary_rate + specificity - 1.0) / denom), 4)

    return CalibrationMetrics(
        sample_size=n,
        accuracy=round(accuracy, 4),
        macro_f1=round(macro_f1, 4),
        cohens_kappa=round(cohens_kappa, 4),
        binary_precision=round(bin_precision, 4),
        binary_recall=round(bin_recall, 4),
        binary_f1=round(bin_f1, 4),
        specificity=round(specificity, 4),
        rogan_gladen_adjusted_prevalence=rg_prevalence,
        per_class_metrics=pd.DataFrame(per_class_rows),
        confusion_matrix=cm,
    )


def compute_ai_analytics(
    db: Database,
    detector_version: str | None = None,
) -> AIAnalyticsResult:
    """Compute AI classification distributions, signal coverage, and calibration metrics."""
    resolved_version = detector_version or db.get_latest_detector_version()
    assessments = db.list_assessments(detector_version=resolved_version)

    if not assessments:
        return AIAnalyticsResult(
            detector_version=resolved_version,
            total_assessed=0,
            overall_ai_share=0.0,
            overall_ai_share_excluding_uncertain=None,
            label_distribution=pd.DataFrame(
                columns=["final_label", "count", "pct", "mean_confidence"]
            ),
            by_source_distribution=pd.DataFrame(
                columns=["source", "final_label", "count", "pct_within_source"]
            ),
            confidence_by_label=pd.DataFrame(columns=["final_label", "confidence", "source"]),
            signal_coverage={"visual_pct": 0.0, "audio_pct": 0.0, "metadata_flag_pct": 0.0},
            calibration=None,
        )

    reels_by_id = {r.reel_id: r for r in db.list_reels()}
    rows = []
    for a in assessments:
        reel = reels_by_id.get(a.reel_id)
        rows.append(
            {
                "reel_id": a.reel_id,
                "source": reel.source if reel is not None else "unknown",
                "final_label": a.final_label,
                "confidence": a.confidence,
                "has_visual": int(a.visual_score is not None),
                "has_audio": int(a.audio_score is not None),
                "metadata_flag": int(a.metadata_flag),
                "is_ai": int(a.final_label in AI_POSITIVE_LABELS),
            }
        )

    df = pd.DataFrame(rows)
    total = len(df)
    ai_total = int(df["is_ai"].sum())
    overall_ai_share = round(ai_total / total, 4)

    non_uncertain = df[df["final_label"] != "uncertain"]
    overall_ai_excl: float | None = (
        round(float(non_uncertain["is_ai"].sum()) / float(len(non_uncertain)), 4)
        if not non_uncertain.empty
        else None
    )

    # Label distribution (all 5 labels in canonical order)
    dist_rows = []
    for lbl in VALID_AI_LABELS:
        sub = df[df["final_label"] == lbl]
        cnt = len(sub)
        dist_rows.append(
            {
                "final_label": lbl,
                "count": cnt,
                "pct": round(cnt / total * 100.0, 2),
                "mean_confidence": round(float(sub["confidence"].mean()), 4) if cnt > 0 else 0.0,
            }
        )
    label_distribution = pd.DataFrame(dist_rows)

    # Source breakdown (dm, feed, both)
    src_rows = []
    for src in ("feed", "dm", "both"):
        sub_src = df[df["source"] == src]
        if sub_src.empty:
            continue
        src_n = len(sub_src)
        for lbl in VALID_AI_LABELS:
            cnt = int((sub_src["final_label"] == lbl).sum())
            src_rows.append(
                {
                    "source": src,
                    "final_label": lbl,
                    "count": cnt,
                    "pct_within_source": round(cnt / src_n * 100.0, 2),
                }
            )
    by_source_distribution = (
        pd.DataFrame(src_rows)
        if src_rows
        else pd.DataFrame(columns=["source", "final_label", "count", "pct_within_source"])
    )

    confidence_by_label = df[["final_label", "confidence", "source"]].copy()

    signal_coverage = {
        "visual_pct": round(float(df["has_visual"].mean()) * 100.0, 2),
        "audio_pct": round(float(df["has_audio"].mean()) * 100.0, 2),
        "metadata_flag_pct": round(float(df["metadata_flag"].mean()) * 100.0, 2),
    }

    # Ground-truth calibration
    gt_by_id = {g.reel_id: g.human_label for g in db.list_ground_truth()}
    paired = [(gt_by_id[a.reel_id], a.final_label) for a in assessments if a.reel_id in gt_by_id]
    calibration = _compute_calibration(paired, overall_ai_excl) if paired else None

    return AIAnalyticsResult(
        detector_version=resolved_version,
        total_assessed=total,
        overall_ai_share=overall_ai_share,
        overall_ai_share_excluding_uncertain=overall_ai_excl,
        label_distribution=label_distribution,
        by_source_distribution=by_source_distribution,
        confidence_by_label=confidence_by_label,
        signal_coverage=signal_coverage,
        calibration=calibration,
    )
