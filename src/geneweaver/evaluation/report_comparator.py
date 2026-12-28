"""Deterministic comparator for GeneWeaver CHANGE-seq evaluation reports (JSON and Markdown)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union


DEFAULT_FLOAT_TOLERANCE = 1e-9


class ReportInputError(ValueError):
    """Raised when an evaluation report cannot be loaded or parsed."""


@dataclass(frozen=True)
class FieldComparison:
    """Comparison outcome for a single canonical report field."""

    field_path: str
    kind: str  # "int" | "float" | "set"
    status: str  # "MATCH" | "DIFF" | "MISSING_IN_CANDIDATE" | "ADDED"
    baseline_value: Any
    candidate_value: Any
    abs_diff: Optional[float] = None
    exact_match: Optional[bool] = None
    tolerance: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_path": self.field_path,
            "kind": self.kind,
            "status": self.status,
            "baseline_value": _json_safe(self.baseline_value),
            "candidate_value": _json_safe(self.candidate_value),
            "abs_diff": self.abs_diff,
            "exact_match": self.exact_match,
            "tolerance": self.tolerance,
        }


@dataclass(frozen=True)
class ReportComparisonResult:
    """Complete deterministic comparison result between two CHANGE-seq evaluation reports."""

    baseline_path: str
    candidate_path: str
    baseline_format: str
    candidate_format: str
    float_tolerance: float
    compared_fields: Tuple[str, ...]
    comparisons: Tuple[FieldComparison, ...]
    informational: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    notes: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def diffs(self) -> Tuple[FieldComparison, ...]:
        return tuple(c for c in self.comparisons if c.status == "DIFF")

    @property
    def missing_in_candidate(self) -> Tuple[FieldComparison, ...]:
        return tuple(c for c in self.comparisons if c.status == "MISSING_IN_CANDIDATE")

    @property
    def added(self) -> Tuple[FieldComparison, ...]:
        return tuple(c for c in self.comparisons if c.status == "ADDED")

    @property
    def matches(self) -> Tuple[FieldComparison, ...]:
        return tuple(c for c in self.comparisons if c.status == "MATCH")

    @property
    def is_identical_within_tolerance(self) -> bool:
        return len(self.diffs) == 0 and len(self.missing_in_candidate) == 0

    @property
    def exit_code(self) -> int:
        return 0 if self.is_identical_within_tolerance else 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_path": self.baseline_path,
            "candidate_path": self.candidate_path,
            "baseline_format": self.baseline_format,
            "candidate_format": self.candidate_format,
            "float_tolerance": self.float_tolerance,
            "status": "IDENTICAL" if self.is_identical_within_tolerance else "DIFFERENCES",
            "exit_code": self.exit_code,
            "summary_counts": {
                "compared": len(self.compared_fields),
                "matched": len(self.matches),
                "diffs": len(self.diffs),
                "missing_in_candidate": len(self.missing_in_candidate),
                "added": len(self.added),
            },
            "compared_fields": list(self.compared_fields),
            "comparisons": [c.to_dict() for c in self.comparisons],
            "informational": self.informational,
            "notes": list(self.notes),
        }

    def format_markdown(self) -> str:
        status_label = "IDENTICAL (within tolerance)" if self.is_identical_within_tolerance else "DIFFERENCES DETECTED"
        lines: List[str] = [
            "# GeneWeaver Evaluation Report Comparison",
            "",
            f"- **Status**: `{status_label}` (exit code `{self.exit_code}`)",
            f"- **Baseline**: `{self.baseline_path}` (`{self.baseline_format}`)",
            f"- **Candidate**: `{self.candidate_path}` (`{self.candidate_format}`)",
            f"- **Float Tolerance**: `{self.float_tolerance:g}` (integers require exact match)",
            (
                f"- **Counts**: compared=`{len(self.compared_fields)}`, matched=`{len(self.matches)}`, "
                f"diffs=`{len(self.diffs)}`, missing=`{len(self.missing_in_candidate)}`, added=`{len(self.added)}`"
            ),
            "",
        ]
        if self.notes:
            lines.append("## Notes")
            lines.append("")
            for note in self.notes:
                lines.append(f"- {note}")
            lines.append("")

        failures = [c for c in self.comparisons if c.status in ("DIFF", "MISSING_IN_CANDIDATE")]
        lines.append("## Differences & Missing Fields")
        lines.append("")
        if not failures:
            lines.append("None.")
        else:
            lines.append("| Field | Status | Baseline | Candidate | Abs Diff |")
            lines.append("|---|---|---|---|---|")
            for c in failures:
                diff_str = f"{c.abs_diff:.3e}" if c.abs_diff is not None else "—"
                lines.append(
                    f"| `{c.field_path}` | `{c.status}` | `{c.baseline_value}` | `{c.candidate_value}` | `{diff_str}` |"
                )
        lines.append("")

        if self.added:
            lines.append("## Added Fields (Informational, Not a Failure)")
            lines.append("")
            for c in self.added:
                lines.append(f"- `{c.field_path}`: `{c.candidate_value}`")
            lines.append("")

        if self.informational:
            lines.append("## Informational Telemetry (Never Pass/Fail)")
            lines.append("")
            lines.append("| Metric | Baseline | Candidate |")
            lines.append("|---|---|---|")
            for key in sorted(self.informational.keys()):
                row = self.informational[key]
                lines.append(f"| `{key}` | `{row.get('baseline')}` | `{row.get('candidate')}` |")
            lines.append("")

        lines.append("## Fields Compared")
        lines.append("")
        for fp in self.compared_fields:
            lines.append(f"- `{fp}`")
        lines.append("")
        return "\n".join(lines)


def _json_safe(val: Any) -> Any:
    if isinstance(val, float) and math.isnan(val):
        return "NaN"
    return val


def _parse_int(text: str) -> int:
    return int(text.strip().replace(",", ""))


def _parse_optional_float(text: str) -> Optional[float]:
    clean = text.strip().replace(",", "")
    low = clean.lower()
    if low in ("n/a", "na", "none", "null", "") or low.startswith("unavailable"):
        return None
    if low == "nan":
        return math.nan
    return float(clean)


def _is_missing_or_nan(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def _flatten_json_report(raw: Dict[str, Any]) -> Tuple[Dict[str, Tuple[str, Any]], Dict[str, Any]]:
    """Extracts canonical comparable fields and informational telemetry from JSON report."""
    if not isinstance(raw, dict):
        raise ReportInputError("JSON report root must be an object")

    fields: Dict[str, Tuple[str, Any]] = {}
    info: Dict[str, Any] = {}

    meta = raw.get("metadata")
    if isinstance(meta, dict):
        for k in ("guides_discovered", "guides_succeeded", "guides_failed"):
            if k in meta and meta[k] is not None:
                fields[f"metadata.{k}"] = ("int", int(meta[k]))
        for k in ("total_elapsed_seconds", "peak_rss_mb", "peak_python_tracemalloc_mb"):
            if k in meta:
                info[f"metadata.{k}"] = meta[k]

    val = raw.get("validation_report")
    if isinstance(val, dict):
        if "total_records" in val and val["total_records"] is not None:
            fields["validation.total_records"] = ("int", int(val["total_records"]))
        cls_counts = val.get("classification_counts")
        if isinstance(cls_counts, dict):
            for k, v in cls_counts.items():
                fields[f"validation.classification.{k}"] = ("int", int(v))
        for k in ("parity_checked", "parity_matched", "parity_mismatch_count"):
            if k in val and val[k] is not None:
                fields[f"validation.{k}"] = ("int", int(val[k]))

    for key, label in (("strict_report", "STRICT"), ("relaxed_report", "RELAXED")):
        rep = raw.get(key)
        if not isinstance(rep, dict):
            continue
        prefix = f"profile.{label}"
        for ik in (
            "out_of_profile_gapless_count",
            "recoverable_count",
            "recovered_count",
            "missed_count",
            "sequence_discrepancy_count",
            "macro_recall_guide_count",
            "spearman_sample_size",
        ):
            if ik in rep and rep[ik] is not None:
                fields[f"{prefix}.{ik}"] = ("int", int(rep[ik]))

        if "overall_recall" in rep and rep["overall_recall"] is not None:
            fields[f"{prefix}.overall_recall"] = ("float", float(rep["overall_recall"]))
        if "spearman_rho" in rep:
            v = rep["spearman_rho"]
            fields[f"{prefix}.spearman_rho"] = ("float", float(v) if v is not None else None)

        for map_key, field_sub in (("recall_at_k", "micro_recall_at_k"), ("macro_recall_at_k", "macro_recall_at_k")):
            rmap = rep.get(map_key)
            if isinstance(rmap, dict):
                for k_str, r_val in rmap.items():
                    fields[f"{prefix}.{field_sub}.K{k_str}"] = ("float", float(r_val))

        wg = rep.get("within_guide_spearman")
        if isinstance(wg, dict):
            if "eligible_guide_count" in wg and wg["eligible_guide_count"] is not None:
                fields[f"{prefix}.within_guide_spearman.eligible_guide_count"] = (
                    "int",
                    int(wg["eligible_guide_count"]),
                )
            for fk in ("median", "mean"):
                if fk in wg:
                    v = wg[fk]
                    fields[f"{prefix}.within_guide_spearman.{fk}"] = (
                        "float",
                        float(v) if v is not None else None,
                    )

        by_guide = rep.get("by_guide")
        if isinstance(by_guide, dict):
            fields[f"{prefix}.guide_set"] = ("set", tuple(sorted(by_guide.keys())))

        for strat_key in ("by_mismatch_count", "by_pam_category"):
            smap = rep.get(strat_key)
            if isinstance(smap, dict):
                for s_name, s_obj in smap.items():
                    if isinstance(s_obj, dict):
                        if "recoverable_count" in s_obj:
                            fields[f"{prefix}.{strat_key}.{s_name}.recoverable"] = (
                                "int",
                                int(s_obj["recoverable_count"]),
                            )
                        if "recovered_count" in s_obj:
                            fields[f"{prefix}.{strat_key}.{s_name}.recovered"] = (
                                "int",
                                int(s_obj["recovered_count"]),
                            )

    if not fields:
        raise ReportInputError("JSON report contains no recognizable CHANGE-seq evaluation fields")
    return fields, info


def _parse_markdown_summary(text: str) -> Tuple[Dict[str, Tuple[str, Any]], Dict[str, Any]]:
    """Parses a GeneWeaver Markdown evaluation summary robustly (CRLF/LF tolerant)."""
    norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
    fields: Dict[str, Tuple[str, Any]] = {}
    info: Dict[str, Any] = {}

    section = "HEADER"
    in_mismatch = False
    in_pam = False

    for raw_line in norm_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("## "):
            hdr = line[3:].strip().lower()
            in_mismatch = False
            in_pam = False
            if "dataset classification" in hdr:
                section = "CLASSIFICATION"
            elif "strict profile" in hdr:
                section = "STRICT"
            elif "relaxed profile" in hdr:
                section = "RELAXED"
            else:
                section = "OTHER"
            continue

        if section == "HEADER":
            m = re.match(
                r"^-\s+\*\*Guides Discovered / Succeeded / Failed\*\*:\s*([\d,]+)\s*/\s*([\d,]+)\s*/\s*([\d,]+)",
                line,
                re.IGNORECASE,
            )
            if m:
                fields["metadata.guides_discovered"] = ("int", _parse_int(m.group(1)))
                fields["metadata.guides_succeeded"] = ("int", _parse_int(m.group(2)))
                fields["metadata.guides_failed"] = ("int", _parse_int(m.group(3)))
                continue
            m = re.match(r"^-\s+\*\*Total Elapsed Time\*\*:\s*(.+)$", line, re.IGNORECASE)
            if m:
                info["metadata.total_elapsed_seconds"] = m.group(1).strip()
                continue
            m = re.match(r"^-\s+\*\*Peak Process RSS\*\*:\s*(.+)$", line, re.IGNORECASE)
            if m:
                info["metadata.peak_rss_mb"] = m.group(1).strip()
                continue
            m = re.match(r"^-\s+\*\*Peak Python Heap.*?\*\*:\s*(.+)$", line, re.IGNORECASE)
            if m:
                info["metadata.peak_python_tracemalloc_mb"] = m.group(1).strip()
                continue

        elif section == "CLASSIFICATION":
            m = re.match(r"^-\s+\*\*Total Table 3 Records\*\*:\s*([\d,]+)", line, re.IGNORECASE)
            if m:
                fields["validation.total_records"] = ("int", _parse_int(m.group(1)))
                continue
            m = re.match(r"^-\s+`([^`]+)`:\s*([\d,]+)$", line)
            if m:
                fields[f"validation.classification.{m.group(1).strip()}"] = ("int", _parse_int(m.group(2)))
                continue
            m = re.match(
                r"^-\s+\*\*FASTA Sequence Parity\*\*:\s*([\d,]+)\s*/\s*([\d,]+)",
                line,
                re.IGNORECASE,
            )
            if m:
                fields["validation.parity_matched"] = ("int", _parse_int(m.group(1)))
                fields["validation.parity_checked"] = ("int", _parse_int(m.group(2)))
                continue

        elif section in ("STRICT", "RELAXED"):
            prefix = f"profile.{section}"
            if re.match(r"^-\s+\*\*By Mismatch Count\*\*:", line, re.IGNORECASE):
                in_mismatch, in_pam = True, False
                continue
            if re.match(r"^-\s+\*\*By PAM Category\*\*:", line, re.IGNORECASE):
                in_mismatch, in_pam = False, True
                continue
            if line.startswith("- **"):
                in_mismatch, in_pam = False, False

            if in_mismatch:
                m = re.match(r"^-\s+`([^`]+)\s+mm`:\s*([\d,]+)/([\d,]+)", line)
                if m:
                    mm_k = m.group(1).strip()
                    fields[f"{prefix}.by_mismatch_count.{mm_k}.recovered"] = ("int", _parse_int(m.group(2)))
                    fields[f"{prefix}.by_mismatch_count.{mm_k}.recoverable"] = ("int", _parse_int(m.group(3)))
                continue
            if in_pam:
                m = re.match(r"^-\s+`([^`]+)`:\s*([\d,]+)/([\d,]+)", line)
                if m:
                    pam_k = m.group(1).strip()
                    fields[f"{prefix}.by_pam_category.{pam_k}.recovered"] = ("int", _parse_int(m.group(2)))
                    fields[f"{prefix}.by_pam_category.{pam_k}.recoverable"] = ("int", _parse_int(m.group(3)))
                continue

            m = re.match(r"^-\s+\*\*Recoverable Denominator\*\*:\s*([\d,]+)", line, re.IGNORECASE)
            if m:
                fields[f"{prefix}.recoverable_count"] = ("int", _parse_int(m.group(1)))
                continue
            m = re.match(r"^-\s+\*\*Recovered / Missed\*\*:\s*([\d,]+)\s*/\s*([\d,]+)", line, re.IGNORECASE)
            if m:
                fields[f"{prefix}.recovered_count"] = ("int", _parse_int(m.group(1)))
                fields[f"{prefix}.missed_count"] = ("int", _parse_int(m.group(2)))
                continue
            m = re.match(r"^-\s+\*\*Overall Recall\*\*:\s*([0-9.eE+-]+)", line, re.IGNORECASE)
            if m:
                fields[f"{prefix}.overall_recall"] = ("float", float(m.group(1)))
                continue
            m = re.match(r"^-\s+\*\*Out-of-Profile Gapless Excluded\*\*:\s*([\d,]+)", line, re.IGNORECASE)
            if m:
                fields[f"{prefix}.out_of_profile_gapless_count"] = ("int", _parse_int(m.group(1)))
                continue
            m = re.match(r"^-\s+\*\*Recall@K \(micro\)\*\*:\s*(.+)$", line, re.IGNORECASE)
            if m:
                for k_str, v_str in re.findall(r"R@(\d+)=([0-9.eE+-]+)", m.group(1)):
                    fields[f"{prefix}.micro_recall_at_k.K{k_str}"] = ("float", float(v_str))
                continue
            m = re.match(
                r"^-\s+\*\*Recall@K \(macro(?:,\s*n=(\d+)\s*guides)?\)\*\*:\s*(.+)$",
                line,
                re.IGNORECASE,
            )
            if m:
                if m.group(1) is not None:
                    fields[f"{prefix}.macro_recall_guide_count"] = ("int", int(m.group(1)))
                for k_str, v_str in re.findall(r"R@(\d+)=([0-9.eE+-]+)", m.group(2)):
                    fields[f"{prefix}.macro_recall_at_k.K{k_str}"] = ("float", float(v_str))
                continue
            m = re.match(
                r"^-\s+\*\*Spearman Correlation.*?\*\*:\s*rho=([^(\s]+)\s*\(n=(\d+)",
                line,
                re.IGNORECASE,
            )
            if m:
                fields[f"{prefix}.spearman_rho"] = ("float", _parse_optional_float(m.group(1)))
                fields[f"{prefix}.spearman_sample_size"] = ("int", int(m.group(2)))
                continue
            m = re.match(
                r"^-\s+\*\*Within-Guide Spearman.*?\*\*:\s*eligible=(\d+),\s*median=([^,\s]+),\s*mean=([^,\s]+)",
                line,
                re.IGNORECASE,
            )
            if m:
                fields[f"{prefix}.within_guide_spearman.eligible_guide_count"] = ("int", int(m.group(1)))
                fields[f"{prefix}.within_guide_spearman.median"] = ("float", _parse_optional_float(m.group(2)))
                fields[f"{prefix}.within_guide_spearman.mean"] = ("float", _parse_optional_float(m.group(3)))
                continue

    if not fields:
        raise ReportInputError("Markdown summary contains no recognizable CHANGE-seq evaluation fields")
    return fields, info


def load_evaluation_report(
    report_path: Union[str, Path],
) -> Tuple[str, Dict[str, Tuple[str, Any]], Dict[str, Any]]:
    """Loads a JSON or Markdown CHANGE-seq evaluation report into canonical fields."""
    path = Path(report_path)
    if not path.exists():
        raise ReportInputError(f"Report file not found: {path}")
    if not path.is_file():
        raise ReportInputError(f"Report path is not a file: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReportInputError(f"Failed reading report {path}: {exc}") from exc

    stripped = raw_text.lstrip()
    if path.suffix.lower() == ".json" or stripped.startswith("{"):
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ReportInputError(f"Invalid JSON in {path}: {exc}") from exc
        fields, info = _flatten_json_report(payload)
        return "json", fields, info

    fields, info = _parse_markdown_summary(raw_text)
    return "markdown", fields, info


def compare_evaluation_reports(
    baseline_path: Union[str, Path],
    candidate_path: Union[str, Path],
    float_tolerance: float = DEFAULT_FLOAT_TOLERANCE,
) -> ReportComparisonResult:
    """Deterministically compares two evaluation reports (JSON or Markdown) within tolerance."""
    if float_tolerance < 0.0 or math.isnan(float_tolerance):
        raise ReportInputError(f"float_tolerance must be non-negative, got {float_tolerance}")

    b_fmt, b_fields, b_info = load_evaluation_report(baseline_path)
    c_fmt, c_fields, c_info = load_evaluation_report(candidate_path)

    notes: List[str] = []
    if b_fmt != c_fmt:
        notes.append(
            f"Mixed formats ({b_fmt} vs {c_fmt}): Markdown summaries round floats (e.g. 4-6 decimals) "
            "and omit per-guide ID sets; set --float-tolerance appropriately when comparing MD vs JSON."
        )

    all_keys = sorted(set(b_fields.keys()) | set(c_fields.keys()))
    compared_fields: List[str] = []
    comparisons: List[FieldComparison] = []

    for key in all_keys:
        in_b = key in b_fields
        in_c = key in c_fields
        if in_b and not in_c:
            kind, b_val = b_fields[key]
            compared_fields.append(key)
            comparisons.append(
                FieldComparison(
                    field_path=key,
                    kind=kind,
                    status="MISSING_IN_CANDIDATE",
                    baseline_value=b_val,
                    candidate_value=None,
                )
            )
            continue
        if in_c and not in_b:
            kind, c_val = c_fields[key]
            comparisons.append(
                FieldComparison(
                    field_path=key,
                    kind=kind,
                    status="ADDED",
                    baseline_value=None,
                    candidate_value=c_val,
                )
            )
            continue

        b_kind, b_val = b_fields[key]
        c_kind, c_val = c_fields[key]
        compared_fields.append(key)

        if b_kind == "int" and c_kind == "int":
            is_match = int(b_val) == int(c_val)
            comparisons.append(
                FieldComparison(
                    field_path=key,
                    kind="int",
                    status="MATCH" if is_match else "DIFF",
                    baseline_value=b_val,
                    candidate_value=c_val,
                    exact_match=is_match,
                )
            )
        elif b_kind == "set" and c_kind == "set":
            is_match = tuple(b_val) == tuple(c_val)
            comparisons.append(
                FieldComparison(
                    field_path=key,
                    kind="set",
                    status="MATCH" if is_match else "DIFF",
                    baseline_value=list(b_val),
                    candidate_value=list(c_val),
                    exact_match=is_match,
                )
            )
        else:
            b_miss = _is_missing_or_nan(b_val)
            c_miss = _is_missing_or_nan(c_val)
            if b_miss and c_miss:
                exact = (b_val is None and c_val is None) or (
                    isinstance(b_val, float)
                    and isinstance(c_val, float)
                    and math.isnan(b_val)
                    and math.isnan(c_val)
                )
                comparisons.append(
                    FieldComparison(
                        field_path=key,
                        kind="float",
                        status="MATCH",
                        baseline_value=b_val,
                        candidate_value=c_val,
                        abs_diff=0.0,
                        exact_match=exact,
                        tolerance=float_tolerance,
                    )
                )
            elif b_miss or c_miss:
                comparisons.append(
                    FieldComparison(
                        field_path=key,
                        kind="float",
                        status="DIFF",
                        baseline_value=b_val,
                        candidate_value=c_val,
                        abs_diff=None,
                        exact_match=False,
                        tolerance=float_tolerance,
                    )
                )
            else:
                abs_diff = abs(float(b_val) - float(c_val))
                is_match = abs_diff <= float_tolerance
                comparisons.append(
                    FieldComparison(
                        field_path=key,
                        kind="float",
                        status="MATCH" if is_match else "DIFF",
                        baseline_value=float(b_val),
                        candidate_value=float(c_val),
                        abs_diff=abs_diff,
                        exact_match=(float(b_val) == float(c_val)),
                        tolerance=float_tolerance,
                    )
                )

    info_keys = sorted(set(b_info.keys()) | set(c_info.keys()))
    informational = {
        k: {"baseline": b_info.get(k), "candidate": c_info.get(k)} for k in info_keys
    }

    return ReportComparisonResult(
        baseline_path=str(baseline_path),
        candidate_path=str(candidate_path),
        baseline_format=b_fmt,
        candidate_format=c_fmt,
        float_tolerance=float_tolerance,
        compared_fields=tuple(compared_fields),
        comparisons=tuple(comparisons),
        informational=informational,
        notes=tuple(notes),
    )


def write_comparison_outputs(
    result: ReportComparisonResult,
    json_output_path: Optional[Union[str, Path]] = None,
    markdown_output_path: Optional[Union[str, Path]] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Writes JSON and/or Markdown diff reports, refusing to overwrite existing paths."""
    resolved_json: Optional[Path] = Path(json_output_path) if json_output_path else None
    resolved_md: Optional[Path] = Path(markdown_output_path) if markdown_output_path else None

    for out_p in (resolved_json, resolved_md):
        if out_p is not None and out_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output path: {out_p}")

    if resolved_json is not None:
        resolved_json.parent.mkdir(parents=True, exist_ok=True)
        resolved_json.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    if resolved_md is not None:
        resolved_md.parent.mkdir(parents=True, exist_ok=True)
        resolved_md.write_text(result.format_markdown(), encoding="utf-8")

    return resolved_json, resolved_md
