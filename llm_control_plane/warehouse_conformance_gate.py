"""Raw-to-conformed warehouse batch contract & reconciliation gate."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Set

from .audit import canonical_json, sha256_hex


class WarehouseConformanceError(ValueError):
    """Raised when a warehouse conformance contract or input batch is invalid."""


class WarehouseSinkTimeoutError(RuntimeError):
    """Raised when a downstream warehouse sink fails or times out during batch commit."""


@dataclass(frozen=True)
class ColumnContract:
    """Validation specification for a single column in a conformed table."""

    name: str
    dtype: type
    nullable: bool = False
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[Set[Any]] = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise WarehouseConformanceError("column name must be non-empty")
        if self.min_value is not None and self.max_value is not None and self.min_value > self.max_value:
            raise WarehouseConformanceError(f"column '{self.name}' min_value exceeds max_value")


@dataclass(frozen=True)
class ConformanceTableContract:
    """Schema, primary-key deduplication, and domain contract for conformed batches."""

    table_name: str
    primary_key: str
    columns: Sequence[ColumnContract]
    deduplicate_keys: bool = True

    def __post_init__(self) -> None:
        if not self.table_name.strip():
            raise WarehouseConformanceError("table_name must be non-empty")
        if not self.columns:
            raise WarehouseConformanceError("columns must contain at least one ColumnContract")
        col_names = [col.name for col in self.columns]
        if len(col_names) != len(set(col_names)):
            raise WarehouseConformanceError("duplicate column names in contract")
        if self.primary_key not in col_names:
            raise WarehouseConformanceError(f"primary_key '{self.primary_key}' missing from columns")


@dataclass(frozen=True)
class ConformedBatchReport:
    """Reconciliation metrics and deterministic batch digest for a promoted batch."""

    table_name: str
    rows_in: int
    rows_out: int
    rows_rejected: int
    conformed_rows: List[Dict[str, Any]] = field(default_factory=list)
    rejected_rows: List[Dict[str, Any]] = field(default_factory=list)
    elapsed_ms: float = 0.0
    batch_digest: str = ""


class WarehouseSinkProtocol(Protocol):
    def write_conformed_batch(
        self,
        table_name: str,
        rows: List[Dict[str, Any]],
        batch_digest: str,
    ) -> int: ...


def _validate_value(col: ColumnContract, val: Any) -> Optional[str]:
    if val is None:
        return None if col.nullable else f"null value for non-nullable column '{col.name}'"

    if col.dtype in (int, float):
        if isinstance(val, bool) or (
            col.dtype is int and not isinstance(val, int)
        ) or (
            col.dtype is float and not isinstance(val, (int, float))
        ):
            return f"column '{col.name}' expected {col.dtype.__name__}, got {type(val).__name__}"
        if col.min_value is not None and val < col.min_value:
            return f"column '{col.name}' value {val} below min_value {col.min_value}"
        if col.max_value is not None and val > col.max_value:
            return f"column '{col.name}' value {val} above max_value {col.max_value}"
    elif not isinstance(val, col.dtype):
        return f"column '{col.name}' expected {col.dtype.__name__}, got {type(val).__name__}"

    if col.allowed_values is not None and val not in col.allowed_values:
        return f"column '{col.name}' value {val!r} not in allowed_values"

    return None


def evaluate_conformed_batch(
    rows: Sequence[Mapping[str, Any]],
    *,
    contract: ConformanceTableContract,
    sink: Optional[WarehouseSinkProtocol] = None,
) -> ConformedBatchReport:
    """Validate and promote raw warehouse records while preserving row conservation."""
    if not rows:
        raise WarehouseConformanceError("input batch must contain at least one row")

    t0 = time.perf_counter()
    conformed: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    seen_keys: Set[Any] = set()

    for idx, raw_row in enumerate(rows):
        if not isinstance(raw_row, Mapping):
            rejected.append({"row_index": idx, "row": raw_row, "reasons": ["row must be a mapping"]})
            continue

        row_dict = dict(raw_row)
        reasons: List[str] = []
        for col in contract.columns:
            err = _validate_value(col, row_dict.get(col.name))
            if err:
                reasons.append(err)

        pk_val = row_dict.get(contract.primary_key)
        if not reasons and contract.deduplicate_keys:
            if pk_val in seen_keys:
                reasons.append(f"duplicate primary_key '{pk_val}'")
            else:
                seen_keys.add(pk_val)

        if reasons:
            rejected.append({"row_index": idx, "row": row_dict, "reasons": reasons})
        else:
            conformed.append(row_dict)

    digest = sha256_hex(
        canonical_json(
            {
                "table_name": contract.table_name,
                "rows_in": len(rows),
                "rows_out": len(conformed),
                "rows_rejected": len(rejected),
                "conformed_rows": conformed,
            }
        )
    )

    if sink is not None and conformed:
        try:
            sink.write_conformed_batch(contract.table_name, list(conformed), digest)
        except Exception as exc:
            raise WarehouseSinkTimeoutError(
                f"warehouse sink commit failed for {contract.table_name}: {exc}"
            ) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return ConformedBatchReport(
        table_name=contract.table_name,
        rows_in=len(rows),
        rows_out=len(conformed),
        rows_rejected=len(rejected),
        conformed_rows=conformed,
        rejected_rows=rejected,
        elapsed_ms=elapsed_ms,
        batch_digest=digest,
    )
