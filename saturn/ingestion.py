"""Data ingestion.

Two entry points per adapter:

- `load_dataframe()` — the default. Downloads (HF) or scans (local) the full
  corpus into a polars DataFrame. Vectorised profiling consumes this.
- `iter_batches()` — streaming fallback, used only when `--sample N` is set or
  a dataset is too large for a single polars frame.

Both adapters share a sample-based schema inference step so the caller can ask
'what kind of column is this' without paying full-load cost upfront.
"""

from __future__ import annotations

import os
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:  # keep polars out of the import graph until it's needed
    import polars as pl


@dataclass
class Schema:
    """Column -> coarse type hint: 'numeric', 'text', 'categorical', 'boolean', 'unknown'."""

    columns: dict[str, str] = field(default_factory=dict)

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return iter(self.columns.items())


class SourceAdapter(ABC):
    """Abstract ingestion adapter."""

    source: str

    @property
    def warnings(self) -> list[str]:
        """Plain-language notes about repairs made while reading the source."""
        return self.__dict__.setdefault("_warnings", [])

    @abstractmethod
    def schema(self) -> Schema: ...

    @abstractmethod
    def load_dataframe(self) -> "pl.DataFrame":
        """Return the full corpus as a polars DataFrame."""

    @abstractmethod
    def iter_batches(self, batch_size: int = 10_000) -> Iterator[list[dict[str, Any]]]: ...

    @abstractmethod
    def row_count(self) -> int | None: ...


# ---------- schema inference -------------------------------------------------


def _coarse_type(value: Any) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "numeric"
    if isinstance(value, str):
        return "text"
    return "unknown"


def _infer_schema_from_sample(sample: list[dict[str, Any]]) -> Schema:
    """Short-text + low-cardinality gets promoted to categorical."""
    counts: dict[str, dict[str, int]] = {}
    values: dict[str, set[Any]] = {}
    nested: set[str] = set()
    for row in sample:
        for col, val in row.items():
            t = _coarse_type(val)
            counts.setdefault(col, {}).setdefault(t, 0)
            counts[col][t] += 1
            if isinstance(val, (list, dict)):
                nested.add(col)
            elif val is not None and len(values.setdefault(col, set())) < 200:
                values[col].add(val)

    schema = Schema()
    for col, type_counts in counts.items():
        type_counts.pop("unknown", None)
        if not type_counts or col in nested:
            schema.columns[col] = "unknown"
            continue
        primary = max(type_counts.items(), key=lambda kv: kv[1])[0]
        if primary == "text":
            distinct = len(values.get(col, set()))
            avg_len = (
                sum(len(v) for v in values[col] if isinstance(v, str)) / max(distinct, 1)
                if values.get(col)
                else 0
            )
            if distinct <= 50 and avg_len < 40:
                primary = "categorical"
        schema.columns[col] = primary
    return schema


def refine_unknown_kinds(schema: Schema, sample: list[dict[str, Any]]) -> None:
    """Type columns the schema scan saw only as nulls, using the drawn sample.

    The streaming schema reads the head of a file. A column whose first value
    comes later is all null there and would otherwise be skipped.
    """
    pending = [col for col, kind in schema.columns.items() if kind == "unknown"]
    if not pending:
        return
    inferred = _infer_schema_from_sample(sample).columns
    for col in pending:
        kind = inferred.get(col, "unknown")
        if kind != "unknown":
            schema.columns[col] = kind


def _ensure_frame(obj: "pl.DataFrame | pl.Series") -> "pl.DataFrame":
    """polars returns a Series for single-column arrow tables — wrap it back to a frame."""
    import polars as pl

    if isinstance(obj, pl.Series):
        return obj.to_frame()
    return obj


def _schema_from_dataframe(df: "pl.DataFrame", cardinality_cap: int = 1000) -> Schema:
    """Refine coarse types using polars dtype + cheap unique counts.

    A text column is treated as categorical when either:
      * it has at most `cardinality_cap` distinct values, or
      * fewer than 1% of rows are unique (clear repetition across the corpus).
    That catches things like author handles in a 400K-row feed where 489
    distinct authors repeat thousands of times each.
    """
    import polars as pl

    schema = Schema()
    n = df.height
    for col in df.columns:
        s = df[col]
        dt = s.dtype
        if dt in (pl.Boolean,):
            schema.columns[col] = "boolean"
            continue
        if dt.is_numeric():
            schema.columns[col] = "numeric"
            continue
        if dt == pl.String:  # polars 0.19+: pl.Utf8 is an alias for pl.String
            non_null = n - s.null_count()
            if non_null == 0:
                schema.columns[col] = "unknown"
                continue
            # n_unique counts null as a value; the cap is on real values.
            unique = s.n_unique() - (1 if non_null < n else 0)
            unique_ratio = unique / non_null if non_null else 0
            if unique <= cardinality_cap or unique_ratio < 0.01:
                schema.columns[col] = "categorical"
            else:
                # URIs, CIDs, JSON blobs, mostly-unique text → text
                schema.columns[col] = "text"
            continue
        # list/struct/date columns: fall back to unknown for now — report will note
        schema.columns[col] = "unknown"
    return schema


# ---------- HuggingFace ------------------------------------------------------


class HFAdapter(SourceAdapter):
    """Load a HuggingFace dataset.

    `load_dataframe` does a bulk download + cache via the `datasets` library,
    then converts to polars. That is dramatically faster than streaming one row
    at a time when the whole corpus fits on disk.

    When no split is requested, every available split is loaded and
    concatenated. An explicitly requested split must exist in the dataset.
    """

    def __init__(self, repo_id: str, split: str | None = None, config: str | None = None) -> None:
        split_label = split or "all"
        self.source = f"hf://{repo_id}:{split_label}"
        self.repo_id = repo_id
        self.split = split  # None → auto-concat every split
        self.config = config
        self._schema: Schema | None = None
        self._row_count: int | None = None
        self._ds = None

    def _available_splits(self) -> list[str]:
        from datasets import get_dataset_split_names

        try:
            return list(get_dataset_split_names(self.repo_id, self.config))
        except Exception:
            # fall through to caller's fallback strategy
            return []

    def _resolve_split(self) -> str | list[str]:
        if self.split:
            return self.split
        available = self._available_splits()
        if not available:
            return "train"
        if len(available) == 1:
            return available[0]
        return available  # multi-split concat

    def _load(self):
        if self._ds is not None:
            return self._ds
        from datasets import Dataset, concatenate_datasets, load_dataset

        kwargs = {"verification_mode": "no_checks"}

        if self.split:
            self._ds = load_dataset(self.repo_id, self.config, split=self.split, **kwargs)
            self.source = f"hf://{self.repo_id}:{self.split}"
            return self._ds

        # split=None → load whatever the repo provides, concat every branch
        loaded = load_dataset(self.repo_id, self.config, **kwargs)
        if isinstance(loaded, Dataset):
            self._ds = loaded
            self.source = f"hf://{self.repo_id}"
        else:
            parts = list(loaded.values())
            names = list(loaded.keys())
            self._ds = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
            self.source = f"hf://{self.repo_id}:[{'+'.join(names)}]"
        return self._ds

    def _load_streaming(self):
        from datasets import load_dataset

        target = self._resolve_split()
        if isinstance(target, list):
            # streaming concat: the caller will iterate each stream in turn
            datasets_list = [
                load_dataset(self.repo_id, self.config, split=s, streaming=True) for s in target
            ]

            def chained():
                for ds in datasets_list:
                    for row in ds:
                        yield row

            return chained()
        return load_dataset(self.repo_id, self.config, split=target, streaming=True)

    def schema(self) -> Schema:
        if self._schema is not None:
            return self._schema
        # head the first streaming split for quick schema inference
        ds = self._load_streaming()
        sample: list[dict[str, Any]] = []
        for i, row in enumerate(ds):
            sample.append(dict(row))
            if i >= 99:
                break
        self._schema = _infer_schema_from_sample(sample)
        return self._schema

    def load_dataframe(self) -> "pl.DataFrame":
        import polars as pl

        try:
            ds = self._load()
            try:
                df = pl.from_arrow(ds.data.table)
            except AttributeError:
                df = pl.from_pandas(ds.to_pandas())
            df = _ensure_frame(df)
            self._row_count = df.height
            self._schema = _schema_from_dataframe(df)
            return df
        except Exception as e:
            # Common HF failure: DatasetGenerationError when shards have divergent
            # schemas. Fall through to the streaming iterator + bounded cap so
            # saturn still emits a report on stubborn datasets.
            from rich.console import Console

            Console().print(
                f"[yellow]HF bulk load failed ({type(e).__name__}); falling back to streamed load[/]"
            )
            return self._load_dataframe_via_stream()

    def _load_dataframe_via_stream(self, cap: int = 500_000) -> "pl.DataFrame":
        """Stream the dataset and materialise up to `cap` rows into polars.

        Used when `load_dataset` chokes on schema divergence across shards. We
        accept the loss of the full-corpus guarantee in exchange for getting a
        useful report out of an otherwise unprofilable dataset.
        """
        import polars as pl

        ds = self._load_streaming()
        rows: list[dict[str, Any]] = []
        for row in ds:
            rows.append(dict(row))
            if len(rows) >= cap:
                break
        if not rows:
            raise RuntimeError("streaming fallback produced zero rows")

        # union of keys across rows (shards with divergent schemas end up sharing
        # a common superset; missing keys become None)
        all_keys: set[str] = set()
        for r in rows:
            all_keys.update(r.keys())
        normalised = [{k: r.get(k) for k in all_keys} for r in rows]

        try:
            df = pl.DataFrame(normalised, infer_schema_length=min(5000, len(normalised)))
        except Exception:
            # nested dicts / arrow-compatible structs confuse polars; drop those cols
            stringified = [
                {k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
                for r in normalised
            ]
            df = pl.DataFrame(stringified, infer_schema_length=min(5000, len(stringified)))
        self._row_count = df.height
        self._schema = _schema_from_dataframe(df)
        return df

    def iter_batches(self, batch_size: int = 10_000) -> Iterator[list[dict[str, Any]]]:
        ds = self._load_streaming()
        buffer: list[dict[str, Any]] = []
        for row in ds:
            buffer.append(dict(row))
            if len(buffer) >= batch_size:
                yield buffer
                buffer = []
        if buffer:
            yield buffer

    def row_count(self) -> int | None:
        if self._row_count is not None:
            return self._row_count
        try:
            from datasets import load_dataset_builder

            builder = load_dataset_builder(self.repo_id, self.config)
            if not builder.info.splits:
                return None
            target = self._resolve_split()
            if isinstance(target, list):
                self._row_count = sum(
                    int(builder.info.splits[s].num_examples) for s in target if s in builder.info.splits
                )
            elif target in builder.info.splits:
                self._row_count = int(builder.info.splits[target].num_examples)
            return self._row_count
        except Exception:
            pass
        return None


# ---------- local files ------------------------------------------------------


def _fetch_arrow_table(connection):
    if hasattr(connection, "to_arrow_table"):
        return connection.to_arrow_table()
    return connection.fetch_arrow_table()


class FileAdapter(SourceAdapter):
    """Scan a local CSV/JSONL/Parquet/SQLite file.

    `load_dataframe` goes through polars directly for csv/jsonl/parquet;
    SQLite falls back to DuckDB (polars has no direct SQLite reader).
    """

    def __init__(
        self,
        path: str | Path,
        table: str | None = None,
        sheet: str | int | None = None,
    ) -> None:
        """`table` selects a SQLite table; `sheet` picks an Excel/ODS sheet.

        `sheet` accepts a name (`"summary"`) or 1-based index (`2`). Default
        is the first sheet but a warning is logged when more exist so the
        user knows their workbook has tabs they aren't seeing.
        """
        self.path = Path(path)
        self.source = str(self.path)
        self.table = table
        self.sheet = sheet
        self._schema: Schema | None = None
        self._row_count: int | None = None
        self._con = None
        self._df: "pl.DataFrame | None" = None
        self._sheet_names: list[str] | None = None
        # Set when a CSV needed repairs DuckDB's streaming reader cannot make;
        # sample mode then serves rows from the repaired frame.
        self._serve_from_frame = False

    def _conn(self):
        import duckdb

        if self._con is None:
            self._con = duckdb.connect(":memory:")
        return self._con

    # Extensions polars reads directly (no DuckDB in the loop). These are
    # loaded eagerly — XLSX/ODS don't stream usefully, so both schema() and
    # iter_batches() serve from the cached frame.
    _POLARS_DIRECT = {".xlsx", ".xls", ".xlsb", ".ods", ".tsv", ".feather", ".arrow"}
    _SQLITE_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}

    def _scan_sql(self) -> str:
        def literal(value: object) -> str:
            return "'" + str(value).replace("'", "''") + "'"

        def identifier(value: object) -> str:
            return '"' + str(value).replace('"', '""') + '"'

        ext = self.path.suffix.lower()
        if ext == ".parquet":
            return f"SELECT * FROM read_parquet({literal(self.path)})"
        if ext == ".csv":
            # allow_quoted_nulls=false: a quoted "" is an empty string, as in
            # the Polars loader, not a missing value.
            return (
                f"SELECT * FROM read_csv_auto({literal(self.path)}, "
                "allow_quoted_nulls=false)"
            )
        if ext in {".jsonl", ".ndjson"}:
            # sample_size=-1: detect keys from every line, not the first 20,480.
            return (
                f"SELECT * FROM read_json_auto({literal(self.path)}, "
                "format='newline_delimited', union_by_name=true, sample_size=-1)"
            )
        if ext == ".json":
            # union_by_name lets DuckDB read arrays whose objects carry
            # different key sets (heterogeneous records) instead of erroring.
            return f"SELECT * FROM read_json_auto({literal(self.path)}, union_by_name=true)"
        if ext in self._SQLITE_EXTENSIONS:
            con = self._conn()
            con.execute("INSTALL sqlite; LOAD sqlite;")
            # Idempotent attach: schema() and load_dataframe() both call
            # _scan_sql(), and DuckDB rejects re-attaching a name that's
            # already there. DETACH first to keep this side-effect-free.
            con.execute("DETACH DATABASE IF EXISTS s;")
            con.execute(f"ATTACH {literal(self.path)} AS s (TYPE sqlite);")
            table = self.table
            if table is None:
                # Newer DuckDB-SQLite extensions expose the catalog via
                # information_schema, not via the legacy sqlite_master table.
                # Skip sqlite_sequence (SQLite's autoincrement bookkeeping)
                # and pick the table with the most rows so multi-table
                # databases pick the substantive one, not whichever sorts first.
                tables = [
                    t for (t,) in con.execute(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_catalog = 's' AND table_name <> 'sqlite_sequence'"
                    ).fetchall()
                ]
                if not tables:
                    raise ValueError(f"No tables in SQLite file {self.path}")
                # Rank by row count; falls back to the first table if a count fails.
                ranked: list[tuple[int, str]] = []
                for t in tables:
                    try:
                        n = con.execute(f"SELECT COUNT(*) FROM s.{identifier(t)}").fetchone()[0]
                    except Exception:
                        n = 0
                    ranked.append((n, t))
                ranked.sort(key=lambda kv: (-kv[0], kv[1]))
                table = ranked[0][1]
            # Quote the identifier for tables with reserved-word or punctuated names
            return f"SELECT * FROM s.{identifier(table)}"
        raise ValueError(f"Unsupported file type: {ext}")

    def _load_with_polars(self) -> "pl.DataFrame":
        """Load formats DuckDB doesn't handle natively, via polars.

        XLSX/XLS/XLSB/ODS route through `fastexcel` (polars default backend).
        For multi-sheet workbooks: defaults to the first sheet but emits a
        warning so the caller knows other sheets exist. Pass `sheet="name"`
        or `sheet=N` (1-based) to FileAdapter to pick a specific one.
        """
        import polars as pl

        ext = self.path.suffix.lower()
        if ext in {".xlsx", ".xls", ".xlsb", ".ods"}:
            frame = pl.read_excel(self.path, sheet_id=0)  # 0 = all sheets as dict
            if isinstance(frame, dict):
                names = list(frame.keys())
                self._sheet_names = names
                if self.sheet is not None:
                    chosen = self._resolve_sheet(self.sheet, names)
                    if chosen not in frame:
                        raise ValueError(
                            f"sheet {self.sheet!r} not found in {self.path.name}; "
                            f"available: {names}"
                        )
                    frame = frame[chosen]
                    self.source = f"{self.path}#{chosen}"
                else:
                    chosen = names[0]
                    if len(names) > 1:
                        from rich.console import Console
                        Console(stderr=True).print(
                            f"[yellow]workbook has {len(names)} sheets; "
                            f"profiling [bold]{chosen!r}[/]. Use --sheet to pick "
                            f"another. Sheets: {names}[/]"
                        )
                    frame = frame[chosen]
                    self.source = f"{self.path}#{chosen}"
            return frame
        if ext == ".tsv":
            return pl.read_csv(self.path, separator="\t", infer_schema_length=5_000)
        if ext in {".feather", ".arrow"}:
            return pl.read_ipc(self.path)
        raise ValueError(f"no polars direct loader for {ext}")

    @staticmethod
    def _resolve_sheet(spec: str | int, names: list[str]) -> str:
        """Allow either a sheet name or a 1-based index."""
        if isinstance(spec, int):
            if spec < 1 or spec > len(names):
                raise ValueError(f"sheet index {spec} out of range (1..{len(names)})")
            return names[spec - 1]
        # String — first try exact match, then case-insensitive
        if spec in names:
            return spec
        for n in names:
            if n.lower() == spec.lower():
                return n
        # Allow numeric strings
        if spec.isdigit():
            return FileAdapter._resolve_sheet(int(spec), names)
        return spec  # let _load_with_polars raise with the available list

    def _load_geojson(self) -> "pl.DataFrame":
        """Flatten a GeoJSON FeatureCollection to one row per feature.

        Columns are the union of feature `properties` keys plus a synthetic
        `geometry_type` (Point/Polygon/...). Geometry coordinates are dropped —
        they're not tabular-profiling material. Nested property values are
        JSON-stringified so each column stays scalar.
        """
        import json as _json

        import polars as pl

        data = _json.loads(self.path.read_text(encoding="utf-8"))
        features = data.get("features") if isinstance(data, dict) else None
        if not isinstance(features, list) or not features:
            raise ValueError(f"no GeoJSON features in {self.path.name}")
        rows: list[dict[str, Any]] = []
        for ft in features:
            if not isinstance(ft, dict):
                continue
            props = dict(ft.get("properties") or {})
            for k, v in list(props.items()):
                if isinstance(v, (list, dict)):
                    props[k] = _json.dumps(v, ensure_ascii=False)
            geom = ft.get("geometry") or {}
            props["geometry_type"] = geom.get("type") if isinstance(geom, dict) else None
            rows.append(props)
        return pl.DataFrame(rows, infer_schema_length=min(5000, len(rows)))

    def list_sheets(self) -> list[str] | None:
        """For Excel-family files: return all sheet names. None for other types."""
        ext = self.path.suffix.lower()
        if ext not in {".xlsx", ".xls", ".xlsb", ".ods"}:
            return None
        if self._sheet_names is None:
            # Trigger a load to populate the cache
            self.load_dataframe()
        return self._sheet_names

    def _duckdb_records(self, frame) -> list[dict[str, Any]]:
        # DuckDB's Pandas export can represent SQL NULL as NaN, even in text.
        frame = frame.astype(object).where(frame.notna(), None)
        return frame.to_dict("records")

    def _require_content(self) -> None:
        """A zero-byte file is an error, not a dataset with one invented column."""
        if self.path.is_file() and self.path.stat().st_size == 0:
            raise ValueError(f"{self.path.name} is empty (0 bytes); there is nothing to profile")

    def _sniffed_one_field_per_line(self, rows: list[dict[str, Any]]) -> bool:
        """DuckDB read a comma-separated header as a single column name."""
        if self.path.suffix.lower() != ".csv" or not rows:
            return False
        columns = list(rows[0])
        return len(columns) == 1 and "," in str(columns[0])

    def schema(self) -> Schema:
        if self._schema is not None:
            return self._schema
        self._require_content()
        if self.path.suffix.lower() in self._POLARS_DIRECT or self.path.suffix.lower() == ".geojson":
            # No cheap streaming schema for these — load fully and infer.
            self.load_dataframe()
            return self._schema
        con = self._conn()
        try:
            sample_rows = self._duckdb_records(con.execute(f"{self._scan_sql()} LIMIT 200").fetch_df())
            if self._sniffed_one_field_per_line(sample_rows):
                raise ValueError("delimiter was not detected")
            self._schema = _infer_schema_from_sample(sample_rows)
            return self._schema
        except Exception:
            # DuckDB can't cheaply sample this file (e.g. a JSON array with
            # heterogeneous record schemas). Fall back to the robust eager
            # loader, which sets self._schema as a side effect.
            self.load_dataframe()
            return self._schema

    def _read_csv(self) -> "pl.DataFrame":
        """Read a CSV, repairing the two faults that otherwise misread it.

        Rows with more fields than the header: Polars refuses the file, and
        DuckDB's sniffer then settles on a dialect where every line is one
        field, which profiles a different table without complaint. Keep the
        header's columns instead and drop the surplus fields.

        Bytes that are not UTF-8: both readers stop. Decode as Windows-1252,
        the usual source of such files, or as Latin-1 when a byte has no
        Windows-1252 meaning. A UTF-8 file never reaches that branch.

        Every repair is recorded in `warnings`.
        """
        import polars as pl

        options: dict[str, Any] = {}
        for _ in range(3):
            try:
                df = pl.read_csv(self.path, infer_schema_length=5_000, **options)
                break
            except pl.exceptions.ComputeError as exc:
                message = str(exc)
                if "more fields than defined" in message and "truncate_ragged_lines" not in options:
                    options["truncate_ragged_lines"] = True
                elif "utf-8" in message.lower() and "encoding" not in options:
                    options["encoding"] = self._legacy_encoding()
                else:
                    raise
        if not options:
            return df
        self._serve_from_frame = True
        if "encoding" in options:
            name = {"cp1252": "Windows-1252", "latin-1": "Latin-1"}[options["encoding"]]
            self.warnings.append(
                f"{self.path.name} is not UTF-8; it was read as {name}. "
                "Check accented characters if the file uses another encoding."
            )
        if "truncate_ragged_lines" in options:
            self.warnings.append(
                f"{self.path.name} has rows with more fields than its {df.width} header "
                "columns; the extra fields were dropped."
            )
        return df

    def _legacy_encoding(self) -> str:
        try:
            self.path.read_bytes().decode("cp1252")
        except UnicodeDecodeError:
            return "latin-1"
        return "cp1252"

    def _frame_batches(self, batch_size: int) -> Iterator[list[dict[str, Any]]]:
        records = self.load_dataframe().to_dicts()
        for i in range(0, len(records), batch_size):
            yield records[i : i + batch_size]

    def load_dataframe(self) -> "pl.DataFrame":
        import polars as pl

        if self._df is not None:
            return self._df
        self._require_content()

        ext = self.path.suffix.lower()
        if ext in self._POLARS_DIRECT:
            # Excel/ODS/TSV/Feather: don't fall through to DuckDB on error,
            # since DuckDB doesn't handle most of these and a sheet-not-found
            # ValueError shouldn't be replaced by a confusing "Unsupported
            # file type" from the fallback path.
            df = _ensure_frame(self._load_with_polars())
        elif ext == ".geojson":
            df = self._load_geojson()
        else:
            try:
                if ext == ".parquet":
                    df = pl.read_parquet(self.path)
                elif ext == ".csv":
                    df = self._read_csv()
                elif ext in {".jsonl", ".ndjson"}:
                    # Scan every line for keys, as the JSON-array reader below
                    # does. The default looks at 100 rows and silently drops a
                    # column that first appears after them.
                    df = pl.read_ndjson(self.path, infer_schema_length=None)
                elif ext == ".json":
                    # infer_schema_length=None scans the whole array so a late
                    # record with an extra key doesn't break inference.
                    try:
                        df = pl.read_json(self.path, infer_schema_length=None)
                    except Exception:
                        import json as _json
                        raw = _json.loads(self.path.read_text(encoding="utf-8"))
                        if not isinstance(raw, list):
                            raise
                        df = pl.DataFrame(raw, infer_schema_length=None)
                else:
                    # SQLite (and fallback): go through DuckDB's arrow export
                    tbl = _fetch_arrow_table(self._conn().execute(self._scan_sql()))
                    df = _ensure_frame(pl.from_arrow(tbl))
            except Exception:
                # last-ditch: DuckDB can read almost anything we haven't caught
                tbl = _fetch_arrow_table(self._conn().execute(self._scan_sql()))
                df = _ensure_frame(pl.from_arrow(tbl))

        limits = (
            ("SATURN_MAX_ROWS", df.height, "row limit"),
            ("SATURN_MAX_COLUMNS", df.width, "column limit"),
            ("SATURN_MAX_CELLS", df.height * df.width, "cell limit"),
        )
        for variable, actual, label in limits:
            raw = os.environ.get(variable)
            if raw and actual > int(raw):
                raise ValueError(
                    f"parsed dataset exceeds configured {label}: "
                    f"{actual:,} > {int(raw):,} ({variable})"
                )

        self._df = df
        self._row_count = df.height
        self._schema = _schema_from_dataframe(df)
        return df

    def iter_batches(self, batch_size: int = 10_000) -> Iterator[list[dict[str, Any]]]:
        self._require_content()
        if self.path.suffix.lower() in self._POLARS_DIRECT or self.path.suffix.lower() == ".geojson":
            # Eagerly-loaded formats: chunk the cached dict list.
            yield from self._frame_batches(batch_size)
            return

        import duckdb

        is_csv = self.path.suffix.lower() == ".csv"
        if is_csv:
            self.schema()  # runs the checks that decide whether DuckDB may stream it
        if self._serve_from_frame:
            yield from self._frame_batches(batch_size)
            return

        yielded = 0
        try:
            cursor = self._conn().execute(self._scan_sql())
            while True:
                try:
                    df = cursor.fetch_df_chunk(vectors_per_chunk=max(1, batch_size // 2048))
                except duckdb.InvalidInputException as exc:
                    if is_csv and "CSV Error" in str(exc):
                        raise
                    break
                if df is None or df.empty:
                    break
                records = self._duckdb_records(df)
                yielded += len(records)
                yield records
        except duckdb.Error:
            if not is_csv:
                raise
            # A malformed line past the sniffed sample. Both readers agree on
            # the rows before it, so resume from the repaired frame.
            records = self.load_dataframe().to_dicts()[yielded:]
            for i in range(0, len(records), batch_size):
                yield records[i : i + batch_size]

    def row_count(self) -> int | None:
        if self._row_count is not None:
            return self._row_count
        if self._serve_from_frame:
            return self.load_dataframe().height
        try:
            con = self._conn()
            result = con.execute(f"SELECT COUNT(*) FROM ({self._scan_sql()})").fetchone()
            self._row_count = int(result[0]) if result else None
            return self._row_count
        except Exception:
            return None


# ---------- sampling + dispatch ---------------------------------------------


def reservoir_sample(
    batches: Iterator[list[dict[str, Any]]], n: int, seed: int = 42
) -> tuple[list[dict[str, Any]], int]:
    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    seen = 0
    for batch in batches:
        for row in batch:
            if len(sample) < n:
                sample.append(row)
            else:
                j = rng.randint(0, seen)
                if j < n:
                    sample[j] = row
            seen += 1
    return sample, seen


def sample_from_dataframe(df: "pl.DataFrame", n: int, seed: int = 42) -> list[dict[str, Any]]:
    """Pull a deterministic n-row sample from an in-memory polars frame."""
    if df.height <= n:
        return df.to_dicts()
    return df.sample(n=n, seed=seed, shuffle=True).to_dicts()


def adapter_for(
    source: str,
    *,
    split: str | None = None,
    config: str | None = None,
    sheet: str | int | None = None,
) -> SourceAdapter:
    """`repo/name` or `hf://repo/name` → HF; everything else → local file.

    `split=None` means "every split concatenated" for HF datasets — the right
    default for a tool that dissects whole corpora. `sheet` is only meaningful
    for Excel/ODS files; ignored otherwise.
    """
    if source.startswith("hf://"):
        return HFAdapter(source.removeprefix("hf://"), split=split, config=config)
    if "/" in source and not Path(source).exists():
        return HFAdapter(source, split=split, config=config)
    return FileAdapter(source, sheet=sheet)
