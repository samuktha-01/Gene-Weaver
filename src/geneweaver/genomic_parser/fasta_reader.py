"""High-performance streaming FASTA file parser for GeneWeaver."""

import gzip
import io
from pathlib import Path
from typing import Generator, List, Optional, TextIO, Tuple

from geneweaver.genomic_parser.exceptions import (
    EmptyFastaFileError,
    EmptySequenceError,
    FastaParsingError,
    InvalidSequenceError,
    MalformedHeaderError,
)
from geneweaver.genomic_parser.records import FastaRecord, FastaRecordMetadata
from geneweaver.genomic_parser.validator import SequenceValidator
from geneweaver.sequence_processor.normalizer import SequenceNormalizer


class FastaReader:
    """Memory-bounded streaming FASTA parser.

    Reads and validates single-record and multi-record FASTA files (.fa, .fasta, .fna),
    including gzip-compressed variants (.fa.gz, .fasta.gz, .fna.gz).

    Supports:
    - Streaming complete records via generator (`stream_records`).
    - Chunked chromosome streaming without holding entire genomes in memory (`stream_chromosomes`).
    - In-memory collection of all records (`read_records`).
    - Fast sequence length extraction (`get_chromosome_lengths`).
    - Comprehensive header and sequence validation with descriptive error reporting.
    """

    def __init__(
        self,
        file_path: Path | str,
        buffer_size_kb: int = 64,
        allow_ambiguity: bool = True,
        normalizer: Optional[SequenceNormalizer] = None,
    ):
        """Initializes the FastaReader.

        Args:
            file_path: Path to the FASTA file.
            buffer_size_kb: I/O buffer read size in kilobytes (default 64 KB).
            allow_ambiguity: If True, permits IUPAC ambiguity codes (e.g. 'N', 'R', 'Y').
            normalizer: Optional custom SequenceNormalizer instance.
        """
        self.file_path = SequenceValidator.validate_fasta_path(file_path)
        self.buffer_size = buffer_size_kb * 1024
        self.allow_ambiguity = allow_ambiguity
        self.normalizer = normalizer or SequenceNormalizer()

    def _open_file(self) -> TextIO:
        """Opens the FASTA file with proper gzip detection and buffering."""
        if str(self.file_path).endswith(".gz"):
            return io.TextIOWrapper(
                gzip.open(self.file_path, mode="rb"),
                encoding="utf-8",
                errors="strict",
            )
        return open(self.file_path, mode="rt", encoding="utf-8", errors="strict", buffering=self.buffer_size)

    def _open_binary_file(self):
        """Opens the FASTA file in binary mode for offset-aware bounded streaming."""
        if str(self.file_path).endswith(".gz"):
            return gzip.open(self.file_path, mode="rb")
        return open(self.file_path, mode="rb", buffering=self.buffer_size)

    def stream_record_streams(
        self,
        segment_size: int = 65_536,
    ) -> Generator[Tuple[FastaRecordMetadata, Generator[str, None, None]], None, None]:
        """Streams FASTA records incrementally with bounded sequence-line buffering.

        Instead of concatenating an entire chromosome into a single string, this yields
        `(FastaRecordMetadata, segment_generator)` where `segment_generator` reads,
        normalizes, and validates lines incrementally in bounded segments of roughly
        `segment_size` nucleotides.

        Args:
            segment_size: Approximate maximum normalized character batch yielded at once.

        Yields:
            Tuples of `(FastaRecordMetadata, segment_generator)`.

        Raises:
            EmptyFastaFileError: If the file contains no valid FASTA records.
            MalformedHeaderError: If a header is malformed or lacks an identifier.
            InvalidSequenceError: If sequence content contains invalid characters.
            EmptySequenceError: If a record contains no sequence data.
        """
        if segment_size <= 0:
            raise ValueError(f"segment_size must be a positive integer, got {segment_size}")

        with self._open_file() as handle:
            line_iter = enumerate(handle, start=1)
            pending_header: Optional[Tuple[int, str, str]] = None

            # Locate the first non-blank, non-comment header line
            for line_num, raw_line in line_iter:
                line = raw_line.strip()
                if not line or line.startswith(("#", ";")):
                    continue
                if not line.startswith(">"):
                    raise MalformedHeaderError(
                        f"FASTA file must begin with a record header starting with '>': '{line[:40]}'",
                        file_path=str(self.file_path),
                        line_number=line_num,
                    )
                ident, desc = SequenceValidator.validate_header(
                    line,
                    line_number=line_num,
                    file_path=str(self.file_path),
                )
                pending_header = (line_num, ident, desc)
                break

            if pending_header is None:
                raise EmptyFastaFileError(
                    f"FASTA file contains no sequence records: {self.file_path}",
                    file_path=str(self.file_path),
                )

            while pending_header is not None:
                header_line_num, current_id, current_desc = pending_header
                pending_header = None
                meta = FastaRecordMetadata(
                    identifier=current_id,
                    description=current_desc,
                    length=0,
                )

                def _segment_generator(
                    rec_meta: FastaRecordMetadata = meta,
                    hdr_line: int = header_line_num,
                ) -> Generator[str, None, None]:
                    nonlocal pending_header
                    raw_lines: List[str] = []
                    raw_line_nums: List[int] = []
                    buf_chars = 0
                    total_bases = 0
                    normalizer = self.normalizer
                    allow_ambig = self.allow_ambiguity

                    def _flush_batch() -> Generator[str, None, None]:
                        nonlocal buf_chars, total_bases
                        if not raw_lines:
                            return
                        combined = "".join(raw_lines)
                        normalized = normalizer.normalize(combined)
                        is_valid, _ = normalizer.validate(
                            normalized,
                            allow_ambiguity=allow_ambig,
                        )
                        if not is_valid:
                            for lnum, rline in zip(raw_line_nums, raw_lines):
                                nline = normalizer.normalize(rline)
                                ok, err_msg = normalizer.validate(
                                    nline,
                                    allow_ambiguity=allow_ambig,
                                )
                                if not ok:
                                    raise InvalidSequenceError(
                                        f"Invalid sequence in record '{rec_meta.identifier}': {err_msg}",
                                        file_path=str(self.file_path),
                                        line_number=lnum,
                                    )
                        raw_lines.clear()
                        raw_line_nums.clear()
                        buf_chars = 0
                        n_len = len(normalized)
                        if n_len:
                            total_bases += n_len
                            rec_meta.length = total_bases
                            if n_len <= segment_size:
                                yield normalized
                            else:
                                for pos in range(0, n_len, segment_size):
                                    yield normalized[pos : pos + segment_size]

                    for line_num, raw_line in line_iter:
                        line = raw_line.strip()
                        if not line or line[0] in ("#", ";"):
                            continue
                        if line[0] == ">":
                            ident, desc = SequenceValidator.validate_header(
                                line,
                                line_number=line_num,
                                file_path=str(self.file_path),
                            )
                            pending_header = (line_num, ident, desc)
                            break

                        raw_lines.append(line)
                        raw_line_nums.append(line_num)
                        buf_chars += len(line)
                        if buf_chars >= segment_size:
                            yield from _flush_batch()

                    if raw_lines:
                        yield from _flush_batch()

                    if total_bases == 0:
                        if pending_header is not None:
                            raise EmptySequenceError(
                                f"FASTA record '{rec_meta.identifier}' contains no sequence data",
                                file_path=str(self.file_path),
                                line_number=hdr_line,
                            )
                        raise EmptySequenceError(
                            f"FASTA record '{rec_meta.identifier}' at end of file contains no sequence data",
                            file_path=str(self.file_path),
                            line_number=hdr_line,
                        )

                seg_gen = _segment_generator()
                yield meta, seg_gen
                # Ensure inner generator reaches next header/EOF if caller stopped early
                for _ in seg_gen:
                    pass

    def stream_records(self) -> Generator[FastaRecord, None, None]:
        """Yields parsed and normalized FastaRecord objects one by one.

        Note: Materializes the active chromosome's string sequence in memory.
        For bounded-memory chromosome processing, prefer `stream_record_streams()`
        or `stream_chromosomes()`.

        Yields:
            FastaRecord instances containing identifier, normalized sequence, and description.
        """
        for meta, segments in self.stream_record_streams():
            yield FastaRecord(
                identifier=meta.identifier,
                sequence="".join(segments),
                description=meta.description,
            )

    def read_records(self) -> List[FastaRecord]:
        """Reads and returns all FASTA records in the file as a list.

        Convenience method for small-to-medium files or testing.

        Returns:
            List of FastaRecord instances.
        """
        return list(self.stream_records())

    def stream_chromosomes(
        self,
        chunk_size: int = 10_000_000,
    ) -> Generator[Tuple[str, Generator[str, None, None]], None, None]:
        """Streams sequence slices per chromosome with bounded memory.

        Validates all records incrementally line-by-line while indexing byte-offset
        boundaries, then yields `(chromosome_id, chunk_generator)` where each inner
        generator streams at most `chunk_size` characters in RAM at a time—even if
        callers materialize the outer tuple list via `list(stream_chromosomes())`.

        Args:
            chunk_size: Number of base pairs per chunk slice.

        Yields:
            Tuples of `(chromosome_identifier, chunk_generator)`.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")

        # Pass 1: incremental line-by-line validation and byte-range indexing (no chromosome strings kept)
        record_spans: List[Tuple[str, int, int]] = []
        current_id: Optional[str] = None
        header_line_num = 0
        seq_start_offset = 0
        seq_end_offset = 0
        current_seq_len = 0

        with self._open_binary_file() as handle:
            line_num = 0
            while True:
                line_start_offset = handle.tell()
                raw_bytes = handle.readline()
                if not raw_bytes:
                    break
                line_num += 1
                line = raw_bytes.decode("utf-8", errors="strict").strip()

                if not line or line.startswith(("#", ";")):
                    continue

                if line.startswith(">"):
                    if current_id is not None:
                        if current_seq_len == 0:
                            raise EmptySequenceError(
                                f"FASTA record '{current_id}' contains no sequence data",
                                file_path=str(self.file_path),
                                line_number=header_line_num,
                            )
                        record_spans.append((current_id, seq_start_offset, line_start_offset))

                    identifier, _ = SequenceValidator.validate_header(
                        line,
                        line_number=line_num,
                        file_path=str(self.file_path),
                    )
                    current_id = identifier
                    header_line_num = line_num
                    seq_start_offset = handle.tell()
                    seq_end_offset = seq_start_offset
                    current_seq_len = 0
                else:
                    if current_id is None:
                        raise MalformedHeaderError(
                            f"FASTA file must begin with a record header starting with '>': '{line[:40]}'",
                            file_path=str(self.file_path),
                            line_number=line_num,
                        )
                    normalized_line = self.normalizer.normalize(line)
                    is_valid, err_msg = self.normalizer.validate(
                        normalized_line,
                        allow_ambiguity=self.allow_ambiguity,
                    )
                    if not is_valid:
                        raise InvalidSequenceError(
                            f"Invalid sequence in record '{current_id}': {err_msg}",
                            file_path=str(self.file_path),
                            line_number=line_num,
                        )
                    current_seq_len += len(normalized_line)
                    seq_end_offset = handle.tell()

            if current_id is not None:
                if current_seq_len == 0:
                    raise EmptySequenceError(
                        f"FASTA record '{current_id}' at end of file contains no sequence data",
                        file_path=str(self.file_path),
                        line_number=header_line_num,
                    )
                record_spans.append((current_id, seq_start_offset, seq_end_offset))

        if not record_spans:
            raise EmptyFastaFileError(
                f"FASTA file contains no sequence records: {self.file_path}",
                file_path=str(self.file_path),
            )

        def _make_bounded_chunk_gen(start_off: int, end_off: int) -> Generator[str, None, None]:
            with self._open_binary_file() as rhandle:
                rhandle.seek(start_off)
                buf_parts: List[str] = []
                buf_len = 0
                while rhandle.tell() < end_off:
                    raw_b = rhandle.readline()
                    if not raw_b:
                        break
                    text_line = raw_b.decode("utf-8", errors="strict").strip()
                    if not text_line or text_line.startswith(("#", ";")):
                        continue
                    norm_seq = self.normalizer.normalize(text_line)
                    if not norm_seq:
                        continue
                    buf_parts.append(norm_seq)
                    buf_len += len(norm_seq)

                    if buf_len >= chunk_size:
                        buf = "".join(buf_parts)
                        buf_parts.clear()
                        pos = 0
                        total = len(buf)
                        while total - pos >= chunk_size:
                            yield buf[pos : pos + chunk_size]
                            pos += chunk_size
                        rem = buf[pos:]
                        buf_parts = [rem] if rem else []
                        buf_len = len(rem)

                if buf_parts:
                    rem = "".join(buf_parts)
                    if rem:
                        yield rem

        for chrom_id, start_off, end_off in record_spans:
            yield chrom_id, _make_bounded_chunk_gen(start_off, end_off)

    def get_chromosome_lengths(self) -> dict[str, int]:
        """Extracts sequence lengths incrementally without retaining chromosome sequences.

        Returns:
            Dictionary mapping chromosome identifiers to length in base pairs.
        """
        lengths: dict[str, int] = {}
        for meta, segments in self.stream_record_streams():
            for _ in segments:
                pass
            lengths[meta.identifier] = meta.length
        return lengths
