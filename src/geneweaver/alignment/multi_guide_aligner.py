"""Multi-guide shared-chunk sequence alignment engine for GeneWeaver.

Reads and encodes each genomic chunk (forward and optional reverse-complement) once
in 2-bit representation and evaluates multiple CRISPR guide targets simultaneously,
producing candidate hits bit-for-bit identical to per-guide `CPUAligner.align()`.
"""

from dataclasses import dataclass, field
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from geneweaver.alignment.cpu_aligner import CPUAligner
from geneweaver.alignment.models import (
    AlignmentConfig,
    AlignmentResult,
    GuideTarget,
    MismatchInfo,
    RawCandidateHit,
    Strand,
)
from geneweaver.sequence_processor.chunker import ChunkDescriptor
from geneweaver.sequence_processor.encoder import TwoBitEncoder

try:  # Numba JIT provides C-speed register-only multi-guide scanning when available
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - pure NumPy fallback remains active
    njit = None  # type: ignore[assignment]
    _HAS_NUMBA = False


_MASK_40 = np.uint64(0x5555555555)
_SWAR_C1 = np.uint64(0x3333333333)
_SWAR_C2 = np.uint64(0x0F0F0F0F0F)
_SWAR_MUL = np.uint64(0x0101010101)
_SHIFTS_20 = (2 * np.arange(20, dtype=np.uint64))
_BITS_20 = (1 << np.arange(20, dtype=np.uint32))


@dataclass(frozen=True)
class GuideScanSpec:
    """Single guide specification for shared-chunk multi-guide alignment.

    Attributes:
        guide_id: Unique caller-assigned identifier isolating results per guide.
        guide_target: Resolved 20 nt or 23 nt GuideTarget instance.
        max_mismatches: Maximum protospacer mismatches allowed during scan.
        seed_max_mismatches: Seed mismatch threshold carried on AlignmentConfig.
        seed_length: PAM-proximal seed region length (default: 10).
        canonical_pam_only: Forwarded to AlignmentConfig metadata.
        search_reverse_strand: Whether to scan the reverse-complement strand.
        batch_size: Fallback batch size for pure-NumPy window batching.
        allow_ambiguity: Whether ambiguous IUPAC chunk symbols are tolerated.
    """

    guide_id: str
    guide_target: GuideTarget
    max_mismatches: int = 4
    seed_max_mismatches: int = 2
    seed_length: int = 10
    canonical_pam_only: bool = False
    search_reverse_strand: bool = True
    batch_size: int = 16_384
    allow_ambiguity: bool = True

    def to_alignment_config(self) -> AlignmentConfig:
        """Converts this spec into an AlignmentConfig matching CPUAligner conventions."""
        return AlignmentConfig(
            max_mismatches=self.max_mismatches,
            seed_max_mismatches=self.seed_max_mismatches,
            seed_length=self.seed_length,
            canonical_pam_only=self.canonical_pam_only,
            search_reverse_strand=self.search_reverse_strand,
            batch_size=self.batch_size,
            allow_ambiguity=self.allow_ambiguity,
        )


@dataclass(frozen=True)
class PreEncodedChunk:
    """Genomic chunk encoded once into unpacked 2-bit forward and reverse arrays.

    Allows evaluating arbitrary numbers of guides without repeating ASCII decoding,
    validation, ambiguity mask derivation, or reverse-complement construction.
    """

    chunk: ChunkDescriptor
    seq_2bit: np.ndarray
    seq_str: Optional[str]
    ambig_mask: Optional[np.ndarray]
    rc_seq_2bit: Optional[np.ndarray] = None
    rc_ambig_mask: Optional[np.ndarray] = None
    encode_seconds: float = 0.0

    @property
    def sequence_length(self) -> int:
        return int(self.seq_2bit.size)

    @property
    def num_windows_per_strand(self) -> int:
        return max(0, int(self.seq_2bit.size) - 20 + 1)


@dataclass
class _UniqueSpacerGroup:
    """Deduplicates scanning across guide specs sharing an identical 20 nt spacer."""

    spacer_seq: str
    encoded_u64: np.uint64
    max_mismatches: int
    need_forward: bool
    need_reverse: bool
    member_indices: List[int] = field(default_factory=list)


def encode_spacer_u64(encoded_2bit: np.ndarray) -> np.uint64:
    """Packs a 20 nt unpacked 2-bit spacer array into bits 0..39 of uint64."""
    if encoded_2bit.size < 20:
        raise ValueError(f"Expected >= 20 bases for 20-nt spacer encoding, got {encoded_2bit.size}")
    return np.uint64(int((encoded_2bit[:20].astype(np.uint64) << _SHIFTS_20).sum()))


if _HAS_NUMBA:

    @njit(cache=True)
    def _scan_strand_numba(
        seq_2bit: np.ndarray,
        spacer_u64s: np.ndarray,
        spacer_max_mm: np.ndarray,
        core_length: int,
        is_reverse: bool,
        cancel_counter: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass rolling 40-bit uint64 scan across multiple spacers without large temporaries.

        Returns four aligned 1D arrays `(spacer_idx, scan_offset, target_len, bitmask20)`
        covering all hits passing ambiguity exclusion, mismatch thresholds, and halo core bounds.
        """
        _ = cancel_counter
        n = seq_2bit.size
        ng = spacer_u64s.size
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_u32 = np.empty(0, dtype=np.uint32)
        if n < 20 or ng == 0:
            return empty_i64, empty_i64, empty_i64, empty_u32

        max_global_mm = 0
        for g in range(ng):
            if spacer_max_mm[g] > max_global_mm:
                max_global_mm = int(spacer_max_mm[g])

        # Growable output buffers bounded strictly by actual candidate count
        cap = 1024
        out_g = np.empty(cap, dtype=np.int64)
        out_scan = np.empty(cap, dtype=np.int64)
        out_tlen = np.empty(cap, dtype=np.int64)
        out_mask = np.empty(cap, dtype=np.uint32)
        count = 0

        mask40 = np.uint64(0x5555555555)
        c1 = np.uint64(0x3333333333)
        c2 = np.uint64(0x0F0F0F0F0F)
        mul = np.uint64(0x0101010101)

        w = np.uint64(0)
        bad = 0
        for i in range(19):
            b = seq_2bit[i]
            if b > 3:
                bad = i + 1
                b = np.uint8(0)
            w |= np.uint64(b) << np.uint64(2 * i + 2)

        num_win = n - 19
        for scan_offset in range(num_win):
            b = seq_2bit[scan_offset + 19]
            if b > 3:
                bad = 20
                b = np.uint8(0)
            elif bad > 0:
                bad -= 1

            w = (w >> np.uint64(2)) | (np.uint64(b) << np.uint64(38))
            if bad != 0:
                continue

            rem = n - scan_offset
            target_len = 23 if rem >= 23 else rem
            if is_reverse:
                fwd_offset = n - scan_offset - target_len
            else:
                fwd_offset = scan_offset

            if fwd_offset < 0 or fwd_offset >= core_length:
                continue

            # Exclude windows whose PAM tail [20, target_len) overlaps an ambiguous symbol (> 3)
            pam_ambig = False
            for p in range(scan_offset + 20, scan_offset + target_len):
                if seq_2bit[p] > 3:
                    pam_ambig = True
                    break
            if pam_ambig:
                continue

            for g in range(ng):
                x = w ^ spacer_u64s[g]
                m = (x | (x >> np.uint64(1))) & mask40
                c = (m + (m >> np.uint64(2))) & c1
                c = (c + (c >> np.uint64(4))) & c2
                mm = int(((c * mul) >> np.uint64(32)) & np.uint64(0x3F))
                if mm <= spacer_max_mm[g]:
                    # Compact even bits 0,2,...,38 -> bits 0..19 matching CPUAligner bitmask
                    mask20 = np.uint32(0)
                    for k in range(20):
                        if (m >> np.uint64(2 * k)) & np.uint64(1):
                            mask20 |= np.uint32(1 << k)
                    if count == cap:
                        new_cap = cap * 2
                        ng_arr = np.empty(new_cap, dtype=np.int64)
                        ns_arr = np.empty(new_cap, dtype=np.int64)
                        nt_arr = np.empty(new_cap, dtype=np.int64)
                        nm_arr = np.empty(new_cap, dtype=np.uint32)
                        ng_arr[:count] = out_g
                        ns_arr[:count] = out_scan
                        nt_arr[:count] = out_tlen
                        nm_arr[:count] = out_mask
                        out_g, out_scan, out_tlen, out_mask = ng_arr, ns_arr, nt_arr, nm_arr
                        cap = new_cap
                    out_g[count] = g
                    out_scan[count] = scan_offset
                    out_tlen[count] = target_len
                    out_mask[count] = mask20
                    count += 1

        return out_g[:count], out_scan[:count], out_tlen[:count], out_mask[:count]


def _pack_20mers_u64(seq_slice_u64: np.ndarray) -> np.ndarray:
    """Vectorized 40-bit uint64 packing for overlapping 20-mers from seq_slice_u64 (values in 0..3)."""
    k4 = (
        seq_slice_u64[:-3]
        | (seq_slice_u64[1:-2] << np.uint64(2))
        | (seq_slice_u64[2:-1] << np.uint64(4))
        | (seq_slice_u64[3:] << np.uint64(6))
    )
    return (
        k4[:-16]
        | (k4[4:-12] << np.uint64(8))
        | (k4[8:-8] << np.uint64(16))
        | (k4[12:-4] << np.uint64(24))
        | (k4[16:] << np.uint64(32))
    )


def _popcount_u64_masked(m: np.ndarray) -> np.ndarray:
    """Counts set bits in 40-bit even-bit mismatch words via np.bitwise_count or SWAR."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(m)
    c = (m + (m >> np.uint64(2))) & _SWAR_C1  # pragma: no cover
    c = (c + (c >> np.uint64(4))) & _SWAR_C2  # pragma: no cover
    return ((c * _SWAR_MUL) >> np.uint64(32)) & np.uint64(0x3F)  # pragma: no cover


def _scan_strand_numpy(
    seq_2bit: np.ndarray,
    ambig_mask: Optional[np.ndarray],
    spacer_u64s: np.ndarray,
    spacer_max_mm: np.ndarray,
    core_length: int,
    is_reverse: bool,
    batch_size: int = 16_384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy batched 40-bit uint64 multi-guide scanner matching CPUAligner invariants."""
    n = int(seq_2bit.size)
    ng = int(spacer_u64s.size)
    if n < 20 or ng == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        return empty_i64, empty_i64, empty_i64, np.empty(0, dtype=np.uint32)

    num_windows = n - 19
    g_tile_size = min(ng, 32)
    max_mm_col = spacer_max_mm[:, None]

    out_g_parts: List[np.ndarray] = []
    out_scan_parts: List[np.ndarray] = []
    out_tlen_parts: List[np.ndarray] = []
    out_mask_parts: List[np.ndarray] = []

    for batch_start in range(0, num_windows, batch_size):
        batch_end = min(batch_start + batch_size, num_windows)
        if ambig_mask is not None and np.all(ambig_mask[batch_start : batch_end + 19]):
            continue

        slice_2bit = seq_2bit[batch_start : batch_end + 19]
        if ambig_mask is not None:
            raw_slice = np.where(slice_2bit > 3, np.uint8(0), slice_2bit).astype(np.uint64)
            win_ambig = np.lib.stride_tricks.sliding_window_view(
                ambig_mask[batch_start : batch_end + 19],
                window_shape=20,
            )
            protospacer_clear = ~np.any(win_ambig, axis=1)
        else:
            raw_slice = slice_2bit.astype(np.uint64)
            protospacer_clear = None

        w20 = _pack_20mers_u64(raw_slice)

        for gs in range(0, ng, g_tile_size):
            ge = min(gs + g_tile_size, ng)
            g_words = spacer_u64s[gs:ge, None]
            x = w20[None, :] ^ g_words
            m = (x | (x >> np.uint64(1))) & _MASK_40
            mm = _popcount_u64_masked(m)
            cand_mask = mm <= max_mm_col[gs:ge]
            if protospacer_clear is not None:
                cand_mask &= protospacer_clear[None, :]
            if not np.any(cand_mask):
                continue

            local_g, local_w = np.nonzero(cand_mask)
            scan_offsets = batch_start + local_w
            target_lens = np.minimum(23, n - scan_offsets)

            if ambig_mask is not None:
                pam_clear = np.array(
                    [
                        not np.any(ambig_mask[int(s) + 20 : int(s) + int(t)])
                        for s, t in zip(scan_offsets, target_lens)
                    ],
                    dtype=bool,
                )
                if not np.any(pam_clear):
                    continue
                local_g = local_g[pam_clear]
                local_w = local_w[pam_clear]
                scan_offsets = scan_offsets[pam_clear]
                target_lens = target_lens[pam_clear]

            if is_reverse:
                fwd_offsets = n - scan_offsets - target_lens
            else:
                fwd_offsets = scan_offsets

            core_mask = (fwd_offsets >= 0) & (fwd_offsets < core_length)
            if not np.any(core_mask):
                continue

            local_g = local_g[core_mask]
            local_w = local_w[core_mask]
            scan_offsets = scan_offsets[core_mask]
            target_lens = target_lens[core_mask]

            hit_m = m[local_g, local_w]
            even_bits = (hit_m[:, None] >> _SHIFTS_20) & np.uint64(1)
            mask20 = (even_bits.astype(np.uint32) * _BITS_20).sum(axis=1, dtype=np.uint32)

            out_g_parts.append((gs + local_g).astype(np.int64))
            out_scan_parts.append(scan_offsets.astype(np.int64))
            out_tlen_parts.append(target_lens.astype(np.int64))
            out_mask_parts.append(mask20)

    if not out_g_parts:
        empty_i64 = np.empty(0, dtype=np.int64)
        return empty_i64, empty_i64, empty_i64, np.empty(0, dtype=np.uint32)

    return (
        np.concatenate(out_g_parts),
        np.concatenate(out_scan_parts),
        np.concatenate(out_tlen_parts),
        np.concatenate(out_mask_parts),
    )


class MultiGuideChunkAligner:
    """Shared-chunk aligner evaluating multiple CRISPR guides per pre-encoded chunk.

    Encodes each genomic chunk (`seq_2bit`, `ambig_mask`, optional `rc_seq_2bit`) once
    and scans all unique 20 nt guide spacers across it in bounded memory, producing
    `AlignmentResult` instances bit-for-bit identical to `CPUAligner.align()`.
    """

    def __init__(self, use_numba: Optional[bool] = None) -> None:
        self._use_numba = _HAS_NUMBA if use_numba is None else bool(use_numba and _HAS_NUMBA)

    @property
    def backend_name(self) -> str:
        return "cpu-numpy-shared-numba" if self._use_numba else "cpu-numpy-shared"

    @staticmethod
    def encode_chunk(
        chunk: ChunkDescriptor,
        allow_ambiguity: bool = True,
        need_reverse_strand: bool = True,
    ) -> PreEncodedChunk:
        """Encodes chunk sequence data and optional reverse-complement array once."""
        t0 = time.perf_counter()
        seq_2bit, seq_str, ambig_mask = CPUAligner._resolve_chunk_sequence_and_mask(
            chunk.sequence_data,
            allow_ambiguity=allow_ambiguity,
        )
        rc_seq_2bit: Optional[np.ndarray] = None
        rc_ambig_mask: Optional[np.ndarray] = None
        if need_reverse_strand and seq_2bit.size >= 20 and not (
            ambig_mask is not None and bool(np.all(ambig_mask))
        ):
            rc_seq_2bit = np.ascontiguousarray((seq_2bit ^ 3)[::-1])
            if ambig_mask is not None:
                rc_ambig_mask = np.ascontiguousarray(ambig_mask[::-1])
        encode_elapsed = time.perf_counter() - t0
        return PreEncodedChunk(
            chunk=chunk,
            seq_2bit=seq_2bit,
            seq_str=seq_str,
            ambig_mask=ambig_mask,
            rc_seq_2bit=rc_seq_2bit,
            rc_ambig_mask=rc_ambig_mask,
            encode_seconds=encode_elapsed,
        )

    def align_encoded_chunk(
        self,
        encoded_chunk: PreEncodedChunk,
        specs: Sequence[GuideScanSpec],
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, AlignmentResult]:
        """Evaluates all `specs` against a single pre-encoded genomic chunk.

        Args:
            encoded_chunk: PreEncodedChunk created via `encode_chunk()`.
            specs: Sequence of GuideScanSpec instances (distinct `guide_id`s).
            cancel_check: Optional cooperative cancellation callback.

        Returns:
            Dictionary `{guide_id: AlignmentResult}` preserving input guide isolation.
        """
        t_start = time.perf_counter()
        if not specs:
            return {}

        seen_ids = set()
        for spec in specs:
            if spec.guide_id in seen_ids:
                raise ValueError(f"Duplicate guide_id '{spec.guide_id}' in shared scan batch")
            seen_ids.add(spec.guide_id)

        chunk = encoded_chunk.chunk
        seq_2bit = encoded_chunk.seq_2bit
        seq_len = int(seq_2bit.size)

        if seq_len < 20 or (encoded_chunk.ambig_mask is not None and bool(np.all(encoded_chunk.ambig_mask))):
            num_win = 0 if seq_len < 20 else seq_len - 19
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                spec.guide_id: AlignmentResult(
                    chunk_id=chunk.chunk_id,
                    chromosome=chunk.chromosome,
                    hits=[],
                    total_windows_evaluated=num_win,
                    execution_time_ms=elapsed_ms,
                    backend="cpu-numpy",
                    config=spec.to_alignment_config(),
                )
                for spec in specs
            }

        # Group specs by unique 20 nt spacer so duplicate sequences scan once
        groups_by_spacer: Dict[str, _UniqueSpacerGroup] = {}
        unique_groups: List[_UniqueSpacerGroup] = []
        for idx, spec in enumerate(specs):
            spacer = spec.guide_target.spacer if spec.guide_target.spacer else spec.guide_target.sequence
            if len(spacer) != 20:
                raise ValueError(f"Shared scanner requires 20 nt spacer, got {len(spacer)} for '{spec.guide_id}'")
            grp = groups_by_spacer.get(spacer)
            if grp is None:
                grp = _UniqueSpacerGroup(
                    spacer_seq=spacer,
                    encoded_u64=encode_spacer_u64(spec.guide_target.encoded_2bit[:20]),
                    max_mismatches=spec.max_mismatches,
                    need_forward=True,
                    need_reverse=spec.search_reverse_strand,
                    member_indices=[idx],
                )
                groups_by_spacer[spacer] = grp
                unique_groups.append(grp)
            else:
                if spec.max_mismatches > grp.max_mismatches:
                    grp.max_mismatches = spec.max_mismatches
                if spec.search_reverse_strand:
                    grp.need_reverse = True
                grp.member_indices.append(idx)

        spacer_u64s = np.array([g.encoded_u64 for g in unique_groups], dtype=np.uint64)
        spacer_max_mm = np.array([g.max_mismatches for g in unique_groups], dtype=np.int64)
        batch_size = min(spec.batch_size for spec in specs)

        hits_per_guide: List[List[RawCandidateHit]] = [[] for _ in specs]
        core_length = chunk.core_length
        seq_str = encoded_chunk.seq_str

        def _dispatch_strand(
            strand: Strand,
            strand_seq_2bit: np.ndarray,
            g_arr: np.ndarray,
            scan_arr: np.ndarray,
            tlen_arr: np.ndarray,
            mask_arr: np.ndarray,
        ) -> None:
            is_rev = strand == Strand.REVERSE
            for k in range(g_arr.size):
                g_idx = int(g_arr[k])
                grp = unique_groups[g_idx]
                if is_rev and not grp.need_reverse:
                    continue

                scan_offset = int(scan_arr[k])
                target_len = int(tlen_arr[k])
                bitmask = int(mask_arr[k])
                fwd_offset = (seq_len - scan_offset - target_len) if is_rev else scan_offset
                global_start = chunk.global_start + fwd_offset
                global_end = global_start + target_len
                genomic_pos = chunk.to_1based_coordinate(fwd_offset)

                if not is_rev and seq_str is not None:
                    target_seq = seq_str[scan_offset : scan_offset + target_len]
                else:
                    target_seq = TwoBitEncoder.decode(
                        strand_seq_2bit[scan_offset : scan_offset + target_len]
                    )
                pam_seq = target_seq[20:] if target_len > 20 else ""

                # Materialize per-member hits respecting per-guide thresholds & seed lengths
                cached_mm_by_seed: Dict[int, MismatchInfo] = {}
                for member_idx in grp.member_indices:
                    spec = specs[member_idx]
                    if is_rev and not spec.search_reverse_strand:
                        continue
                    mm_info = cached_mm_by_seed.get(spec.seed_length)
                    if mm_info is None:
                        mm_info = MismatchInfo.from_bitmask(
                            bitmask=bitmask,
                            spacer_length=20,
                            seed_length=spec.seed_length,
                        )
                        cached_mm_by_seed[spec.seed_length] = mm_info
                    if mm_info.count > spec.max_mismatches:
                        continue
                    hits_per_guide[member_idx].append(
                        RawCandidateHit(
                            chunk_id=chunk.chunk_id,
                            chromosome=chunk.chromosome,
                            local_offset=fwd_offset,
                            global_start=global_start,
                            global_end=global_end,
                            genomic_position=genomic_pos,
                            strand=strand,
                            mismatch_info=mm_info,
                            pam_sequence=pam_seq,
                            target_sequence=target_seq,
                        )
                    )

        # 1. Forward strand scan across all unique spacers
        if self._use_numba:
            fg, fscan, ftlen, fmask = _scan_strand_numba(
                seq_2bit=seq_2bit,
                spacer_u64s=spacer_u64s,
                spacer_max_mm=spacer_max_mm,
                core_length=core_length,
                is_reverse=False,
            )
        else:
            fg, fscan, ftlen, fmask = _scan_strand_numpy(
                seq_2bit=seq_2bit,
                ambig_mask=encoded_chunk.ambig_mask,
                spacer_u64s=spacer_u64s,
                spacer_max_mm=spacer_max_mm,
                core_length=core_length,
                is_reverse=False,
                batch_size=batch_size,
            )
        if fg.size > 0:
            _dispatch_strand(Strand.FORWARD, seq_2bit, fg, fscan, ftlen, fmask)

        if cancel_check is not None and cancel_check():
            raise InterruptedError("Shared chunk alignment cancelled after forward strand")

        # 2. Reverse strand scan across unique spacers needing reverse strand
        rev_indices = [idx for idx, g in enumerate(unique_groups) if g.need_reverse]
        if rev_indices:
            rc_seq_2bit = encoded_chunk.rc_seq_2bit
            rc_ambig_mask = encoded_chunk.rc_ambig_mask
            if rc_seq_2bit is None:
                rc_seq_2bit = np.ascontiguousarray((seq_2bit ^ 3)[::-1])
                rc_ambig_mask = (
                    np.ascontiguousarray(encoded_chunk.ambig_mask[::-1])
                    if encoded_chunk.ambig_mask is not None
                    else None
                )
            if len(rev_indices) == len(unique_groups):
                rev_u64s = spacer_u64s
                rev_max_mm = spacer_max_mm
                rev_group_lookup = None
            else:
                rev_u64s = spacer_u64s[rev_indices]
                rev_max_mm = spacer_max_mm[rev_indices]
                rev_group_lookup = rev_indices

            if self._use_numba:
                rg, rscan, rtlen, rmask = _scan_strand_numba(
                    seq_2bit=rc_seq_2bit,
                    spacer_u64s=rev_u64s,
                    spacer_max_mm=rev_max_mm,
                    core_length=core_length,
                    is_reverse=True,
                )
            else:
                rg, rscan, rtlen, rmask = _scan_strand_numpy(
                    seq_2bit=rc_seq_2bit,
                    ambig_mask=rc_ambig_mask,
                    spacer_u64s=rev_u64s,
                    spacer_max_mm=rev_max_mm,
                    core_length=core_length,
                    is_reverse=True,
                    batch_size=batch_size,
                )
            if rg.size > 0:
                if rev_group_lookup is not None:
                    rg = np.array([rev_group_lookup[int(x)] for x in rg], dtype=np.int64)
                _dispatch_strand(Strand.REVERSE, rc_seq_2bit, rg, rscan, rtlen, rmask)

        # Preserve deterministic sort order matching CPUAligner._align_chunk
        num_win = seq_len - 19
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        results: Dict[str, AlignmentResult] = {}
        for idx, spec in enumerate(specs):
            ghits = hits_per_guide[idx]
            if len(ghits) > 1:
                ghits.sort(key=lambda h: (h.local_offset, h.strand))
            results[spec.guide_id] = AlignmentResult(
                chunk_id=chunk.chunk_id,
                chromosome=chunk.chromosome,
                hits=ghits,
                total_windows_evaluated=num_win,
                execution_time_ms=elapsed_ms,
                backend="cpu-numpy",
                config=spec.to_alignment_config(),
            )
        return results


__all__ = [
    "GuideScanSpec",
    "PreEncodedChunk",
    "MultiGuideChunkAligner",
    "encode_spacer_u64",
]
