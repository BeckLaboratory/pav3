"""Read and check alignments made outside PAV.

Alignment importing reads existing alignments of an assembly (SAM, gzip- or bgzip-compressed SAM, BAM, or CRAM),
checks them against the reference and the assembly, and writes them in the same form as alignments PAV makes with its
aligner: bgzipped SAM with the original header and SEQ and QUAL set to "*".

Checks:

* Header (before records are read): For each @SQ sequence that is also in the reference, the length (LN) must match
  the reference, and the checksum (M5) must match the reference if it is checked. CRAM headers must have checksums
  for these sequences. All header problems are reported together.
* Records: The reference sequence (RNAME) of mapped records must be in the reference, the query sequence (QNAME) of
  every record must be in the assembly, and the query length from the CIGAR string (including clipping) must be the
  assembly sequence length. When a record fails, records are no longer written, and the rest of the file is scanned so
  all problems are reported together.
* Records, failing on the first bad record: SEQ (when present) must have the length of the query-consuming CIGAR
  operations, and optionally, SEQ must match the assembly (only A, C, G, and T are compared, case-insensitive).

Reading uses :class:`pav3.io.SamStreamer`, which reads SAM as text and BAM and CRAM with pysam in file order (no index
is needed). CRAM is decoded with the reference.
"""

__all__ = [
    'strip_seq_qual',
    'parse_sq_header',
    'check_align_header',
    'import_alignments',
]

from collections.abc import Iterable
import contextlib
import logging
from pathlib import Path
from typing import Any, Optional

import agglovar
from agglovar.align import op
import numpy as np
import polars as pl
import pysam

from ..errors import PavInputError
from ..io import BGZFWriterIO, SamStreamer, detect_align_format
from ..util import name_list
from .tables import qry_hard_clip_start

logger = logging.getLogger(__name__)

_SEQ_CHECK_WINDOW: int = 8 * 1024 * 1024
"""Window size for comparing SEQ with the assembly (limits memory for long records)."""

_SEQ_NORM = bytes(
    (c if c in b'ACGT' else c - 32 if c in b'acgt' else ord('N')) for c in range(256)
)
"""Translation table: A, C, G, and T (either case) to upper case, everything else to "N" (not compared)."""

_SEQ_COMP = bytes.maketrans(b'ACGT', b'TGCA')
"""Complement table for sequences normalized with `_SEQ_NORM`."""

_N = ord('N')


#
# Messages
#

def _count_clause(names: Iterable[str], singular: str, plural: str) -> Optional[str]:
    """Format one clause of an error message counting sequences.

    :param names: Distinct sequence names in order of appearance.
    :param singular: Text after the count for one sequence (e.g. "sequence missing in the reference").
    :param plural: Text after the count for more than one sequence.

    :returns: Clause (e.g. '2 sequences missing in the reference ("chrA", "chrB")'), or `None` if `names` is empty.
    """
    names = list(names)

    if not names:
        return None

    return f'{len(names):,d} {singular if len(names) == 1 else plural} ({name_list(names)})'


def _join_clauses(clauses: Iterable[Optional[str]]) -> str:
    """Join clauses with "and" (two clauses) or commas and "and" (three or more), dropping missing clauses.

    :param clauses: Clauses, `None` for clauses to leave out.

    :returns: Joined clauses.
    """
    clauses = [clause for clause in clauses if clause]

    if len(clauses) <= 2:
        return ' and '.join(clauses)

    return ', '.join(clauses[:-1]) + ', and ' + clauses[-1]


def _record_desc(record_n: int, line: str) -> str:
    """Describe an alignment record for an error message.

    :param record_n: Record number (1-based, header lines not counted).
    :param line: Record line.

    :returns: Description (e.g. 'alignment record 1,234 (QNAME "ctg1", flag 16, chr1:1,000,001)').
    """
    tok = line.split('\t', 4)
    desc = f'alignment record {record_n:,d}'

    try:
        desc += f' (QNAME "{tok[0]}", flag {int(tok[1])}, {tok[2]}:{int(tok[3]):,d})'
    except (IndexError, ValueError):
        pass

    return desc


#
# SAM lines
#

def _split_record(line: str) -> tuple[list[str], int, int]:
    """Split the first nine fields of a SAM record and find SEQ without copying it.

    :param line: SAM record line.

    :returns: A tuple of the first nine fields (QNAME to TLEN), the start of SEQ in `line`, and the end of SEQ in `line`
        (the tab before QUAL).

    :raises ValueError: If the record has fewer than 11 fields.
    """
    tok = []
    pos = 0

    for _ in range(9):
        tab = line.find('\t', pos)

        if tab < 0:
            raise ValueError(f'Expected at least 11 tab-separated fields, found {len(tok) + 1}')

        tok.append(line[pos:tab])
        pos = tab + 1

    seq_end = line.find('\t', pos)

    if seq_end < 0:
        raise ValueError('Expected at least 11 tab-separated fields, found 10')

    return tok, pos, seq_end


def _line_end(line: str) -> int:
    """Get the end of a line without trailing newline characters (without copying the line).

    :param line: Line.

    :returns: Position of the end of the line content.
    """
    end = len(line)

    while end > 0 and line[end - 1] in '\r\n':
        end -= 1

    return end


def strip_seq_qual(line: str) -> str:
    """Set SEQ and QUAL of a SAM record to "*".

    PAV does not use SEQ and QUAL from alignment files (sequence is read from the assembly), so they are removed
    from the alignment files it keeps. Header lines (starting with "@") are returned unchanged. A trailing newline is
    kept if present.

    :param line: SAM line.

    :returns: SAM line with SEQ and QUAL set to "*".

    :raises ValueError: If a record line has fewer than 11 fields.
    """
    if line.startswith('@'):
        return line

    _, seq_start, seq_end = _split_record(line)

    qual_end = line.find('\t', seq_end + 1)

    if qual_end < 0:
        qual_end = _line_end(line)

    return line[:seq_start] + '*\t*' + line[qual_end:]


#
# Header
#

def parse_sq_header(header_lines: Iterable[str]) -> dict[str, dict[str, str]]:
    """Get reference sequence (@SQ) records from SAM header lines.

    :param header_lines: SAM header lines.

    :returns: A dict keyed by sequence name (SN) with a dict of tags for each sequence (e.g. {"LN": "248387328",
        "M5": "..."}).

    :raises ValueError: If an @SQ line has no SN tag or a sequence name appears more than once.
    """
    sq_dict = dict()

    for line in header_lines:
        if not line.startswith('@SQ\t'):
            continue

        tags = dict(
            tok.split(':', 1) for tok in line.rstrip('\r\n').split('\t')[1:] if ':' in tok
        )

        if 'SN' not in tags:
            raise ValueError(f'Alignment header has an @SQ line without a sequence name (SN): {line.strip()}')

        name = tags.pop('SN')

        if name in sq_dict:
            raise ValueError(f'Alignment header has more than one @SQ line for sequence "{name}"')

        sq_dict[name] = tags

    return sq_dict


def check_align_header(
        header_lines: Iterable[str],
        ref_len: dict[str, int],
        ref_md5: Optional[dict[str, str]] = None,
        require_md5: bool = False,
        align_path: Optional[str | Path] = None,
) -> dict[str, int]:
    """Check reference sequences in an alignment header against the reference.

    Only @SQ sequences in the reference are checked (records on other sequences fail when records are read). For each:

    * Length (LN) must match the reference length.
    * If `ref_md5` is given, the checksum (M5) must match the reference checksum (MD5 of the upper-case sequence, as
      the SAM specification defines M5). Sequences without M5 are not checked, unless `require_md5` is set.

    All problems are reported in one error.

    :param header_lines: SAM header lines.
    :param ref_len: Reference sequence lengths keyed by sequence name.
    :param ref_md5: Reference sequence checksums (lower-case hex MD5) keyed by sequence name, or `None` to skip
        checksums.
    :param require_md5: If `True` and checksums are checked, sequences without M5 are an error (CRAM).
    :param align_path: Alignment file path for error messages.

    :returns: Counts of @SQ sequences ("sq"), those in the reference ("sq_ref"), those with checksums checked
        ("md5_checked"), and those in the reference without a checksum ("md5_missing").

    :raises PavInputError: If any sequence fails a check.
    """
    path_str = f': {align_path}' if align_path is not None else ''

    try:
        sq_dict = parse_sq_header(header_lines)
    except ValueError as e:
        raise PavInputError(f'Error reading alignment header: {e}{path_str}') from e

    len_diff = []
    md5_diff = []
    md5_missing = []
    bad_len = []

    n_ref = 0
    n_md5 = 0

    for name, tags in sq_dict.items():
        if name not in ref_len:
            continue

        n_ref += 1

        if 'LN' in tags:
            try:
                if int(tags['LN']) != ref_len[name]:
                    len_diff.append(name)
            except ValueError:
                bad_len.append(name)

        if ref_md5 is not None:
            if 'M5' in tags:
                n_md5 += 1

                if tags['M5'].strip().lower() != ref_md5[name].lower():
                    md5_diff.append(name)
            else:
                md5_missing.append(name)

    errors = [
        _count_clause(
            len_diff,
            'sequence with a length (LN) that differs from the reference',
            'sequences with lengths (LN) that differ from the reference'
        ),
        _count_clause(
            bad_len,
            'sequence with a length (LN) that is not an integer',
            'sequences with lengths (LN) that are not integers'
        ),
        _count_clause(
            md5_diff,
            'sequence with a checksum (M5) that differs from the reference',
            'sequences with checksums (M5) that differ from the reference'
        ),
    ]

    if require_md5:
        errors.append(_count_clause(
            md5_missing,
            'sequence without a checksum (M5), which CRAM requires',
            'sequences without a checksum (M5), which CRAM requires'
        ))

    if any(errors):
        raise PavInputError(f'Error reading alignment header: Header has {_join_clauses(errors)}{path_str}')

    return {
        'sq': len(sq_dict),
        'sq_ref': n_ref,
        'md5_checked': n_md5,
        'md5_missing': len(md5_missing),
    }


#
# Records
#

_PROBLEM_CLAUSES = {
    'ref': ('sequence missing in the reference', 'sequences missing in the reference'),
    'qry': ('sequence missing in the sample assembly', 'sequences missing in the sample assembly'),
    'qry_len': (
        'sequence with a length that differs from the sample assembly',
        'sequences with lengths that differ from the sample assembly'
    ),
}
"""Record problems reported together after the whole file is read (singular and plural clauses of the message)."""


def _check_record_names(
        tok: list[str],
        flag: int,
        ref_len: dict[str, int],
        qry_len: dict[str, int],
        problems: dict[str, dict[str, None]],
) -> Optional[np.ndarray]:
    """Check sequence names and the query length of one record, adding problems to `problems`.

    :param tok: First nine fields of the record.
    :param flag: Record flags.
    :param ref_len: Reference sequence lengths.
    :param qry_len: Assembly sequence lengths.
    :param problems: Sequence names for each kind of problem (keys of `_PROBLEM_CLAUSES`, dicts used as ordered sets).

    :returns: Alignment operations, or `None` if the record has no CIGAR string or failed a check.

    :raises ValueError: If a mapped record has no reference name.
    """
    qname, rname, cigar = tok[0], tok[2], tok[5]
    is_ok = True

    if not flag & 0x4:
        if rname == '*':
            raise ValueError('Mapped record (flag 0x4 not set) has no reference sequence name (RNAME "*")')

        if rname not in ref_len:
            problems['ref'][rname] = None
            is_ok = False

    if qname not in qry_len:
        problems['qry'][qname] = None
        return None

    if cigar == '*':
        return None

    op_arr = op.cigar_to_arr(cigar)

    # Full query length: query-consuming operations and hard-clipping
    if int(op_arr[np.isin(op_arr[:, 0], op.ADV_QRY_ARR), 1].sum()) != qry_len[qname]:
        problems['qry_len'][qname] = None
        is_ok = False

    return op_arr if is_ok else None


def _problems_error(
        problems: dict[str, dict[str, None]],
        align_path: str,
) -> PavInputError:
    """Get the error reporting all problems found in alignment records.

    :param problems: Sequence names for each kind of problem (see `_check_record_names`).
    :param align_path: Alignment file path for the error message.

    :returns: Error.
    """
    clauses = [_count_clause(problems[key], *_PROBLEM_CLAUSES[key]) for key in _PROBLEM_CLAUSES]

    return PavInputError(f'Error reading alignments: Alignment contains {_join_clauses(clauses)}: {align_path}')


def _first_seq_mismatch(
        line: str,
        seq_start: int,
        seq_end: int,
        is_rev: bool,
        qry_fasta: pysam.FastaFile,
        qry_id: str,
        qry_pos: int,
        window: int = _SEQ_CHECK_WINDOW,
) -> Optional[int]:
    """Compare SEQ of a record with the assembly.

    Only positions where both sequences have A, C, G, or T are compared (case-insensitive). IUPAC codes, "N", and "="
    (SAM "same as reference") are not compared, and BAM and CRAM store characters outside the IUPAC alphabet as "N".
    SEQ is read from the record line one window at a time, so a long SEQ is not copied.

    :param line: Record line.
    :param seq_start: Start of SEQ in `line`.
    :param seq_end: End of SEQ in `line`.
    :param is_rev: `True` if the record is reverse-complemented (SEQ is the reverse complement of the assembly).
    :param qry_fasta: Open assembly FASTA.
    :param qry_id: Assembly sequence name.
    :param qry_pos: Position of the first base of SEQ in the assembly sequence (forward orientation, after
        hard-clipping).
    :param window: Compare in windows of this size.

    :returns: Position of the first mismatch in the assembly sequence, or `None` if the sequences match.
    """
    seq_len = seq_end - seq_start

    for win_pos in range(0, seq_len, window):
        win_end = min(win_pos + window, seq_len)

        if is_rev:
            seq_win = (
                line[seq_end - win_end:seq_end - win_pos].encode('ascii', errors='replace')
                .translate(_SEQ_NORM).translate(_SEQ_COMP)[::-1]
            )
        else:
            seq_win = (
                line[seq_start + win_pos:seq_start + win_end].encode('ascii', errors='replace').translate(_SEQ_NORM)
            )

        fa_win = (
            qry_fasta.fetch(qry_id, qry_pos + win_pos, qry_pos + win_end)
            .encode('ascii', errors='replace').translate(_SEQ_NORM)
        )

        if seq_win == fa_win:
            continue

        if len(seq_win) != len(fa_win):  # Assembly is shorter than SEQ (lengths are checked before)
            return qry_pos + win_pos + min(len(seq_win), len(fa_win))

        seq_arr = np.frombuffer(seq_win, dtype=np.uint8)
        fa_arr = np.frombuffer(fa_win, dtype=np.uint8)

        diff = np.flatnonzero((seq_arr != fa_arr) & (seq_arr != _N) & (fa_arr != _N))

        if diff.size > 0:
            return qry_pos + win_pos + int(diff[0])

    return None


def import_alignments(
        align_path: str | Path,
        out_sam: str | Path,
        ref_fa: str | Path,
        ref_fai: str | Path,
        qry_fa: str | Path,
        qry_fai: str | Path,
        ref_info: Optional[str | Path] = None,
        check_md5: bool = True,
        check_seq: bool = False,
        threads: int = 1,
) -> dict[str, Any]:
    """Check alignments made outside PAV and write them as bgzipped SAM with SEQ and QUAL removed.

    See the module documentation for the checks. Secondary alignments are written (PAV drops them when it reads
    alignment records). If any check fails, the output file is removed.

    :param align_path: Alignment file (SAM, gzip- or bgzip-compressed SAM, BAM, or CRAM).
    :param out_sam: Output file (bgzipped SAM).
    :param ref_fa: Reference FASTA (decodes CRAM).
    :param ref_fai: Reference FASTA index.
    :param qry_fa: Assembly FASTA (indexed).
    :param qry_fai: Assembly FASTA index.
    :param ref_info: Reference information table with checksums (Parquet with "chrom" and "md5" columns, see
        `agglovar.fa.fa_info`). Required if checksums are checked.
    :param check_md5: Check reference checksums (M5) in the header. Always checked for CRAM.
    :param check_seq: Compare SEQ with the assembly when present.
    :param threads: Number of htslib decompression threads for BAM and CRAM.

    :returns: A dict with the detected format ("format"), whether checksums were checked ("check_md5"), counts of
        records read ("records"), unmapped records ("unmapped"), secondary records ("secondary"), and records with SEQ
        compared to the assembly ("seq_checked"), and header counts (see :func:`check_align_header`).

    :raises PavInputError: If the alignment file is missing or not a recognized format, or if any check fails.
    :raises ValueError: If checksums are checked and `ref_info` is missing.
    """
    align_path = str(align_path)
    out_sam = Path(out_sam)

    align_format = detect_align_format(align_path)

    check_md5 = check_md5 or align_format == 'cram'

    if check_md5 and ref_info is None:
        raise ValueError('A reference information table (ref_info) is required to check reference checksums')

    ref_len = dict(agglovar.fa.read_fai(ref_fai).select('chrom', 'len').iter_rows())
    qry_len = dict(agglovar.fa.read_fai(qry_fai).select('chrom', 'len').iter_rows())
    ref_md5 = dict(pl.read_parquet(ref_info, columns=['chrom', 'md5']).iter_rows()) if check_md5 else None

    stats = {
        'format': align_format,
        'check_md5': check_md5,
        'records': 0,
        'unmapped': 0,
        'secondary': 0,
        'seq_checked': 0,
    }

    problems: dict[str, dict[str, None]] = {key: {} for key in _PROBLEM_CLAUSES}
    header_lines: list[str] = []
    record_n = 0

    try:
        with (
            SamStreamer(align_path, file_type=align_format, ref_fa=ref_fa, threads=threads) as line_iter,
            pysam.FastaFile(str(qry_fa)) if check_seq else contextlib.nullcontext() as qry_fasta,
            BGZFWriterIO(out_sam, compresslevel=1) as out_file,  # Temporary file read once (UTF-8 text)
        ):
            def write_header() -> None:
                """Check the header and write it (before the first record)."""
                stats.update(check_align_header(
                    header_lines, ref_len, ref_md5, require_md5=align_format == 'cram', align_path=align_path
                ))

                out_file.write(''.join(header_lines))

            for line in line_iter:
                if not line or line.isspace():
                    continue

                if not line.endswith('\n'):
                    line += '\n'

                # Header
                if line.startswith('@'):
                    if record_n > 0:
                        raise PavInputError(
                            f'Error reading alignments: Header line after alignment records '
                            f'("{line[:20].strip()}..."): {align_path}'
                        )

                    header_lines.append(line)
                    continue

                if record_n == 0:
                    write_header()

                # Record
                record_n += 1

                try:
                    tok, seq_start, seq_end = _split_record(line)
                    flag = int(tok[1])
                    op_arr = _check_record_names(tok, flag, ref_len, qry_len, problems)

                except ValueError as e:
                    raise PavInputError(
                        f'Error reading alignments: Malformed {_record_desc(record_n, line)}: {e}: {align_path}'
                    ) from e

                # After a problem, records are not written and only names and lengths are checked, so the error
                # reports every problem in the file
                if any(problems.values()):
                    continue

                stats['unmapped'] += bool(flag & 0x4)
                stats['secondary'] += bool(flag & 0x100)

                if op_arr is not None and not (seq_end - seq_start == 1 and line[seq_start] == '*'):
                    seq_len = int(op_arr[np.isin(op_arr[:, 0], op.CONSUMES_QRY_ARR), 1].sum())

                    if seq_end - seq_start != seq_len:
                        raise PavInputError(
                            f'Error reading alignments: SEQ length of {_record_desc(record_n, line)} differs from '
                            f'the query length of its CIGAR operations ({seq_end - seq_start:,d} != {seq_len:,d}): '
                            f'{align_path}'
                        )

                    if check_seq:
                        is_rev = bool(flag & 0x10)

                        mismatch_pos = _first_seq_mismatch(
                            line, seq_start, seq_end, is_rev, qry_fasta, tok[0], qry_hard_clip_start(op_arr, is_rev)
                        )

                        if mismatch_pos is not None:
                            raise PavInputError(
                                f'Error reading alignments: SEQ of {_record_desc(record_n, line)} does not match the '
                                f'sample assembly (first mismatch at query position {mismatch_pos + 1:,d}): '
                                f'{align_path}'
                            )

                        stats['seq_checked'] += 1

                out_file.write(strip_seq_qual(line))

            if record_n == 0:  # No records
                write_header()

            if any(problems.values()):
                raise _problems_error(problems, align_path)

        stats['records'] = record_n

    except BaseException as e:
        out_sam.unlink(missing_ok=True)

        # htslib cannot decode CRAM records on sequences missing in the reference, and its error does not say why
        if align_format == 'cram' and isinstance(e, PavInputError) and isinstance(e.__cause__, OSError):
            _add_cram_missing_ref_note(e, header_lines, ref_len)

        raise

    return stats


def _add_cram_missing_ref_note(
        e: PavInputError,
        header_lines: list[str],
        ref_len: dict[str, int],
) -> None:
    """Add header sequences missing in the reference to a CRAM decoding error.

    :param e: Error to annotate (a note is added to it).
    :param header_lines: Header lines.
    :param ref_len: Reference sequence lengths.
    """
    try:
        missing = [name for name in parse_sq_header(header_lines) if name not in ref_len]
    except ValueError:
        return

    if missing:
        clause = _count_clause(
            missing, 'sequence missing in the reference', 'sequences missing in the reference'
        )

        e.add_note(
            f'The CRAM header has {clause}. CRAM records on these sequences cannot be decoded with the PAV '
            f'reference. CRAM input must be aligned to the reference PAV uses.'
        )
