"""I/O utilities."""

__all__ = [
    'PlainOrGzFile',
    'FastaReader',
    'ALIGN_FORMATS',
    'detect_align_format',
    'SamStreamer',
    'NullWriter',
    'ResourceReader',
    'TempDirContainer',
    'BGZFWriterIO',
]

import codecs
from collections.abc import Mapping
import contextlib
import gzip
import importlib.resources
import os
from pathlib import Path
import pysam
import re
import tempfile
from types import TracebackType
from typing import (
    AnyStr,
    BinaryIO,
    IO,
    Iterable,
    Iterator,
    List,
    Optional,
    Self,
    TextIO,
)

import Bio.bgzf

from .errors import PavInputError


class PlainOrGzFile:
    """Read a plain or a gzipped file using context guard.

    Example::

        with PlainOrGzReader('path/to/file.gz'): ...
    """

    def __init__(self, file_name, mode='rt') -> None:
        """Create a context guard for a plain or a gzipped file.

        :praam file_name: File name.
        :param mode: File mode.
        """
        if file_name is None:
            raise RuntimeError('File name is missing')

        file_name = file_name.strip()

        if not file_name:
            raise RuntimeError('File name is empty')

        if mode is not None:
            mode = mode.strip()

            if not mode:
                mode = 'rt'
        else:
            mode = 'rt'

        self.file_name = file_name
        self.is_gz = file_name.strip().lower().endswith('.gz')

        self.mode = mode

        self.file_handle = None

    def __enter__(self) -> IO:
        """Enter context guard."""
        if self.is_gz:
            self.file_handle = gzip.open(self.file_name, self.mode)
        else:
            self.file_handle = open(self.file_name, self.mode)

        return self.file_handle

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Exit context guard."""
        if self.file_handle is not None:
            self.file_handle.__exit__(exc_type, exc_value, traceback)
            self.file_handle = None


class FastaReader:
    """
    Accepts a FASTA file name or an open FASTA file (pysam.FastaFile) and provides a context-guard for the file.

    Examples:
        with FastaReader('path/to/file.fa.gz'): ...
        with FastaReader(fasta_file): ...  # fasta_file is a pysam.FastaFile
    """

    def __init__(self, file_name) -> None:
        """Create a context guard for a FASTA file.

        :param file_name: File name or open FASTA file.
        """
        if file_name is None:
            raise RuntimeError('File name or open FASTA file is missing')

        if isinstance(file_name, str):
            file_name = file_name.strip()

            if not file_name:
                raise RuntimeError('File name is empty')

            if not os.path.isfile(file_name):
                raise RuntimeError(f'File name does not exist or is not a regular file: {file_name}')

            self.is_pysam = False

            self.file_name = file_name
            self.file_handle = None

        elif isinstance(file_name, pysam.FastaFile):
            self.is_pysam = True

            self.file_name = "<pysam.FastaFile Object>"
            self.file_handle = file_name

        else:
            raise RuntimeError(
                f'File name or open FASTA file is not a string or a pysam.FastaFile: '
                f'{file_name} (type "{type(file_name)}")'
            )

        self.file_handle = None

        self.is_open = False

    def __enter__(self) -> pysam.FastaFile:
        """Enter context guard."""
        if self.is_open:
            raise RuntimeError(f'Enter called: File is already open by this context guard: {self.file_name}')

        if not self.is_pysam:
            self.file_handle = pysam.FastaFile(self.file_name)

        self.is_open = True

        return self.file_handle

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Exit context guard."""
        if not self.is_open:
            raise RuntimeError(f'Exit called: File is not open by this context guard: {self.file_name}')

        if not self.is_pysam:
            self.file_handle.__exit__(exc_type, exc_value, traceback)

        self.is_open = False


ALIGN_FORMATS: tuple[str, ...] = ('sam', 'sam.gz', 'bam', 'cram')
"""Alignment file formats recognized by :func:`detect_align_format` ("sam.gz" is gzip- or bgzip-compressed SAM)."""

_ALIGN_FORMAT_SNIFF_BYTES = 65536
"""Bytes read (after decompression) to recognize SAM text."""


def _cram_no_ref_download() -> None:
    """Keep htslib from downloading CRAM reference sequences.

    When a CRAM record is on a sequence missing from the reference FASTA, htslib looks for it by its checksum in
    "REF_PATH", which defaults to the EBI reference server if not set. PAV reads CRAM only with its own reference, so a
    missing sequence is an error, not a download (compute nodes often have no internet access, and a download could
    hang until it times out). If "REF_PATH" is not set, it is set for the rest of the process to a path that cannot
    exist. A "REF_PATH" set by the user is left alone.
    """
    if not os.environ.get('REF_PATH'):
        os.environ['REF_PATH'] = os.devnull  # htslib appends "/{md5}", which cannot be a file under a device


_SAM_HEADER_RE = re.compile(r'^@[A-Za-z][A-Za-z](\t|$)')
"""SAM header line: "@" and a two-letter record type (e.g. "@HD", "@SQ", "@CO") followed by a tab."""


def _is_sam_text(data: bytes) -> bool:
    """Determine if the start of a file is SAM text.

    The first non-empty line must be a SAM header line or an alignment record with integer FLAG, POS, and MAPQ fields
    (and at least 11 fields if the whole line is in `data`).

    :param data: First bytes of the file (decompressed).

    :returns: `True` if `data` starts like a SAM file.
    """
    # Header text may contain UTF-8 (e.g. paths in @PG CL), and `data` may end in a partial character
    line_list = data.decode('utf-8', errors='replace').split('\n')

    for i, line in enumerate(line_list):
        line = line.rstrip('\r')

        if not line.strip():
            continue

        if line.startswith('@'):
            return _SAM_HEADER_RE.match(line) is not None

        is_complete = i < len(line_list) - 1  # The last element is not followed by a newline in `data`
        tok = line.split('\t')

        if len(tok) < (11 if is_complete else 6):
            return False

        return all(re.fullmatch(r'-?[0-9]+', tok[i]) is not None for i in (1, 3, 4))

    return False


def detect_align_format(filename: str | Path) -> str:
    """Detect the format of an alignment file from its content.

    The file extension is not used. Recognized formats (see ``ALIGN_FORMATS``):

        * "cram": CRAM.
        * "bam": BAM.
        * "sam.gz": SAM compressed with gzip or bgzip.
        * "sam": Uncompressed SAM.

    :param filename: Alignment file name.

    :returns: Format name.

    :raises PavInputError: If the file is missing, not a regular file, empty, or not a recognized alignment format.
    """
    path = Path(filename)

    if not path.is_file():
        raise PavInputError(f'Alignment file is missing or is not a regular file: {filename}')

    with open(path, 'rb') as in_file:
        data = in_file.read(_ALIGN_FORMAT_SNIFF_BYTES)

    if not data:
        raise PavInputError(f'Alignment file is empty: {filename}')

    if data[:4] == b'CRAM':
        return 'cram'

    if data[:2] == b'\x1f\x8b':
        try:
            with gzip.open(path, 'rb') as in_file:
                data = in_file.read(_ALIGN_FORMAT_SNIFF_BYTES)
        except (OSError, EOFError) as e:
            raise PavInputError(
                f'Alignment file is gzip-compressed but cannot be decompressed ({e}): {filename}'
            ) from e

        if data[:4] == b'BAM\x01':
            return 'bam'

        if _is_sam_text(data):
            return 'sam.gz'

    elif _is_sam_text(data):
        return 'sam'

    raise PavInputError(
        f'Alignment file is not SAM, BAM, or CRAM (expected SAM, gzip- or bgzip-compressed SAM, BAM, or CRAM): '
        f'{filename}'
    )


class SamStreamer(object):
    """Stream a SAM, BAM, or CRAM file as SAM text lines.

    Header lines are yielded first, then one line for each alignment record. Each line ends with a newline.

    SAM files (uncompressed, gzip, or bgzip) are read as text, which avoids parsing records with htslib (htslib limits
    the query length of a record, and long clipped CIGAR strings can exceed it). BAM and CRAM files are decoded with
    pysam (htslib) in file order, which does not need an index. CRAM files are decoded with the reference FASTA
    (`ref_fa`).

    An iterator of lines (not a file name) is passed through unchanged.

    Example::

        with SamStreamer('align.bam') as in_file:
            for line in in_file:
                ...

    :ivar filename: File name, or the iterator of lines.
    :ivar file_type: Format ("sam", "sam.gz", "bam", "cram", or "iter").
    :ivar ref_fa: Reference FASTA file (needed for CRAM).
    :ivar threads: Number of htslib decompression threads for BAM and CRAM.
    """

    def __init__(
            self,
            filename: str | Path | Iterable[str],
            file_type: Optional[str] = None,
            ref_fa: Optional[str | Path] = None,
            threads: int = 1,
    ) -> None:
        """Initialize streamer.

        :param filename: File name or an iterator of SAM lines.
        :param file_type: File format ("sam", "sam.gz", "bam", or "cram"), or `None` to detect it from the file
            content (see :func:`detect_align_format`). "iter" if `filename` is an iterator of lines.
        :param ref_fa: Reference FASTA file. Required to read CRAM files.
        :param threads: Number of htslib decompression threads for BAM and CRAM files.

        :raises ValueError: If arguments are invalid.
        :raises PavInputError: If the file is missing, empty, or not a recognized alignment format.
        """
        self.ref_fa = str(ref_fa) if ref_fa is not None else None
        self.threads = max(int(threads), 1)

        self.is_open = False
        self.is_closed = False

        self._stack = contextlib.ExitStack()
        self._align_file = None

        if isinstance(filename, (str, Path)):
            filename = str(filename).strip()

            if not filename:
                raise ValueError('Alignment file name is empty')

            if file_type is None:
                file_type = detect_align_format(filename)
            else:
                file_type = file_type.strip().lower()

                if file_type not in ALIGN_FORMATS:
                    raise ValueError(
                        f'Unknown alignment file type "{file_type}" (expected one of {", ".join(ALIGN_FORMATS)}): '
                        f'{filename}'
                    )

            if file_type == 'cram' and self.ref_fa is None:
                raise ValueError(f'A reference FASTA file is required to read CRAM: {filename}')

        else:
            if file_type is not None and file_type.strip().lower() != 'iter':
                raise ValueError(
                    f'Alignment input is not a file name (type "{type(filename).__name__}"), expected an iterator of '
                    f'lines, but file_type is not "iter" (file_type="{file_type}")'
                )

            file_type = 'iter'

        self.filename = filename
        self.file_type = file_type

    def __enter__(self) -> Iterator[str]:
        """Enter context guard."""
        if self.is_open:
            raise RuntimeError(f'Enter called: File is already open by this context guard: {self.filename}')

        if self.is_closed:
            raise RuntimeError(f'Enter called: File was closed by this context guard: {self.filename}')

        if self.file_type in {'sam', 'sam.gz'}:
            self.iterator = self._stack.enter_context(
                (gzip.open if self.file_type == 'sam.gz' else open)(self.filename, 'rt', encoding='utf-8')
            )

        elif self.file_type in {'bam', 'cram'}:
            if self.file_type == 'cram':
                _cram_no_ref_download()

            # Quiet while opening: htslib reports a missing index as an error, but reading in order does not use one
            verbosity = pysam.set_verbosity(0)

            try:
                self._align_file = self._stack.enter_context(pysam.AlignmentFile(
                    self.filename,
                    'rc' if self.file_type == 'cram' else 'rb',
                    check_sq=False,
                    reference_filename=self.ref_fa if self.file_type == 'cram' else None,
                    threads=self.threads,
                ))
            except (OSError, ValueError) as e:
                raise PavInputError(
                    f'Error reading alignment file ({self.file_type.upper()}): {e}: {self.filename}'
                ) from e

            finally:
                pysam.set_verbosity(verbosity)

            self.iterator = self._align_lines()

        elif self.file_type == 'iter':
            self.iterator = iter(self.filename)

        else:
            raise RuntimeError(f'Unknown file type: {self.file_type}')

        self.is_open = True

        return self.iterator

    def _align_lines(self) -> Iterator[str]:
        """Yield SAM header lines and records from an open BAM or CRAM file.

        :yields: SAM lines (with a trailing newline).

        :raises PavInputError: If htslib fails to decode a record (e.g. truncated file or reference mismatch).
        """
        for line in str(self._align_file.header).splitlines():
            if line.strip():
                yield line + '\n'

        try:
            for record in self._align_file:
                yield record.to_string() + '\n'

        except (OSError, ValueError) as e:
            raise PavInputError(
                f'Error reading alignment records ({self.file_type.upper()}): {e}: {self.filename}'
            ) from e

    def close(self) -> None:
        """Close the file (if open)."""
        self._stack.close()
        self._align_file = None

        if self.is_open:
            self.is_open = False
            self.is_closed = True

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Exit context guard."""
        if not self.is_open:
            raise RuntimeError(f'Exit called: File is not open by this context guard: {self.filename}')

        self.close()

    def __iter__(self) -> Iterator[str]:
        """Return SAM line iterator."""
        if self.is_closed:
            raise RuntimeError('Iterator is closed')

        if not self.is_open:
            self.__enter__()

        return self.iterator


class NullWriter(object):
    """A writer object that discards all messages."""

    def write(self, *args, **kwargs):
        """Discard message."""
        pass

    def flush(self):
        """Flush (has no effect)."""
        pass

    def writelines(self, *args, **kwargs):
        """Discard message."""
        pass

    def close(self):
        """Close (has no effect)."""
        pass


class ResourceReader(object):
    """Open a resource for reading within a context guard.

    Handles two resource types (`resource_type` attribute):

        * package: File in a package.
        * filesystem: File on the filesystem.

    In both cases, `anchor` refers to the directory where files are found. If the resource type is "package", then this
    should formatted like a package resource (i.e. "pav3.data.lcmodel.default"). If the resource type is
    "filesystem", then `anchor` is a path string or `pathlib.Path` object pointing to the location of the resource
    (relative to the current working directory if not an absolute path).

    In all cases, `name` is the name of the resource file within `anchor` to be opened.

    :ivar anchor: Directory or package location where the file is found.
    :ivar name: Name of the file within `anchor` to open.
    :ivar resource_type: "package" to locate a package resource, or "filesystem" to search the filesystem.
    :ivar text_mode: If True, open files in text mode, otherwise, open in binary mode.
    """
    anchor: str | Path
    name: str
    resource_type: str
    text_mode: bool

    def __init__(
            self,
            anchor: str | Path,
            name: str,
            resource_type: str = 'package',
            text_mode: bool = True
    ) -> None:
        """Init reader object."""
        self.anchor = anchor
        self.name = str(name)
        self.resource_type = resource_type
        self.text_mode = text_mode

        if self.resource_type == 'package':
            self.anchor = str(self.anchor)

        self.file_handle = None

    def __enter__(self) -> TextIO | BinaryIO:
        """Enter context."""
        if self.file_handle is not None:
            raise RuntimeError(
                f'Enter called: File is already open by this context guard: '
                f'anchor={self.anchor}, name={self.name}'
            )

        if self.resource_type == 'package':
            if self.text_mode:
                self.file_handle = importlib.resources.open_text(self.anchor, self.name)
            else:
                self.file_handle = importlib.resources.open_binary(self.anchor, self.name)

        elif self.resource_type == 'filesystem':
            self.file_handle = open(Path(self.anchor) / self.name, 'r' + ('t' if self.text_mode else 'b'))

        else:
            raise ValueError(f'Unknown resource type: {self.resource_type}')

        return self.file_handle

    def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
    ) -> None:
        """Exit context"""

        self.file_handle.close()
        self.file_handle = None


class TempDirContainer(Mapping[int, Path]):
    """A container for temporary files.

    Implements a context guard for temporary files grouped in a temporary directory.

    Each call to `next()` returns a new temporary file name created within the temporary directory.
    Each temporary file is stored in order, which is returned in order through iteration and
    through `__getitem__()` with integer indices (including slices and iterables of index values).
    """

    def __init__(
            self,
            temp_dir: Optional[str | Path] = None,
            prefix: Optional[str] = None,
            suffix: Optional[str] = None,
            rel_sys: bool = False,
    ) -> None:
        """Create a temporary directory container.

        :param temp_dir: Directory name for temporary files. If None, uses the system temporary directory.
        :param prefix: Directory prefix.
        :param suffix: Directory suffix.
        :param rel_sys: If True, make `dir` relative to the system temporary directory.
        """
        if temp_dir is None:
            temp_dir = Path(tempfile.gettempdir())
        elif rel_sys:
            temp_dir = Path(tempfile.gettempdir()) / Path(temp_dir)
        else:
            temp_dir = Path(temp_dir)

        self.temp_dir = Path(temp_dir)
        self.prefix = str(prefix) if prefix is not None else None
        self.suffix = str(suffix) if suffix is not None else None

        self._files: Optional[list[Path]] = None
        self._dir_path: Optional[Path] = None
        self._depth: int = 0  # Depth of context guard (allows re-entrant behavior)

    @property
    def path(self) -> Path:
        if self._dir_path is None:
            raise RuntimeError('TempDirContainer: Not entered context')

        return self._dir_path

    @property
    def files(self) -> list[Path]:
        if self._files is None:
            raise RuntimeError('TempDirContainer: Not entered context')

        return [file for file in self._files]

    def next(
            self,
            prefix: Optional[str] = None,
            suffix: Optional[str] = None,
    ) -> Path:
        """
        Get a new temporary filename in this temp directory.

        :return: Path for filename.
        """
        if self._dir_path is None:
            raise RuntimeError('TempDirContainer: Not entered context')

        temp_file = tempfile.NamedTemporaryFile(
            dir=self._dir_path, prefix=prefix, suffix=suffix
        )
        temp_file_path = Path(temp_file.name)

        temp_file.close()

        temp_file_path.unlink(missing_ok=True)

        self._files.append(temp_file_path)

        return temp_file_path

    def path_index(self, path: object) -> Optional[int]:
        if self._dir_path is None:
            raise RuntimeError('TempDirContainer: Not entered context')

        if not isinstance(path, Path):
            return None

        path = path.resolve()

        for i in range(len(self._files)):
            if path == self._files[i].resolve():
                return i

        return None

    def clear(
            self,
            n: Optional[int] = None
    ) -> None:
        """Clear temporary files, oldest first.

        Removes temporary files from the oldest to the newest. The temporary directory stays open.

        :param n: Number of files to clear, oldest first. If `None`, clears all files. If n is negative, then remove all
            files except the newest abs(n) files.
        """
        if self._dir_path is None:
            raise RuntimeError('TempDirContainer: Not entered context')

        if n is None:
            n = len(self._files)
        elif n < 0:
            n = len(self._files) + n

            if n <= 0:
                return
        else:
            n = max(n, len(self._files))

        for i in range(n):
            self._files[i].unlink()

        self._files = self._files[n:]

    def __len__(self) -> int:
        if self._dir_path is None:
            raise RuntimeError('TempDirContainer: Not entered context')

        return len(self._files)

    def __iter__(self):
        if self._dir_path is None:
            raise RuntimeError('TempDirContainer: Not entered context')

        return iter([i for i in range(len(self._files))])

    def __getitem__(
            self,
            key: int
    ) -> Path | list[Path]:
        if self._dir_path is None:
            raise RuntimeError('TempDirContainer: Not entered context')

        if isinstance(key, slice):
            return [
                self._files[i] for i in range(*key.indices(len(self)))
            ]

        if isinstance(key, int):
            try:
                return self._files[key]
            except IndexError:
                raise KeyError(f'TempDirContainer: Index out of bounds: {key}')

        try:
            return [
                self._files[i] for i in key
            ]
        except KeyError:
            raise KeyError(f'TempDirContainer: Index out of bounds: {key}')

    def __enter__(self) -> Self:
        if self._dir_path is not None:
            raise RuntimeError(f'TempDirContainer: Entered context twice: Existing directory="{str(self._dir_path)}"')

        if self._depth == 0:
            self.temp_dir.mkdir(parents=True, exist_ok=True)

            self._dir_path = Path(tempfile.mkdtemp(dir=self.temp_dir, prefix=self.prefix, suffix=self.suffix))
            self._files = []

        self._depth += 1

        assert self._dir_path is not None

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._dir_path is None:
            return

        assert self._depth > 0

        if self._depth == 1:

            for temp_file_path in self._files:
                temp_file_path.unlink(missing_ok=True)

            self._files = []

            self._dir_path.rmdir()

            self._files = None
            self._dir_path = None

        self._depth -= 1


class NullContext:
    """A context manager that does nothing. Useful for optional context managers, mainly for optional temporary file
    management."""
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class BGZFWriterIO(IO[bytes]):
    """A BGZFWriter IO compatible wrapper that fixes bugs in the BGZF writer.

    Text is encoded with `encoding` (UTF-8 by default). `Bio.bgzf.BgzfWriter` encodes text as latin-1, which fails on
    characters it cannot encode and writes others in a form UTF-8 readers cannot decode.

    :param filename: Output file.
    :param encoding: Text encoding.
    :param compresslevel: Compression level (0-9, see `Bio.bgzf.BgzfWriter`).
    """
    file_path: Path

    def __init__(
            self,
            filename: str | Path,
            encoding: str = 'utf-8',
            compresslevel: int = 6,
    ) -> None:
        self.file_path = Path(filename)
        self._bgzf_file = None
        self._mode = 'wb'
        self._encoding = encoding
        self._compresslevel = compresslevel

        # Raises an exception if the encoding is unknown
        codecs.lookup(self._encoding)

    def __enter__(self) -> Self:
        if self._bgzf_file is not None:
            raise IOError('Cannot open BGZF File: Already open')

        self._bgzf_file = Bio.bgzf.BgzfWriter(self.file_path, self._mode, compresslevel=self._compresslevel)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if self._bgzf_file is None:
            return

        self._bgzf_file.close()
        self._bgzf_file = None

    def fileno(self) -> int:
        if self._bgzf_file is None:
            raise ValueError('Fileno on a closed BGZF file')

        return self._bgzf_file.fileno()

    def flush(self) -> None:
        if self._bgzf_file is None:
            raise ValueError('Flush on a closed BGZF file')

        self._bgzf_file.flush()

    def isatty(self) -> bool:
        if self._bgzf_file is None:
            raise ValueError('Isatty on a closed BGZF file')

        return self._bgzf_file.isatty()

    def seekable(self) -> bool:
        return False
        # if self._bgzf_file is None:
        #     raise ValueError(f'Seekable on a closed BGZF file')
        #
        # return self._bgzf_file.seekable()

    def tell(self) -> int:
        if self._bgzf_file is None:
            raise ValueError('Tell on a closed BGZF file')

        return self._bgzf_file.tell()

    def write(
            self, s: str | bytes,
    ) -> int:
        if self._bgzf_file is None:
            raise ValueError('Write to a closed BGZF file')

        if isinstance(s, str):
            s = s.encode(self._encoding)

        elif not isinstance(s, bytes):
            raise TypeError('BGZFWriterIO.write() argument must be str or bytes')

        # Bio.bgzf.BgzfWriter.write() returns None, but should not. Write and return the length of the writen bytes.
        self._bgzf_file.write(s)
        return len(s)

    @property
    def closed(self) -> bool:
        return self._bgzf_file is None

    @property
    def mode(self) -> str:
        if self._bgzf_file is None:
            raise ValueError('Mode on a closed BGZF file')

        return self._mode

    @property
    def name(self) -> str:
        return str(self.file_path)

    @property
    def encoding(self) -> str:
        return self._encoding

    def read(self) -> AnyStr:
        raise NotImplementedError('BGZF writer is write-only')

    def readline(self) -> AnyStr:
        raise NotImplementedError('BGZF writer is write-only')

    def readlines(self) -> list[AnyStr]:
        raise NotImplementedError('BGZF writer is write-only')

    def seek(self, offset: int, whence: int = 0) -> int:
        raise NotImplementedError('BGZF writer is not seekable')

    def truncate(self, size: int = None) -> int:
        raise NotImplementedError('BGZF writer is not seekable')

    def writable(self) -> bool:
        return True

    def writelines(self, lines: List[str | bytes]) -> None:
        for line in lines:
            self.write(line)
