"""Read RELION particle STAR files and export subsets of their original rows.

The snapshot owns the input bytes. Two offsets per particle let a large review
discard decoded tokens after use and keep all unselected tables byte-for-byte.
"""
from array import array
from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
from numbers import Integral
from pathlib import Path
import re


_REQUIRED = ('rlnMicrographName', 'rlnCoordinateX', 'rlnCoordinateY')
# A quoted STAR value ends at a matching quote followed by whitespace or EOL.
# Paths are literal, including backslashes and '#' inside a quoted filename.
_TOKEN = re.compile(rb"""'(.*?)'(?=\s|$)|"(.*?)"(?=\s|$)|(\S+)""")


def _tokens(line):
    for match in _TOKEN.finditer(line):
        bare = match[3]
        if bare and bare.startswith(b'#'):
            break
        if bare and bare.startswith((b"'", b'"')):
            raise ValueError('Unterminated quoted STAR value.')
        yield match


def _values(row):
    if row.isascii() and b"'" not in row and b'"' not in row and b'#' not in row:
        return tuple(row.decode('ascii').split())
    # Preserve non-ASCII whitespace in filenames by splitting before decoding.
    return tuple(token[token.lastindex].decode('utf-8')
                 for line in row.splitlines() for token in _tokens(line))


class _Loop:
    def __init__(self, block):
        self.block = block
        self.columns = []
        self.starts = array('Q')
        self.ends = array('Q')
        self.pending = 0

    def add(self, line, offset):
        width = len(self.columns)
        if not width:
            raise ValueError('Missing STAR loop labels.')
        # RELION normally writes one record per physical line. Include its
        # indentation, trailing comment and original newline in the span.
        simple = b"'" not in line and b'"' not in line and b'#' not in line
        tokens = line.split() if simple else list(_tokens(line))
        if not self.pending and len(tokens) == width:
            self.starts.append(offset)
            self.ends.append(offset + len(line))
            return
        # Also handle wrapped records and multiple records on the same line.
        for token in _tokens(line) if simple else tokens:
            if not self.pending:
                self.starts.append(offset + token.start())
            self.pending += 1
            if self.pending == width:
                self.ends.append(offset + token.end())
                self.pending = 0

    def finish(self):
        if self.pending:
            raise ValueError(f'Truncated STAR row in data_{self.block}, expected '
                             f'{len(self.columns)} columns, got {self.pending}.')
        if not self.columns:
            raise ValueError(f'Missing STAR labels in data_{self.block}.')

    def rows(self, data):
        for start, end in zip(self.starts, self.ends):
            values = _values(data[start:end])
            # A malformed control separator can split differently after
            # decoding. Never let a column zip silently shift coordinates.
            if len(values) != len(self.columns):
                raise ValueError(f'Unexpected STAR row width in data_{self.block} at byte {start}.')
            yield values


def _loops(data):
    block = loop = None
    stream = BytesIO(data)
    if data.startswith(b'\xef\xbb\xbf'):
        stream.seek(3)
    for line in stream:
        if line.startswith(b';'):
            raise ValueError('Multiline semicolon STAR values are unsupported.')
        body = line.lstrip()
        if not body or body.startswith(b'#'):
            continue
        first = body.split(None, 1)[0].lower()
        if first.startswith(b'data_') or first in (b'loop_', b'stop_'):
            if len(list(_tokens(line))) != 1:
                raise ValueError('Unexpected values on STAR control line.')
            if loop is not None:
                loop.finish()
                yield loop
                loop = None
            if first.startswith(b'data_'):
                block = first[5:].decode('utf-8')
            elif first == b'loop_':
                if block is None:
                    raise ValueError('Missing STAR data block.')
                loop = _Loop(block)
            continue
        if block is None:
            raise ValueError('Missing STAR data block.')
        if first.startswith(b'_'):
            labels = _values(line)
            if loop is not None and loop.starts:
                loop.finish()
                yield loop
                loop = None
            if loop is None:
                if len(labels) != 2:
                    raise ValueError('Expected a STAR scalar value or a loop_ header.')
                continue  # Preserve other blocks' scalars verbatim.
            for label in labels:
                if not label.startswith('_') or len(label) < 2 or label[1:] in loop.columns:
                    raise ValueError('Missing or duplicate STAR loop label.')
                loop.columns.append(label[1:])
        elif loop is not None:
            loop.add(line, stream.tell() - len(line))
        else:
            raise ValueError('Expected a STAR loop or labelled value.')
    if loop is not None:
        loop.finish()
        yield loop


class ParticleStar:
    def __init__(self, data, particles, optics):
        self._data = data
        self._particles = particles
        self.columns = tuple(particles.columns)
        self.optics = optics
        self.digest = sha256(data).hexdigest()
        self.verify_selection = None

    def __len__(self):
        return len(self._particles.starts)

    def particles(self):
        """Yield tuples of strings in source order, without retaining a cell cache."""
        return self._particles.rows(self._data)

    def subset(self, ids):
        """Return a STAR snapshot containing the selected zero-based source rows."""
        if isinstance(ids, (str, bytes, bytearray, Mapping)):
            raise ValueError('Expected a list of particle row indices.')
        try:
            ids = iter(ids)
        except TypeError:
            raise ValueError('Expected a list of particle row indices.') from None
        keep = bytearray(len(self))
        for i in ids:
            if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(self):
                raise ValueError('Invalid particle row index.')
            if keep[i]:
                raise ValueError('Duplicate particle row index.')
            keep[i] = 1
        if not any(keep):
            raise ValueError('Select at least one particle for STAR export.')
        result = self._data
        if not all(keep):
            view, out, previous = memoryview(self._data), BytesIO(), 0
            for selected, start, end in zip(keep, self._particles.starts, self._particles.ends):
                if not selected:
                    out.write(view[previous:start])
                    previous = end
            out.write(view[previous:])
            result = out.getvalue()
        # The input STAR is a byte snapshot, but its image paths are live.
        # Revalidate after collecting the rows, including select-all exports.
        if self.verify_selection is not None:
            self.verify_selection(keep)
        return result


def read_star(path):
    """Index one RELION particle loop and the optional optics table."""
    data = Path(path).expanduser().read_bytes()
    if b'\0' in data:
        raise ValueError('Expected a text STAR file.')
    particles = optics = None
    for loop in _loops(data):
        if loop.block == 'optics':
            if optics is not None:
                raise ValueError('Ambiguous STAR file with multiple optics loops.')
            optics = [dict(zip(loop.columns, values)) for values in loop.rows(data)]
            if not optics:
                raise ValueError('Empty STAR optics loop.')
        elif all(name in loop.columns for name in _REQUIRED):
            if particles is not None:
                raise ValueError('Ambiguous STAR file with multiple particle loops.')
            particles = loop
    if particles is None:
        raise ValueError('Expected a particle STAR loop with ' +
                         ', '.join('_' + key for key in _REQUIRED) + '.')
    if not particles.starts:
        raise ValueError('Empty STAR particle loop.')
    return ParticleStar(data, particles, optics or [])
