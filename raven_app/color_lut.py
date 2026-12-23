"""3D colour LUTs (.cube) applied to decoded video frames before they become 8-bit JPEGs.

Log footage (DJI D-Log M, Insta360 I-Log, ...) is flat until its maker's LUT turns it into
Rec.709. The LUT goes on the decoded frame, at the source bit depth, through FFmpeg's
``lut3d`` filter: applying it to the 8-bit JPEGs afterwards would stretch a flat 8-bit
image and band the gradients.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

MAX_CUBE_BYTES = 64 * 1024 * 1024
MAX_LUT_3D_SIZE = 256


@dataclass(frozen=True)
class ColorLut:
    path: Path
    sha256: str
    size: int

    def manifest(self):
        return {'file': self.path.name, 'sha256': self.sha256, 'size': self.size,
                'interpolation': 'tetrahedral'}


def load_color_lut(path) -> ColorLut:
    """Check that ``path`` is a readable 3D .cube LUT and identify it by content."""
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != '.cube':
        raise ValueError(f'Colour LUT must be a .cube file: {path.name}')
    if not path.is_file():
        raise FileNotFoundError(f'Colour LUT not found: {path}')
    if path.stat().st_size > MAX_CUBE_BYTES:
        raise ValueError(f'Colour LUT is larger than {MAX_CUBE_BYTES // (1024 * 1024)} MB: {path.name}')
    raw = path.read_bytes()
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError(f'Colour LUT is not a text .cube file: {path.name}') from exc
    size, rows = None, 0
    for number, line in enumerate(text.splitlines(), 1):
        fields = line.split('#', 1)[0].split()
        if not fields:
            continue
        key = fields[0].upper()
        if key == 'LUT_1D_SIZE':
            raise ValueError(f'{path.name} is a 1D LUT; a 3D LUT (LUT_3D_SIZE) is needed')
        if key == 'LUT_3D_SIZE':
            try:
                size = int(fields[1])
            except (IndexError, ValueError) as exc:
                raise ValueError(f'{path.name}:{number}: invalid LUT_3D_SIZE') from exc
            if not 2 <= size <= MAX_LUT_3D_SIZE:
                raise ValueError(f'{path.name}: LUT_3D_SIZE {size} is outside 2..{MAX_LUT_3D_SIZE}')
            continue
        if key in ('TITLE', 'DOMAIN_MIN', 'DOMAIN_MAX', 'LUT_3D_INPUT_RANGE'):
            continue
        try:
            values = [float(v) for v in fields]
        except ValueError as exc:
            raise ValueError(f'{path.name}:{number}: unexpected line {line.strip()[:40]!r}') from exc
        if len(values) != 3:
            raise ValueError(f'{path.name}:{number}: a LUT entry needs 3 values')
        rows += 1
    if size is None:
        raise ValueError(f'{path.name} has no LUT_3D_SIZE')
    if rows != size ** 3:
        raise ValueError(f'{path.name}: LUT_3D_SIZE {size} needs {size ** 3} entries, found {rows}')
    return ColorLut(path=path, sha256=hashlib.sha256(raw).hexdigest(), size=size)


class LutRenderer:
    """Turn decoded frames into BGR arrays through ``lut3d``, one filter graph per thread and frame layout."""

    def __init__(self, lut: ColorLut):
        self.lut = lut
        self._local = threading.local()

    def _graph(self, frame):
        import av
        graphs = self._local.__dict__.setdefault('graphs', {})
        time_base = frame.time_base
        key = (frame.width, frame.height, frame.format.name, str(time_base))
        graph = graphs.get(key)
        if graph is None:
            graph = av.filter.Graph()
            source = graph.add_buffer(width=frame.width, height=frame.height, format=frame.format.name,
                                      time_base=time_base if time_base is not None else Fraction(1, 1000))
            # Keyword options reach FFmpeg unparsed, so a Windows drive letter needs no escaping.
            lut = graph.add('lut3d', file=str(self.lut.path), interp='tetrahedral')
            convert = graph.add('format', pix_fmts='bgr24')
            sink = graph.add('buffersink')
            source.link_to(lut)
            lut.link_to(convert)
            convert.link_to(sink)
            graph.configure()
            graphs[key] = graph
        return graph

    def to_bgr(self, frame):
        graph = self._graph(frame)
        graph.push(frame)
        return graph.pull().to_ndarray()


def frame_to_bgr(frame, renderer: LutRenderer | None = None):
    """A decoded frame as an 8-bit BGR array, through the LUT when one is given."""
    if renderer is None:
        return frame.to_ndarray(format='bgr24')
    return renderer.to_bgr(frame)
