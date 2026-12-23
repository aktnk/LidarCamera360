import json

import av
import cv2
import numpy as np
import pytest

from raven_app.color_lut import LutRenderer, frame_to_bgr, load_color_lut
from raven_app.video import extract_insv_frames, has_cached_frame_extraction


def write_cube(path, size=2, transform=lambda r, g, b: (r, g, b), header=None, rows=None):
    lines = list(header if header is not None else ['TITLE "test"', f'LUT_3D_SIZE {size}', ''])
    if rows is None:
        grid = np.linspace(0.0, 1.0, size)
        for b in grid:  # .cube order: red varies fastest
            for g in grid:
                for r in grid:
                    lines.append('%.6f %.6f %.6f' % transform(r, g, b))
    else:
        lines.extend(rows)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def invert(r, g, b):
    return 1.0 - r, 1.0 - g, 1.0 - b


def make_video(path, width=128, height=64, frames=10, colour=(30, 90, 200)):
    with av.open(str(path), 'w', format='mp4') as out:
        stream = out.add_stream('h264', rate=10)
        stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
        image = np.zeros((height, width, 3), np.uint8)
        image[:] = colour  # BGR
        for _ in range(frames):
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format='bgr24')):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def first_frame(path):
    with av.open(str(path)) as container:
        return next(container.decode(container.streams.video[0]))


def test_load_identifies_lut_by_content(tmp_path):
    a = load_color_lut(write_cube(tmp_path / 'a.cube', size=3))
    b = load_color_lut(write_cube(tmp_path / 'b.cube', size=3, transform=invert))
    assert a.size == 3 and len(a.sha256) == 64
    assert a.sha256 != b.sha256
    assert a.manifest()['file'] == 'a.cube'


def test_load_accepts_resolve_header_and_crlf(tmp_path):
    path = tmp_path / 'resolve.cube'
    write_cube(path, size=2, header=['# DaVinci Resolve Cube (3D LUT).', '', 'LUT_3D_SIZE\t2',
                                     'DOMAIN_MIN 0 0 0', 'DOMAIN_MAX 1 1 1', ''])
    path.write_bytes(path.read_bytes().replace(b'\n', b'\r\n'))
    assert load_color_lut(path).size == 2


@pytest.mark.parametrize('name, header, rows, message', [
    ('short.cube', ['LUT_3D_SIZE 2'], ['0 0 0'] * 7, 'needs 8 entries'),
    ('nosize.cube', [], ['0 0 0'] * 8, 'no LUT_3D_SIZE'),
    ('oned.cube', ['LUT_1D_SIZE 2'], ['0 0 0', '1 1 1'], '1D LUT'),
    ('pair.cube', ['LUT_3D_SIZE 2'], ['0 0'] * 8, 'needs 3 values'),
    ('text.cube', ['LUT_3D_SIZE 2'], ['a b c'] * 8, 'unexpected line'),
])
def test_load_rejects_malformed_luts(tmp_path, name, header, rows, message):
    with pytest.raises(ValueError, match=message):
        load_color_lut(write_cube(tmp_path / name, header=header, rows=rows))


def test_load_rejects_missing_and_non_cube_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_color_lut(tmp_path / 'missing.cube')
    other = tmp_path / 'lut.txt'
    other.write_text('LUT_3D_SIZE 2\n', encoding='utf-8')
    with pytest.raises(ValueError, match='.cube'):
        load_color_lut(other)


def test_identity_lut_keeps_colours_and_inverting_lut_inverts(tmp_path):
    video = tmp_path / 'clip.mp4'
    make_video(video)
    frame = first_frame(video)
    plain = frame_to_bgr(frame).astype(int)
    identity = LutRenderer(load_color_lut(write_cube(tmp_path / 'id.cube', size=17))).to_bgr(frame).astype(int)
    inverted = LutRenderer(load_color_lut(write_cube(tmp_path / 'inv.cube', size=17, transform=invert))).to_bgr(frame)
    assert np.abs(identity - plain).mean() < 2.0
    assert np.abs((255 - inverted.astype(int)) - plain).mean() < 3.0


def test_renderer_handles_paths_with_drive_letters_and_spaces(tmp_path):
    folder = tmp_path / "a folder; with, odd = names [x] 'q'"
    folder.mkdir()
    video = tmp_path / 'clip.mp4'
    make_video(video)
    lut = load_color_lut(write_cube(folder / 'inv lut.cube', size=5, transform=invert))
    assert lut.path.is_absolute()
    out = LutRenderer(lut).to_bgr(first_frame(video))
    assert out.shape == (64, 128, 3)


def test_extraction_applies_lut_and_tracks_it_in_the_cache(tmp_path):
    video = tmp_path / 'pano.mp4'
    make_video(video, colour=(30, 90, 200))
    lut = write_cube(tmp_path / 'inv.cube', size=17, transform=invert)
    plain_dir, lut_dir = tmp_path / 'plain', tmp_path / 'lut'

    assert extract_insv_frames(video, plain_dir, fps=2.0)
    assert extract_insv_frames(video, lut_dir, fps=2.0, color_lut=lut)

    manifest = json.loads((lut_dir / 'images' / 'frames.json').read_text(encoding='utf-8'))
    assert manifest['color_lut']['sha256'] == load_color_lut(lut).sha256
    assert manifest['signature']['color_lut_sha256'] == load_color_lut(lut).sha256
    assert 'color_lut' not in json.loads((plain_dir / 'images' / 'frames.json').read_text(encoding='utf-8'))

    name = sorted(manifest['timestamps'])[0]
    plain = cv2.imread(str(plain_dir / 'images' / name)).astype(int)
    graded = cv2.imread(str(lut_dir / 'images' / name)).astype(int)
    assert np.abs((255 - graded) - plain).mean() < 4.0

    # The cache knows which LUT made the frames: none, another LUT or the same one.
    assert has_cached_frame_extraction(video, lut_dir, fps=2.0, color_lut=lut)
    assert not has_cached_frame_extraction(video, lut_dir, fps=2.0)
    other = write_cube(tmp_path / 'id.cube', size=17)
    assert not has_cached_frame_extraction(video, lut_dir, fps=2.0, color_lut=other)
    assert has_cached_frame_extraction(video, plain_dir, fps=2.0)
    assert not has_cached_frame_extraction(video, plain_dir, fps=2.0, color_lut=lut)


def test_extraction_rejects_a_bad_lut_before_decoding(tmp_path):
    video = tmp_path / 'pano.mp4'
    make_video(video)
    bad = write_cube(tmp_path / 'bad.cube', header=['LUT_3D_SIZE 2'], rows=['0 0 0'])
    with pytest.raises(ValueError, match='needs 8 entries'):
        extract_insv_frames(video, tmp_path / 'out', fps=2.0, color_lut=bad)
    assert not (tmp_path / 'out' / 'images').exists()
