"""Second occlusion test: grazing surfaces are coloured, points behind a sparse foreground are not."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from raven_app import vulkan_engine
from scripts import pipeline_auto_calibrator_and_colorizer as pipeline

SIZE = 960                                  # as large as the depth grid, so that one pixel is one cell
PARAMS = [300.0, 300.0, 480.0, 480.0] + [0.0] * 8


def rays(u, v):
    """Unit viewing rays through pixels of the equidistant test lens."""
    x, y = (np.asarray(u, float) - 480) / 300, (np.asarray(v, float) - 480) / 300
    theta = np.hypot(x, y)
    k = np.sinc(theta / np.pi)
    return np.stack([x * k, y * k, np.cos(theta)], -1)


def grid_rays(u0, u1, v0, v1):
    u, v = np.meshgrid(np.arange(u0, u1) + 0.5, np.arange(v0, v1) + 0.5)
    return rays(u.ravel(), v.ravel())


def ground():
    """Ground 1.5 m below the camera, 13 to 30 m away: one point in every cell."""
    r = grid_rays(470, 490, 495, 512)
    return r * (1.5 / r[:, 1])[:, None]


def fence():
    """A wall at 10 m behind a fence at 2 m that fills every second column of cells."""
    wall = grid_rays(470, 490, 430, 450) * 10
    bars = grid_rays(470, 490, 430, 450)
    column = np.tile(np.arange(20), 20)
    return wall[column % 2 == 1], bars[column % 2 == 0] * 2


def cells(points):
    pixels = pipeline.project_thin_prism(points, PARAMS)
    u, v = pixels[0], pixels[1]
    return np.floor(v).astype(int) * SIZE + np.floor(u).astype(int)


def inside(points):
    """Points of the ground with ground on every side."""
    row, column = np.divmod(cells(points), SIZE)
    return (row > 495) & (row < 511) & (column > 470) & (column < 489)


def test_grazing_ground_is_visible():
    points = ground()
    distances, flat = np.linalg.norm(points, axis=1), cells(points)
    assert pipeline.visible_depths(distances, flat, SIZE, SIZE).mean() < 0.3
    assert inside(points).sum() > 200
    assert pipeline.visible_on_slope(distances, flat, SIZE, SIZE)[inside(points)].all()


def test_wall_behind_a_fence_stays_hidden():
    wall, bars = fence()
    points = np.concatenate([wall, bars])
    visible = pipeline.visible_on_slope(np.linalg.norm(points, axis=1), cells(points), SIZE, SIZE)
    inner = (cells(wall) % SIZE > 470) & (cells(wall) % SIZE < 489)
    assert inner.any() and not visible[:len(wall)][inner].any()
    assert visible[len(wall):].all()


def test_image_borders_do_not_wrap():
    # The last cell of a row and the first of the next one are not neighbours.
    assert pipeline.visible_on_slope(np.array([5.0, 1.0]), np.array([4, 3]), 4, 3)[0]


def test_outline_of_an_object_stays_hidden():
    # An object at 2 m next to a wall at 10 m: the wall does not recede on the other side.
    assert not pipeline.visible_on_slope(np.array([2.0, 10.0, 10.0]), np.array([4, 5, 6]), 12, 1)[1]
    # The same with nothing on the other side.
    assert not pipeline.visible_on_slope(np.array([2.0, 10.0]), np.array([4, 5]), 12, 1)[1]


def test_fallback_scores_count_only_alone():
    top = np.array([[0.2, 3e-10, 0.0], [2e-10, 4e-10, 0.0], [0.0, 0.0, 0.0]], np.float32)
    np.testing.assert_allclose(pipeline.first_choice_scores(top), [[0.2, 0, 0], [0.2, 0.4, 0], [0, 0, 0]], rtol=1e-5)


def other_time_scene(tmp_path):
    """A wall at 10 m with a gap, scanned around the photo; other points scanned a minute later."""
    image = np.zeros((SIZE, SIZE, 3), np.uint8)
    image[:] = (40, 140, 210)
    path = tmp_path / 'photo.png'
    cv2.imwrite(str(path), image[:, :, ::-1])
    wall = grid_rays(470, 490, 430, 450) * 10
    middle = grid_rays(476, 484, 436, 444)
    empty = grid_rays(600, 608, 436, 444)
    parts = {'own time': wall, 'same surface': middle * 10.01, 'object that came later': middle * 5,
             'behind the wall': middle * 12, 'nothing scanned there': empty * 10}
    times = np.concatenate([np.full(len(p), 0.0 if k == 'own time' else 60.0) for k, p in parts.items()])
    names = np.concatenate([[k] * len(p) for k, p in parts.items()])
    return path, np.concatenate(list(parts.values())), times, names


def check_other_time(colours, names):
    grey = (colours == 180).all(1)
    for name in ('own time', 'same surface'):
        np.testing.assert_allclose(colours[names == name], np.tile([40, 140, 210], ((names == name).sum(), 1)), atol=1)
    for name in ('object that came later', 'behind the wall', 'nothing scanned there'):
        assert grey[names == name].all(), name


@pytest.mark.parametrize('photo_views', [None, {}])
def test_cpu_uses_photos_of_another_time_only_where_the_surface_was(tmp_path, photo_views):
    path, points, times, names = other_time_scene(tmp_path)
    scores, colours = np.zeros((len(points), 3), np.float32), np.full((len(points), 3, 3), 180, np.uint8)
    own = names == 'own time'
    scores[own, 0], colours[own, 0] = 1.0, (40, 140, 210)
    no_sky = SimpleNamespace(images_dir=tmp_path, mask=lambda *_: np.full((SIZE, SIZE), 255, np.uint8))
    pipeline.add_remaining_views(points, times, 6.0, [(path, np.eye(3), np.zeros(3), PARAMS, 0.0)],
                                 scores, colours, no_sky, photo_views=photo_views)
    assert (scores[own] == [1, 0, 0]).all()             # what had a colour is not touched
    check_other_time(colours[np.arange(len(points)), scores.argmax(1)], names)


@pytest.mark.skipif(not vulkan_engine.vulkan_status()['ready'], reason='Native Vulkan colorizer unavailable')
def test_gpu_uses_photos_of_another_time_only_where_the_surface_was(tmp_path):
    path, points, times, names = other_time_scene(tmp_path)
    colours = vulkan_engine.colorize_views(points, [(path, np.eye(3), np.zeros(3), PARAMS)], tmp_path,
                                           point_times=times, view_times=[0.0], time_window=6.0)
    check_other_time(colours, names)


@pytest.mark.skipif(not vulkan_engine.vulkan_status()['ready'], reason='Native Vulkan colorizer unavailable')
def test_gpu_colours_the_ground_and_not_the_wall_behind_the_fence(tmp_path):
    image = np.zeros((SIZE, SIZE, 3), np.uint8)
    image[:] = (40, 140, 210)
    path = tmp_path / 'photo.png'
    cv2.imwrite(str(path), image[:, :, ::-1])
    wall, bars = fence()
    points = np.concatenate([ground(), wall, bars])
    colours = vulkan_engine.colorize_views(points, [(path, np.eye(3), np.zeros(3), PARAMS)], tmp_path)
    assert colours is not None
    grey = (colours == 180).all(1)
    n = len(ground())
    clear = np.flatnonzero(inside(ground()))
    assert not grey[clear].any()
    np.testing.assert_allclose(colours[clear], np.tile([40, 140, 210], (len(clear), 1)), atol=1)
    inner = (cells(wall) % SIZE > 470) & (cells(wall) % SIZE < 489)
    assert grey[n:n + len(wall)][inner].all()
    assert not grey[n + len(wall):].any()
