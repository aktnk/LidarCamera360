"""Points that spread beyond an object take its colour, not that of the sky behind it."""
import cv2
import numpy as np
import pytest

from raven_app import openmvs_dense as od
from raven_app import vulkan_engine
from raven_app.colour_sky import (
    LEAVES,
    SKY,
    SkyMarker,
    _sky_behind,
    find_leaves_and_walls,
    mark_sky,
    reach_px,
)
from scripts import pipeline_auto_calibrator_and_colorizer as pipeline

SIZE = 1200
FOCAL = SIZE / od.FISHEYE_FOV
PARAMS = [FOCAL, FOCAL, SIZE / 2, SIZE / 2] + [0.0] * 8
LEVEL = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])       # looks along +y, z up
WALL, SKY_BGR, GROUND = (60, 80, 120), (225, 205, 190), (90, 95, 100)
TOP = 3.0


@pytest.fixture
def street(tmp_path):
    """A 3 m high wall under the sky, and its cloud: rows above the edge as the scanner smears them."""
    rays = od.equidistant_rays(SIZE)[0] @ LEVEL
    height = rays[:, 2] * 5 / np.maximum(rays[:, 1], 1e-6)
    photo = np.full((SIZE * SIZE, 3), SKY_BGR, np.uint8)
    photo[(height < TOP) & (rays[:, 1] > 0.02)] = WALL
    photo[rays[:, 2] < 0] = GROUND
    path = tmp_path / 'fotos_\u5199\u771f' / 'cam0' / 'a.png'
    path.parent.mkdir(parents=True)
    cv2.imencode('.png', photo.reshape(SIZE, SIZE, 3))[1].tofile(str(path))

    def rows(z):
        x, z = (a.ravel() for a in np.meshgrid(np.arange(-8, 8, 0.04), z))
        return np.column_stack([x, np.full(x.size, 5.0), z])
    parts = {'wall': rows(np.arange(0.3, 2.9, 0.04)), 'smeared': rows([3.06, 3.12]), 'far off': rows([3.8])}
    names = np.concatenate([[k] * len(p) for k, p in parts.items()])
    return path, np.concatenate(list(parts.values())), names


def check(colours, names):
    for name in ('wall', 'smeared'):
        assert (np.abs(colours[names == name].astype(int) - WALL[::-1]).max(1) <= 3).mean() > 0.98, name
    assert (colours[names == 'far off'] == 180).all()


def test_the_sky_next_to_the_wall_is_marked(street):
    path, points, _ = street
    marker = SkyMarker(points, path.parents[1])
    view = path, LEVEL, np.zeros(3), PARAMS
    assert marker.any_sky([view])
    mask = marker.mask(*view)
    assert set(np.unique(mask)) == {SKY, 255}
    photo = cv2.imdecode(np.fromfile(path, np.uint8), 1)
    middle = np.s_[SIZE // 4:SIZE // 2 - 20, SIZE // 2 - 150:SIZE // 2 + 150]
    is_sky = (photo[middle] == SKY_BGR).all(-1)
    assert is_sky.any() and (~is_sky).any()
    assert (mask[middle][is_sky] == SKY).mean() > 0.99 and (mask[middle][~is_sky] == 255).mean() > 0.98


def test_people_stay_excluded_and_other_lenses_are_left_alone(street, tmp_path):
    path, points, _ = street
    people = np.full((SIZE, SIZE), 255, np.uint8)
    people[:, :SIZE // 2] = 0
    target = tmp_path / 'masks' / 'cam0' / 'a.png.png'
    target.parent.mkdir(parents=True)
    cv2.imwrite(str(target), people)
    marker = SkyMarker(points, path.parents[1], tmp_path / 'masks')
    mask = marker.mask(path, LEVEL, np.zeros(3), PARAMS)
    assert (mask[:, :SIZE // 2] == 0).all() and (mask == SKY).any()
    pinhole = PARAMS[:11] + [-999.0]
    np.testing.assert_array_equal(marker.mask(path, LEVEL, np.zeros(3), pinhole), people)
    assert not marker.any_sky([(path, LEVEL, np.zeros(3), pinhole)])


def test_no_sky_under_a_ceiling(street):
    path, points, _ = street
    x, y = (a.ravel() for a in np.meshgrid(np.arange(-20, 20, 0.05), np.arange(-20, 20, 0.05)))
    marker = SkyMarker(np.vstack([points, np.column_stack([x, y, np.full(x.size, 2.0)])]), path.parents[1])
    assert not marker.any_sky([(path, LEVEL, np.zeros(3), PARAMS)])


def test_wires_keep_their_core_and_lose_their_blended_and_sharpened_rim():
    photo = np.full((400, 400, 3), SKY_BGR, np.uint8)
    profile = {197: 245, 198: 245, 199: 150, 200: 60, 201: 60, 202: 150, 203: 245, 204: 245}
    for column, value in profile.items():
        photo[:, column] = value
    seed = np.ones((400, 400), bool)
    seed[:, 190:212] = False
    sky = mark_sky(photo, seed)[50:350] == SKY
    assert not sky[:, 200:202].any()
    assert sky[:, [199, 202]].all() and sky[:, [197, 198, 203, 204]].all() and sky[:, 100:190].all()


def test_reach_is_a_length_in_the_scene():
    np.testing.assert_allclose(reach_px(1000, np.array([1.0, 10.0, 1000.0])), [40, 25, 2])
    np.testing.assert_allclose(reach_px(1000, np.array([20.0, 20.0]), np.array([SKY, LEAVES])), [12.5, 50])


def test_pale_leaves_and_the_gaps_between_them_are_marked_only_in_foliage():
    photo = np.full((400, 400, 3), SKY_BGR, np.uint8)
    photo[200:] = (40, 75, 70)                                  # a tree: dark leaves,
    photo[220:380:20, 100:300:20] = 250                         # gaps that sharpening made brighter than the sky
    photo[230:380:20, 100:300:20] = (165, 160, 150)             # and leaves mixed with the sky
    photo = cv2.dilate(photo, np.ones((5, 5), np.uint8))
    seed = np.zeros((400, 400), bool)
    seed[:180] = True
    gaps, pale = np.s_[220:300:20, 100:300:20], np.s_[230:300:20, 100:300:20]
    plain, leafy = mark_sky(photo, seed), mark_sky(photo, seed, ~seed)
    assert not plain[gaps].any() and not plain[pale].any()
    assert (leafy[gaps] == LEAVES).all() and (leafy[pale] == LEAVES).all()
    assert not leafy[225:300:20, 110:300:20].any()


def test_foliage_is_told_from_walls_and_wires():
    rng = np.random.default_rng(0)
    tree = rng.uniform(-1.5, 1.5, (1500, 3)) + [0, 10, 4]
    a, b = (v.ravel() for v in np.meshgrid(np.arange(-5, 5, 0.12), np.arange(0, 5, 0.12)))
    wall = np.column_stack([a, np.full(a.size, 5.0), b]) + rng.normal(0, 0.02, (a.size, 3))
    wire = np.column_stack([np.arange(-20, 20, 0.12), np.full(334, -5.0), np.full(334, 6.0)])[:333]
    leaves, walls = find_leaves_and_walls(np.vstack([tree, wall, wire]))
    assert leaves[:1500].mean() > 0.95 and not leaves[1500:].any()
    assert walls[1500:1500 + a.size].mean() > 0.95 and not walls[:1500].any() and not walls[-300:].any()
    assert not find_leaves_and_walls(tree[:10]).any()


def test_clouds_in_a_blue_sky_are_sky():
    photo = np.full((400, 400, 3), (240, 170, 110), np.uint8)
    photo[100:200, 100:300] = 245                                # a cloud
    photo[300:] = (40, 60, 70)
    seed = np.zeros((400, 400), bool)
    seed[:280] = True
    marked = mark_sky(photo, seed)
    assert (marked[110:190, 110:290] == SKY).all() and (marked[20:80] == SKY).all() and not marked[320:].any()


def test_a_wall_as_pale_as_the_sky_is_kept():
    photo = np.full((400, 400, 3), SKY_BGR, np.uint8)
    seed = np.zeros((400, 400), bool)
    seed[:200] = True
    walls = np.zeros((400, 400), bool)
    walls[240:] = True
    assert (mark_sky(photo, seed)[210:270] == SKY).any()
    assert not mark_sky(photo, seed, walls=walls)[240:].any()


def test_sky_is_found_between_the_branches_of_a_tree():
    photo = np.full((100, 100, 3), (30, 60, 90), np.uint8)
    photo[20:30, 20:30] = (240, 170, 110)                        # blue sky
    photo[20:30, 60:70] = (235, 232, 230)                        # a cloud
    photo[60:70, 20:30] = (120, 200, 230)                        # a sunlit yellow leaf
    everywhere, nothing = np.ones((100, 100), bool), np.zeros((100, 100), bool)
    in_tree = _sky_behind(photo, everywhere, everywhere, nothing)
    assert in_tree[20:30, 20:30].all() and in_tree[20:30, 60:70].all() and in_tree.sum() == 200
    at_pole = _sky_behind(photo, nothing, everywhere, nothing)   # something grey there may be the pole
    assert at_pole[20:30, 20:30].all() and at_pole.sum() == 100


def test_cpu_colours_smeared_points_like_the_wall(street):
    path, points, names = street
    scores, colours = np.zeros((len(points), 3), np.float32), np.full((len(points), 3, 3), 180, np.uint8)
    wall = names == 'wall'
    scores[wall, 0], colours[wall, 0] = 1.0, WALL[::-1]
    pipeline.add_remaining_views(points, None, 0.0, [(path, LEVEL, np.zeros(3), PARAMS, None)], scores, colours,
                                 SkyMarker(points, path.parents[1]))
    check(colours[np.arange(len(points)), scores.argmax(1)], names)


@pytest.mark.skipif(not vulkan_engine.vulkan_status()['ready'], reason='Native Vulkan colorizer unavailable')
def test_gpu_colours_smeared_points_like_the_wall(street, tmp_path):
    path, points, names = street
    colours = pipeline._colorize_views_without_sky(points, [(path, LEVEL, np.zeros(3), PARAMS)], tmp_path,
                                                   SkyMarker(points, path.parents[1]))
    check(colours, names)
    assert not list(tmp_path.glob('sky-*'))
