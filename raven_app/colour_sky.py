"""Sky pixels of the photos that colour the cloud.

A LiDAR return is never sky, but the cloud of a pole, a wire or a roof edge is wider than the object, so its outer
points fall on the sky behind it. The masks written here mark those pixels, and the colourizer gives such a point the
colour of the object next to them.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from raven_app import openmvs_dense as od

# Mask values besides 255 = use and 0 = excluded; below 128, so that other readers exclude them as well.
SKY, LEAVES = 64, 96  # sky; the same, or a leaf too pale from it, in foliage
# How far from the object, in metres at the point's distance and in pixels, its colour is still taken. Any leaf of
# the same tree will do.
REACH = {SKY: (0.25, 40), LEAVES: (1.0, 80)}
GRID = 8              # the sky's local colour is computed on a copy this many times smaller
SPOT_PX = 21          # bright spots narrower than this are sky seen through leaves
THIN_PX = 7           # objects narrower than this are mixed with the sky all over
PALE, BLUISH = 80, 130  # leaves, and leaves with a blue cast, that differ less from the sky are mixed with it
SPACING = 0.12        # metres between the LiDAR points that are compared with the photos
MIN_OPEN_SKY = 50     # pixels of the coarse photo
WALL, WALL_EDGE = 15, 3  # cells: what is wider than WALL is no pole or wire; its border may still show sky
CLEARANCE = 5         # LiDAR-free cells around open sky; small, to find it between branches too
TOLERANCE = 18        # largest difference to the local sky's colour, per channel


def reach_px(focal, distances, values=SKY):
    """Same rule as in colorize_consensus.comp. ``values``: SKY or LEAVES, one or one per distance."""
    leaves = np.asarray(values) == LEAVES
    metres, limit = (np.where(leaves, REACH[LEAVES][i], REACH[SKY][i]) for i in (0, 1))
    return np.clip(metres * focal / np.maximum(distances, 1e-3), 2, limit)


def _square(size):
    return np.ones((size, size), np.uint8)


def _local_sky(small, sure, radius):
    """(is there sky, its darkest colour, its brightest) within ``radius`` pixels of every pixel of the small copy.

    One colour is not enough: white clouds stand in a blue sky."""
    import cv2
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    lowest = cv2.erode(np.where(sure[..., None], small, 255).astype(np.uint8), disc)
    highest = cv2.dilate(np.where(sure[..., None], small, 0).astype(np.uint8), disc)
    return cv2.dilate(sure.astype(np.uint8), disc), cv2.blur(lowest, (5, 5)), cv2.blur(highest, (5, 5))


def mark_sky(image, seed, leaves=None, walls=None):
    """0, SKY or LEAVES for every pixel (h,w) of a BGR photo.

    ``seed`` is a coarse sky mask of any size, ``leaves`` one of the foliage, ``walls`` one of what is never sky.

    A pixel is sky when it is near the seed and its colour is in the range of the sky around it. Pixels at the border
    that mix object and sky are marked too, unless nothing purer is next to them, as in the middle of a wire. Among
    leaves, so are small spots as bright as the sky, and pale pixels."""
    import cv2
    h, w = image.shape[:2]
    small_size = max(1, w // GRID), max(1, h // GRID)
    small = cv2.resize(image, small_size, interpolation=cv2.INTER_AREA)
    even = cv2.subtract(cv2.dilate(small, _square(3)), cv2.erode(small, _square(3))).max(axis=2) < TOLERANCE
    sure = (cv2.resize(seed.astype(np.uint8), small_size, interpolation=cv2.INTER_NEAREST) > 0) & even
    near, lowest, highest = _local_sky(small, sure, 12)
    leafy = np.zeros_like(near)
    if leaves is not None and leaves.any():
        around, wide_lowest, wide_highest = _local_sky(small, sure, 40)
        lowest = np.where(near[..., None] > 0, lowest, wide_lowest)
        highest = np.where(near[..., None] > 0, highest, wide_highest)
        leafy = cv2.resize(leaves.astype(np.uint8), small_size, interpolation=cv2.INTER_NEAREST) & around
    result = np.zeros((h, w), np.uint8)
    if not (near | leafy).any():
        return result
    near, leafy = (cv2.resize(part, (w, h), interpolation=cv2.INTER_NEAREST) for part in (near, leafy))
    x, y, bw, bh = cv2.boundingRect(near | leafy)
    box = np.s_[y:y + bh, x:x + bw]
    near, leafy = near[box] > 0, leafy[box]
    lowest, highest = (cv2.resize(part, (w, h), interpolation=cv2.INTER_LINEAR)[box] for part in (lowest, highest))
    photo = cv2.GaussianBlur(image[box], (3, 3), 0)
    blue, green, red = cv2.split(cv2.max(cv2.subtract(lowest, photo), cv2.subtract(photo, highest)))
    contrast = cv2.max(cv2.max(blue, green), red)
    sky = contrast < TOLERANCE
    # a gap in the clouds: as bright in blue, but less red
    sky |= (blue < TOLERANCE) & (cv2.subtract(photo[..., 0], photo[..., 2])
                                 > cv2.add(cv2.subtract(lowest[..., 0], lowest[..., 2]), 8))
    # sharpening draws a line brighter than the sky along dark objects
    darkest = cv2.min(cv2.min(photo[..., 0], photo[..., 1]), photo[..., 2])
    brightest = cv2.max(cv2.max(highest[..., 0], highest[..., 1]), highest[..., 2])
    sky |= (cv2.dilate(sky.astype(np.uint8), _square(7)) > 0) & (darkest > brightest)
    sky &= near
    contrast[sky] = 0
    beside = cv2.dilate(sky.astype(np.uint8), _square(5)) > 0
    sky |= beside & (contrast < 0.7 * cv2.dilate(contrast, _square(5)))
    if leafy.any():
        x, y, bw, bh = cv2.boundingRect(leafy)
        part = np.s_[y:y + bh, x:x + bw]
        sky[part] |= _between_leaves(photo[part], lowest[part], contrast[part]) & (leafy[part] > 0)
    result[box] = np.where(sky, np.where(leafy > 0, LEAVES, SKY), 0)
    if walls is not None:
        result[cv2.resize(walls.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = 0
    return result


def _sky_behind(photo, leaves, others, sky):
    """Pixels of the coarse photo that show sky through a tree: bright, and as blue as neither leaves nor wood are.

    ``others`` are cells that may show sky too, as around bare twigs. A pole is grey like clouds, so that only a plainly
    blue sky counts there."""
    if not others.any():
        return others
    brightness = photo.max(axis=2)
    usual = np.median(brightness[sky]) if sky.sum() >= MIN_OPEN_SKY else np.percentile(brightness[others], 90)
    return (brightness > 0.6 * usual) & ((leaves & _bluish(photo, 0)) | (others & _bluish(photo, -40)))


def _bluish(photo, margin):
    """At least as blue as red, but for ``margin``, and as green. Overcast sky is grey, sunlit walls are not."""
    blue, green, red = (photo[..., i].astype(np.int16) for i in range(3))
    return (red - blue <= margin) & (green - blue <= max(margin, 0))


def _between_leaves(photo, lowest, contrast):
    """Sky seen through leaves, and leaves too pale from it to show their own colour."""
    import cv2
    darker = cv2.split(cv2.subtract(lowest, photo))
    bright = (cv2.max(cv2.max(darker[0], darker[1]), darker[2]) < TOLERANCE).astype(np.uint8)
    spots = (bright > 0) & (cv2.morphologyEx(bright, cv2.MORPH_OPEN, _square(SPOT_PX)) == 0)
    contrast = np.where(spots, 0, contrast).astype(np.uint8)
    thin = cv2.morphologyEx((contrast >= TOLERANCE).astype(np.uint8), cv2.MORPH_OPEN, _square(THIN_PX)) == 0
    cast = cv2.subtract(photo[..., 0], photo[..., 2])
    # twigs before a blue sky are dark blue: no wood or leaf is, not even in the shade
    bluish = ((cast > 8) & (contrast < BLUISH)) | (cast > np.maximum(0.4 * photo[..., 0], 12))
    return spots | ((contrast < PALE) & _bluish(photo, 12)) | bluish | (
        thin & (contrast < 0.7 * cv2.dilate(contrast, _square(15))))


def find_leaves_and_walls(surface, neighbours=16, voters=64):
    """Which points of a thinned cloud lie in foliage, and which on a flat surface.

    Foliage is scattered in all directions, unlike walls, edges and wires. Most of the ``voters`` around a point must
    agree, which leaves out the corners of balconies."""
    from scipy.spatial import cKDTree
    if len(surface) < voters:
        return np.zeros((2, len(surface)), bool)
    distance, index = cKDTree(surface).query(surface, k=voters, workers=-1)
    near = surface[index[:, :neighbours]]
    near = near - near.mean(1, keepdims=True)
    spread = np.linalg.eigvalsh(np.einsum('nki,nkj->nij', near, near) / neighbours)
    scattered = (spread[:, 0] > 0.08 * spread.sum(1)) & (distance[:, neighbours - 1] < 1.0)
    flat = (spread[:, 0] < 0.03 * spread.sum(1)) & (spread[:, 1] > 0.2 * spread.sum(1))
    leaves = scattered[index].mean(1) > 0.6
    return leaves, flat & ~leaves


class SkyMarker:
    """Keep masks (255 use, SKY, LEAVES, 0 excluded) of fisheye photos.

    Views are (path, R_cw, centre, 12 lens parameters)."""

    def __init__(self, points, images_dir, masks_dir=None):
        step = max(1, len(points) // 1_200_000)
        some = np.asarray(points[::step], np.float64)
        self.surface = some[od._voxel_thin(some, SPACING)] if len(some) else some
        self.leaves, self.walls = find_leaves_and_walls(self.surface)
        self.rays = od.equidistant_rays(od.SKY_SIZE)
        self.images_dir, self.masks_dir = images_dir, masks_dir
        self._lenses = {}

    def _lens(self, params, width, height):
        key = (tuple(map(float, params)), width, height)
        if key not in self._lenses:
            model = 'THIN_PRISM_FISHEYE'
            mx, my, _ = od.build_remap(model, width, height, list(key[0]), od.SKY_SIZE, od.equidistant_rays)
            valid = (mx >= 0) & (my >= 0) & (mx <= width - 1) & (my <= height - 1) & (self.rays[1] <= od.FISHEYE_FOV / 2)
            spec = {'kind': 'fisheye', 'width': od.SKY_SIZE, 'height': od.SKY_SIZE}
            self._lenses[key] = mx, my, valid, od.build_inverse_sky_remap(model, width, height, list(key[0]), spec)
        return self._lenses[key]

    def _seed(self, image, R_cw, center, params):
        """Coarse masks of the sky, of the leaves above the horizon and of walls, or None without sky."""
        import cv2
        height, width = image.shape[:2]
        mx, my, valid, inverse = self._lens(params, width, height)
        support = od.sky_lidar_support(R_cw, center, self.surface, *self.rays, valid_mask=valid,
                                       clearance=CLEARANCE, spacing=SPACING, minimum=0)
        if support is None or inverse is None:
            return None
        scale = min(1.0, 960 / width)
        copy = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        sx, sy = copy.shape[1] / width, copy.shape[0] / height
        photo = cv2.remap(copy, ((mx + 0.5) * sx - 0.5).astype(np.float32), ((my + 0.5) * sy - 0.5).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        _, up, far, *_ = support
        sky = np.zeros(valid.shape, bool)
        if far.sum() >= MIN_OPEN_SKY:
            sky = od.sky_mask(photo, R_cw, center, self.surface, *self.rays, valid_mask=valid,
                              lidar_support=support) & valid
        leaves, walls = self._front(R_cw, center)
        leaves &= valid & (up > 0.02)
        open_to_sky = valid & (up > 0.1) & ~walls
        sky |= _sky_behind(photo, leaves & open_to_sky, open_to_sky, sky)
        if not sky.any():
            return None
        ix, iy, inside, _, _ = inverse
        return [(cv2.remap(part.astype(np.uint8), ix, iy, cv2.INTER_NEAREST, borderValue=0) > 0) & inside
                for part in (sky, leaves, walls)]

    def _front(self, R_cw, center):
        """Cells of the coarse photo whose nearest LiDAR point lies in foliage, and those inside a wide flat surface."""
        import cv2
        leaves, solid = np.zeros((2, od.SKY_SIZE, od.SKY_SIZE), np.uint8)
        points = np.einsum('ij,kj->ki', R_cw, self.surface - center)
        pixels, angle = od.equidistant_project(points, od.SKY_SIZE)
        cells = np.rint(pixels).astype(np.int64)
        seen = np.flatnonzero((angle < od.FISHEYE_FOV / 2) & (cells >= 0).all(1) & (cells < od.SKY_SIZE).all(1))
        depth = np.linalg.norm(points[seen], axis=1).astype(np.float32)
        column, row = cells[seen].T
        nearest = np.full(leaves.shape, 1e6, np.float32)
        np.minimum.at(nearest, (row, column), depth)
        nearest = cv2.erode(nearest, _square(3))
        front = depth < nearest[row, column] + 1.0
        for part, chosen in ((leaves, self.leaves[seen]), (solid, self.walls[seen])):
            part[row[front & chosen], column[front & chosen]] = 1
        leaves = cv2.morphologyEx(leaves, cv2.MORPH_CLOSE, _square(5))
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, _square(5))
        solid = cv2.erode(cv2.morphologyEx(solid, cv2.MORPH_OPEN, _square(WALL)), _square(2 * WALL_EDGE + 1))
        return leaves > 0, solid > 0

    def any_sky(self, views):
        """Does open sky lie in any view, judged by the LiDAR points alone? Indoors, there is nothing to mark."""
        import cv2
        sizes = {}
        for path, R_cw, center, params in (view[:4] for view in views):
            if len(params) != 12 or params[11] < -997.0 or not len(self.surface):
                continue
            size = sizes.get(tuple(params))
            if size is None:
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                size = sizes[tuple(params)] = image.shape[1::-1]
            valid = self._lens(params, *size)[2]
            if od.sky_lidar_support(np.asarray(R_cw), np.asarray(center), self.surface, *self.rays,
                                    valid_mask=valid, clearance=CLEARANCE, spacing=SPACING) is not None:
                return True
        return False

    def mask(self, path, R_cw, center, params, image=None):
        """The keep mask of one photo with its sky marked."""
        import cv2

        from raven_app.person_masks import load_keep_mask
        if image is None:
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        keep = (load_keep_mask(path, self.images_dir, self.masks_dir) if self.masks_dir is not None
                else np.full(image.shape[:2], 255, np.uint8))
        if keep.shape != image.shape[:2]:
            raise ValueError(f'Person mask dimensions do not match {path}')
        if len(params) != 12 or params[11] < -997.0 or not len(self.surface):
            return keep
        found = self._seed(image, np.asarray(R_cw), np.asarray(center), params)
        if found is not None:
            marked = mark_sky(image, *found)
            keep = np.where((marked > 0) & (keep == 255), marked, keep)
        return keep

    def write(self, views, folder, threads=8):
        """Write the masks of all views under ``folder``, named like the person masks."""
        import cv2

        from raven_app.person_masks import mask_path

        def one(view):
            target = mask_path(view[0], self.images_dir, folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode('.png', self.mask(*view[:4]), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(str(target))

        for view in views[:1]:
            one(view)                 # fills the lens cache before the threads start
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(one, views[1:]))
        return Path(folder)
