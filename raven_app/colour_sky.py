"""Sky pixels of the photos that colour the cloud.

A LiDAR return is never sky, but the cloud of a pole, a wire or a roof edge is wider than the object, so its outer
points fall on the sky behind it. The masks written here mark those pixels, and the colourizer gives such a point the
colour of the object next to them.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from raven_app import openmvs_dense as od

SKY = 64              # mask value: 255 = use, 0 = excluded; below 128, so that other readers exclude it as well
REACH_M = 0.25        # how far from the object, at the point's distance, its colour is still taken
MAX_REACH_PX = 40
GRID = 8              # the sky's local colour is computed on a copy this many times smaller
TOLERANCE = 18        # largest difference to the local sky's colour, per channel


def reach_px(focal, distances):
    """Same rule as in colorize_consensus.comp."""
    return np.clip(REACH_M * focal / np.maximum(distances, 1e-3), 2, MAX_REACH_PX)


def mark_sky(image, seed):
    """Sky pixels (h,w) of a BGR photo. ``seed`` is a coarse sky mask of any size.

    A pixel is sky when it is near the seed and has the colour of the sky around it. Pixels at the border that mix
    object and sky are marked too, unless nothing purer is next to them, as in the middle of a wire."""
    import cv2
    h, w = image.shape[:2]
    small_size = max(1, w // GRID), max(1, h // GRID)
    small = cv2.resize(image, small_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    sure = cv2.erode(cv2.resize(seed.astype(np.uint8), small_size, interpolation=cv2.INTER_NEAREST),
                     np.ones((3, 3), np.uint8)).astype(np.float32)
    weight = cv2.GaussianBlur(sure, (0, 0), 6)
    local = cv2.GaussianBlur(small * sure[..., None], (0, 0), 6) / np.maximum(weight, 1e-6)[..., None]
    near = cv2.resize((weight > 0.02).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if not near.any():
        return np.zeros((h, w), bool)
    x, y, bw, bh = cv2.boundingRect(near)
    box = np.s_[y:y + bh, x:x + bw]
    local = cv2.resize(np.clip(local, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)[box]
    photo = cv2.GaussianBlur(image[box], (3, 3), 0)
    blue, green, red = cv2.split(cv2.absdiff(photo, local))
    contrast = cv2.max(cv2.max(blue, green), red)
    sky = contrast < TOLERANCE
    # a gap in the clouds: as bright in blue, but less red
    sky |= (blue < TOLERANCE) & (cv2.subtract(photo[..., 0], photo[..., 2])
                                 > cv2.add(cv2.subtract(local[..., 0], local[..., 2]), 8))
    sky &= near[box] > 0
    # sharpening draws a line brighter than the sky along dark objects
    darkest = cv2.min(cv2.min(photo[..., 0], photo[..., 1]), photo[..., 2])
    brightest = cv2.max(cv2.max(local[..., 0], local[..., 1]), local[..., 2])
    sky |= (cv2.dilate(sky.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (darkest > brightest)
    beside = cv2.dilate(sky.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    purest = cv2.dilate(np.where(sky, 0, contrast).astype(np.uint8), np.ones((5, 5), np.uint8))
    result = np.zeros((h, w), bool)
    result[box] = sky | (beside & (contrast < 0.7 * purest))
    return result


class SkyMarker:
    """Keep masks (255 use, SKY, 0 excluded) of fisheye photos. Views are (path, R_cw, centre, 12 lens parameters)."""

    def __init__(self, points, images_dir, masks_dir=None):
        step = max(1, len(points) // 1_200_000)
        some = np.asarray(points[::step], np.float64)
        self.surface = some[od._voxel_thin(some, 0.12)] if len(some) else some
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
        import cv2
        height, width = image.shape[:2]
        mx, my, valid, inverse = self._lens(params, width, height)
        support = od.sky_lidar_support(R_cw, center, self.surface, *self.rays, valid_mask=valid)
        if support is None or inverse is None:
            return None
        scale = min(1.0, 960 / width)
        copy = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        sx, sy = copy.shape[1] / width, copy.shape[0] / height
        photo = cv2.remap(copy, ((mx + 0.5) * sx - 0.5).astype(np.float32), ((my + 0.5) * sy - 0.5).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sky = od.sky_mask(photo, R_cw, center, self.surface, *self.rays, valid_mask=valid, lidar_support=support) & valid
        if not sky.any():
            return None
        ix, iy, inside, _, _ = inverse
        return (cv2.remap(sky.astype(np.uint8), ix, iy, cv2.INTER_NEAREST, borderValue=0) > 0) & inside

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
                                    valid_mask=valid) is not None:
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
        seed = self._seed(image, np.asarray(R_cw), np.asarray(center), params)
        if seed is not None:
            keep[mark_sky(image, seed) & (keep == 255)] = SKY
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
