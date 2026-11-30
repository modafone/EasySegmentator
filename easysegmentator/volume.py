"""3D reconstruction: stack the per-slice masks of a DICOM series and extract surfaces."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .export import label_image
from .imaging import ImageItem, color_for


@dataclass
class Mesh:
    label: int
    vertices: np.ndarray  # (N, 3) float32, (x, y, z) in mm
    faces: np.ndarray  # (M, 3) int32
    normals: np.ndarray  # (N, 3) float32
    color: tuple[int, int, int]


def slice_spacing(series: list[ImageItem]) -> float:
    """Distance between neighbouring slices [mm]."""
    positions = [s.geometry.position for s in series]
    if len(series) > 1 and all(p is not None for p in positions):
        d = np.abs(np.diff(np.asarray(positions, dtype=np.float64)))
        d = d[d > 1e-6]
        if d.size:
            return float(np.median(d))
    g = series[0].geometry
    for value in (g.spacing_between, g.slice_thickness):
        if value is not None and value > 0:
            return float(value)
    return 1.0


def build_label_volume(series: list[ImageItem], max_inplane: int = 256):
    """Stack the label images of the slices.

    Returns ``(volume (Z, Y, X) uint16, spacing (dz, dy, dx) in mm)``. Slices are sub-sampled
    in-plane so that the surface extraction stays interactive.
    """
    h, w = series[0].height, series[0].width
    step = max(1, int(np.ceil(max(h, w) / max_inplane)))
    volume = np.zeros((len(series), len(range(0, h, step)), len(range(0, w, step))), dtype=np.uint16)
    for k, item in enumerate(series):
        if item.masks:
            volume[k] = label_image(item)[::step, ::step]
    dy, dx = series[0].geometry.pixel_spacing
    return volume, (slice_spacing(series), dy * step, dx * step)


def volume_size(volume: np.ndarray, spacing) -> tuple[float, float, float]:
    """Physical size (x, y, z) in mm."""
    return (volume.shape[2] * spacing[2], volume.shape[1] * spacing[1], volume.shape[0] * spacing[0])


def build_meshes(volume: np.ndarray, spacing, max_objects: int = 256) -> list[Mesh]:
    """One closed surface per object number. Axes are (x, y, z) = (column, row, slice) in mm."""
    from scipy import ndimage
    from skimage.measure import marching_cubes

    meshes: list[Mesh] = []
    for index, sl in enumerate(ndimage.find_objects(volume)):
        if sl is None:
            continue
        if len(meshes) >= max_objects:
            break
        label = index + 1
        sub = np.pad(volume[sl] == label, 1).astype(np.float32)  # padding closes the surface at the borders
        try:
            verts, faces, normals, _ = marching_cubes(sub, level=0.5, spacing=spacing)
        except (RuntimeError, ValueError):
            continue
        offset = np.asarray([(s.start - 1) * sp for s, sp in zip(sl, spacing)], dtype=np.float32)
        verts = verts.astype(np.float32) + offset
        meshes.append(
            Mesh(
                label=label,
                vertices=np.ascontiguousarray(verts[:, ::-1]),  # (z, y, x) -> (x, y, z)
                # skimage's faces wind inwards in (z, y, x); reversing the axis order mirrors the mesh,
                # which makes the same vertex order wind outwards in (x, y, z) (checked by a test)
                faces=np.ascontiguousarray(faces.astype(np.int32)),
                normals=np.ascontiguousarray(normals[:, ::-1].astype(np.float32)),
                color=color_for(label - 1),
            )
        )
    return meshes
