"""3D view: surfaces of the stacked masks of a series of images."""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .imaging import ImageItem
from .volume import build_label_volume, build_meshes, stack_spacing, volume_size

NO_STACK_TEXT = "The 3D view needs two or more images of the same size"


class View3D(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.info = QtWidgets.QLabel(NO_STACK_TEXT)
        self.info.setWordWrap(True)
        self.info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view = None
        self._gl = None
        try:
            import pyqtgraph.opengl as gl

            self._gl = gl
            self.view = gl.GLViewWidget()
            self.view.setBackgroundColor((24, 24, 28))
            layout.addWidget(self.view, 1)
        except Exception as exc:  # OpenGL is not available on this machine
            self.info.setText(f"The 3D view could not be initialised (OpenGL is not available)\n{type(exc).__name__}: {exc}")
        layout.addWidget(self.info)
        self._mesh_items: list = []
        self._frame_item = None
        self._slice_item = None
        self._stack_key: tuple = ()
        self._size = (1.0, 1.0, 1.0)
        self._dz = 1.0
        self.mesh_count = 0

    # ------------------------------------------------------------------ helpers
    def _remove(self, item) -> None:
        if item is not None and self.view is not None:
            try:
                self.view.removeItem(item)
            except ValueError:
                pass

    def _clear(self) -> None:
        for item in self._mesh_items:
            self._remove(item)
        self._mesh_items = []
        self._remove(self._frame_item)
        self._remove(self._slice_item)
        self._frame_item = self._slice_item = None
        self.mesh_count = 0

    def _lines(self, points: np.ndarray, color, width: float, mode: str):
        return self._gl.GLLinePlotItem(pos=points.astype(np.float32), color=color, width=width, mode=mode, antialias=True)

    # --------------------------------------------------------------------- data
    def set_stack(
        self, stack: list[ImageItem], current: ImageItem | None, merge: bool = False, image_gap: float = 1.0
    ) -> None:
        """Rebuild the surfaces from the masks of ``stack`` (images of one size, in stacking order).

        ``merge`` shows all objects as one surface (useful when object numbers differ between images).
        ``image_gap`` is the distance between images [pixel] for stacks without size information.
        """
        self._clear()
        (dz, _dy, _dx), unit = stack_spacing(stack, image_gap) if stack else ((1.0, 1.0, 1.0), "")
        key = (tuple(s.uid for s in stack), dz)
        changed = key != self._stack_key  # other images or another scale: the old view point is useless
        self._stack_key = key
        if len(stack) < 2:
            self.info.setText(NO_STACK_TEXT)
            return
        volume, spacing = build_label_volume(stack, image_gap)
        if merge:
            volume = (volume > 0).astype(np.uint16)
        self._size = volume_size(volume, spacing)
        self._dz = spacing[0]
        meshes = build_meshes(volume, spacing)
        self.mesh_count = len(meshes)
        segmented = sum(1 for s in stack if s.masks)
        self.info.setText(
            f"Masks on {segmented} of {len(stack)} images  |  {len(meshes)} object(s)  |  "
            f"image spacing {dz:.2f} {unit}".rstrip() + ("" if meshes else "  |  run a segmentation to see the result")
        )
        if self.view is None:
            return
        gl = self._gl
        sx, sy, sz = self._size
        corners = np.array([[x, y, z] for z in (0, sz) for y in (0, sy) for x in (0, sx)], dtype=np.float32)
        edges = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        self._frame_item = self._lines(corners[np.array(edges).reshape(-1)], (0.55, 0.55, 0.6, 1.0), 1.0, "lines")
        self.view.addItem(self._frame_item)
        for mesh in meshes:
            data = _MeshData(mesh.vertices, mesh.faces, mesh.normals)
            color = tuple(c / 255.0 for c in mesh.color) + (1.0,)
            item = gl.GLMeshItem(meshdata=data, smooth=True, shader=_surface_shader(), color=color, glOptions="opaque")
            self.view.addItem(item)
            self._mesh_items.append(item)
        if changed:
            self.reset_camera()
        self.set_current(stack, current)

    def set_current(self, stack: list[ImageItem], current: ImageItem | None) -> None:
        """Show the position of the currently displayed image."""
        self._remove(self._slice_item)
        self._slice_item = None
        if self.view is None or current is None or current not in stack or len(stack) < 2:
            return
        sx, sy, _ = self._size
        z = stack.index(current) * self._dz
        rect = np.array([[0, 0, z], [sx, 0, z], [sx, sy, z], [0, sy, z], [0, 0, z]], dtype=np.float32)
        self._slice_item = self._lines(rect, (1.0, 0.85, 0.2, 1.0), 2.0, "line_strip")
        self.view.addItem(self._slice_item)

    def reset_camera(self) -> None:
        if self.view is None:
            return
        import pyqtgraph as pg

        sx, sy, sz = self._size
        self.view.setCameraPosition(
            pos=pg.Vector(sx / 2, sy / 2, sz / 2), distance=1.35 * max(sx, sy, sz), elevation=22, azimuth=-60
        )


def _make_mesh_data_class():
    from pyqtgraph.opengl import MeshData

    class MeshDataWithNormals(MeshData):
        """MeshData with precomputed vertex normals (pyqtgraph computes them in a slow Python loop)."""

        def __init__(self, vertices, faces, normals):
            super().__init__(vertexes=vertices, faces=faces)
            self._precomputed = normals

        def vertexNormals(self, indexed=None):
            return self._precomputed if indexed is None else self._precomputed[self.faces()]

    return MeshDataWithNormals


def _MeshData(vertices, faces, normals):
    global _mesh_cls
    if _mesh_cls is None:
        _mesh_cls = _make_mesh_data_class()
    return _mesh_cls(vertices, faces, normals)


_mesh_cls = None
_shader = None


def _surface_shader():
    """pyqtgraph's "shaded" shader lights one side only, which leaves most of a closed surface nearly black.

    This is the same program with two-sided lighting and more ambient light. Falls back to "shaded".
    """
    global _shader
    if _shader is None:
        try:
            from pyqtgraph.opengl import shaders

            _shader = shaders.ShaderProgram("easysegmentator_surface", [
                shaders.VertexShader("""
                    uniform mat4 u_mvp;
                    uniform mat3 u_normal;
                    attribute vec4 a_position;
                    attribute vec3 a_normal;
                    attribute vec4 a_color;
                    varying vec4 v_color;
                    varying vec3 v_normal;
                    void main() {
                        v_normal = normalize(u_normal * a_normal);
                        v_color = a_color;
                        gl_Position = u_mvp * a_position;
                    }
                """),
                shaders.FragmentShader("""
                    #ifdef GL_ES
                    precision mediump float;
                    #endif
                    varying vec4 v_color;
                    varying vec3 v_normal;
                    void main() {
                        float p = abs(dot(normalize(v_normal), normalize(vec3(0.35, 0.45, 1.0))));
                        gl_FragColor = vec4(v_color.rgb * (0.35 + 0.65 * p), v_color.a);
                    }
                """),
            ])
        except Exception:
            _shader = "shaded"
    return _shader
