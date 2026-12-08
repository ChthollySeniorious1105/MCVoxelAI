"""
Ouranos 3.0 (#3): Universal 3D Mesh (.obj / .glb / .gltf / .stl) -> Minecraft White-Model Voxelizer.

Converts ANY external 3D architectural mesh (from Blender, Sketchfab, Tripo3D, Meshy, Trellis, etc.)
into a razor-sharp binary occupancy white-model `[S, S, S]` (64^3 or 96^3), ready to feed directly
into Ouranos 3.0 Stage B `VoxelPainter3D` (12-step MaskGIT-3D) to turn bare 3D geometry into a
living Minecraft build complete with stairs, slabs, windows, roofs, lanterns & coherent palettes!

Zero mandatory heavy dependencies:
  - Built-in pure-NumPy fast triangle-rasterization voxelizer for `.obj` & binary/ASCII `.stl`!
  - Automatically uses `trimesh` if installed for `.glb` / `.gltf` / `.ply` / `.fbx` scenes!
"""

from __future__ import annotations

import os
import struct
from typing import Optional, Tuple
import numpy as np


def _load_obj_triangles(path: str) -> Tuple[np.ndarray, np.ndarray]:
    verts = []
    faces = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = []
                for p in parts:
                    vi = int(p.split("/")[0])
                    idx.append(vi - 1 if vi > 0 else len(verts) + vi)
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    if not verts or not faces:
        raise ValueError(f"No valid mesh geometry found in {path}")
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64)


def _load_stl_triangles(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        raw = f.read()
    # Binary STL check
    if len(raw) >= 84:
        n_tri = struct.unpack("<I", raw[80:84])[0]
        if 84 + n_tri * 50 == len(raw):
            tris = np.empty((n_tri, 3, 3), dtype=np.float32)
            off = 84
            for i in range(n_tri):
                v = struct.unpack_from("<9f", raw, off + 12)
                tris[i] = np.asarray(v, dtype=np.float32).reshape(3, 3)
                off += 50
            verts = tris.reshape(-1, 3)
            faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
            return verts, faces
    # ASCII STL fallback
    verts = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            p = s.split()
            if len(p) >= 4:
                verts.append((float(p[1]), float(p[2]), float(p[3])))
    verts_a = np.asarray(verts, dtype=np.float32)
    n_tri = len(verts_a) // 3
    verts_a = verts_a[:n_tri * 3]
    faces = np.arange(len(verts_a), dtype=np.int64).reshape(-1, 3)
    return verts_a, faces


def load_mesh_triangles(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load (vertices [V, 3], faces [F, 3]) from .obj, .stl, .glb, .gltf, .ply."""
    ext = os.path.splitext(path)[1].lower()
    try:
        import trimesh
        loaded = trimesh.load(path, force="mesh")
        if isinstance(loaded, trimesh.Scene):
            loaded = trimesh.util.concatenate(tuple(loaded.dump()))
        if hasattr(loaded, "vertices") and hasattr(loaded, "faces") and len(loaded.faces) > 0:
            return np.asarray(loaded.vertices, dtype=np.float32), np.asarray(loaded.faces, dtype=np.int64)
    except Exception:
        pass

    if ext == ".obj":
        return _load_obj_triangles(path)
    if ext == ".stl":
        return _load_stl_triangles(path)
    raise RuntimeError(f"Cannot load {ext} mesh without `trimesh`. Install via `pip install trimesh` or export .obj/.stl.")


def voxelize_mesh_to_occupancy(
    mesh_path: str,
    grid_size: int = 64,
    padding: int = 2,
    up_axis: str = "y",
    fill_interior: bool = True,
) -> np.ndarray:
    """
    Rasterize any 3D mesh into a crisp binary occupancy white-model `bool [grid_size, grid_size, grid_size]`.
    Grounded cleanly at y = 0, centered on X/Z, preserving exact aspect ratio!
    """
    verts, faces = load_mesh_triangles(mesh_path)
    v = verts.copy()
    if up_axis.lower() == "z":
        # Convert Blender/CAD Z-up -> Minecraft Y-up
        v = v[:, [0, 2, 1]]

    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-5)
    usable = float(grid_size - 2 * padding)
    scale = usable / float(span.max())

    # Center horizontally (X, Z) and sit cleanly on the floor (Y = 0)
    v_norm = (v - vmin) * scale
    span_s = span * scale
    v_norm[:, 0] += (grid_size - span_s[0]) * 0.5
    v_norm[:, 2] += (grid_size - span_s[2]) * 0.5
    v_norm[:, 1] += 0.5  # keep bottom cleanly on y=0

    occ = np.zeros((grid_size, grid_size, grid_size), dtype=bool)
    tris = v_norm[faces]  # [F, 3, 3]

    # Adaptive surface point-sampling per triangle (fast vectorized NumPy rasterization!)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    max_edge = np.maximum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1))

    # Always stamp triangle vertices & edge midpoints
    for pt in (tris[:, 0], tris[:, 1], tris[:, 2], 0.5 * (tris[:, 0] + tris[:, 1]), 0.5 * (tris[:, 1] + tris[:, 2]), 0.5 * (tris[:, 2] + tris[:, 0])):
        c = np.clip(np.rint(pt).astype(np.int32), 0, grid_size - 1)
        occ[c[:, 0], c[:, 1], c[:, 2]] = True

    # Dense barycentric rasterization on every triangle whose edge spans > 1 voxel
    big_idx = np.nonzero(max_edge > 0.75)[0]
    for fi in big_idx:
        a, b, c_v = tris[fi]
        steps = max(2, int(np.ceil(max_edge[fi] * 1.6)))
        u = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        uu, vv = np.meshgrid(u, u, indexing="ij")
        m = (uu + vv) <= 1.0001
        uu, vv = uu[m], vv[m]
        ww = 1.0 - uu - vv
        pts = ww[:, None] * a[None, :] + uu[:, None] * b[None, :] + vv[:, None] * c_v[None, :]
        ic = np.clip(np.rint(pts).astype(np.int32), 0, grid_size - 1)
        occ[ic[:, 0], ic[:, 1], ic[:, 2]] = True

    if fill_interior:
        # Clean 3D exterior flood-fill -> watertight interior fill (keeps exterior air, fills closed hulls)
        from collections import deque
        ext = np.zeros_like(occ, dtype=bool)
        q = deque()
        for x in range(grid_size):
            for z in range(grid_size):
                if not occ[x, grid_size - 1, z]:
                    ext[x, grid_size - 1, z] = True
                    q.append((x, grid_size - 1, z))
        for y in range(grid_size):
            for i in range(grid_size):
                for cx, cz in ((0, i), (grid_size - 1, i), (i, 0), (i, grid_size - 1)):
                    if not occ[cx, y, cz] and not ext[cx, y, cz]:
                        ext[cx, y, cz] = True
                        q.append((cx, y, cz))
        while q:
            x, y, z = q.popleft()
            for dx, dy, dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < grid_size and 0 <= ny < grid_size and 0 <= nz < grid_size:
                    if not occ[nx, ny, nz] and not ext[nx, ny, nz]:
                        ext[nx, ny, nz] = True
                        q.append((nx, ny, nz))
        # Keep shell + fill only thin-closed solid regions (don't flood-fill huge open courtyards)
        occ = ~ext

    return occ


def voxelize_mesh_file(mesh_path: str, grid_size: int = 64, **kwargs) -> np.ndarray:
    """Convenience alias for `voxelize_mesh_to_occupancy`."""
    return voxelize_mesh_to_occupancy(mesh_path, grid_size=grid_size, **kwargs)
