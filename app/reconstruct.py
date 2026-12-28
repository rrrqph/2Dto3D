"""
Rekonstruksi 3D dari mask segmentasi.

dinding  -> poligon -> diekstrusi setinggi dinding
pintu    -> celah di dinding + balok di atas 2.1 m (hanya bagian pintu di garis dinding)
jendela  -> dinding < 0.9 m dan > 2.1 m, kaca di antaranya
lantai   -> outline bangunan setebal 5 cm
Skala    -> lebar bangunan (m) / lebar bangunan (piksel)
"""
import base64
import io

import cv2
import numpy as np
import trimesh
from PIL import Image
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from model_loader import BG, DOOR, FLOOR, WALL, WINDOW

def mask_polygons(binary: np.ndarray, scale: float, min_area_px: float = 6.0, eps: float = 0.8):
    """Binary mask -> shapely (Multi)Polygon in metres. Image y is flipped
    (x, -y) so that the final Y-up rotation keeps the plan un-mirrored."""
    binary = binary.astype(np.uint8)
    if binary.max() == 0:
        return None
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    hierarchy = hierarchy[0]
    polys = []

    def to_xy(c):
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
        return [(x * scale, -y * scale) for x, y in c]

    for i, c in enumerate(contours):
        if hierarchy[i][3] != -1 or cv2.contourArea(c) < min_area_px or len(c) < 3:
            continue
        shell = to_xy(c)
        if len(shell) < 3:
            continue
        holes = []
        child = hierarchy[i][2]
        while child != -1:
            hc = contours[child]
            if cv2.contourArea(hc) >= min_area_px and len(hc) >= 3:
                h = to_xy(hc)
                if len(h) >= 3:
                    holes.append(h)
            child = hierarchy[child][0]
        p = Polygon(shell, holes).buffer(0)
        if not p.is_empty:
            polys.append(p)
    if not polys:
        return None
    return unary_union(polys)


def extrude(geom, z0: float, z1: float):
    """Extrude (Multi)Polygon between heights z0..z1 -> trimesh or None."""
    if geom is None or geom.is_empty or z1 <= z0:
        return None
    parts = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    meshes = []
    for p in parts:
        if p.area <= 1e-6:
            continue
        try:
            m = trimesh.creation.extrude_polygon(p, z1 - z0)
            m.apply_translation([0, 0, z0])
            meshes.append(m)
        except Exception:
            continue
    return trimesh.util.concatenate(meshes) if meshes else None


def build_3d(mask: np.ndarray, wall_height: float, plan_width_m: float, mesh_long_side: int = 640):
    """Clean class mask -> trimesh.Scene (Y-up, metres) with named parts."""
    H, W = mask.shape
    s = min(1.0, mesh_long_side / max(H, W))
    m = cv2.resize(mask, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_NEAREST)

    # Scale: the building's width (non-background bbox) = plan_width_m
    ys, xs = np.nonzero(m != BG)
    if len(xs) == 0:
        raise ValueError("No floor plan detected in the image.")
    building_px = max(1, xs.max() - xs.min() + 1)
    scale = plan_width_m / building_px            # metres per pixel

    sill, head = min(0.9, wall_height * 0.35), min(2.1, wall_height * 0.8)
    door_head = min(2.1, wall_height * 0.8)

    # Doors are labelled with their swing arc. The lintel (beam above the door)
    # should only sit in the wall opening, so keep door pixels that fill a gap
    # in a wall line: close walls+windows along x and y with a door-sized kernel.
    k = max(3, int(round(1.4 / scale)))           # ~1.4 m in pixels
    structure = np.isin(m, (WALL, WINDOW)).astype(np.uint8)
    bridged = (cv2.morphologyEx(structure, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8)) |
               cv2.morphologyEx(structure, cv2.MORPH_CLOSE, np.ones((k, 1), np.uint8)))
    door_in_wall = (m == DOOR) & bridged.astype(bool) & ~structure.astype(bool)

    floor_geom = mask_polygons(cv2.morphologyEx((m != BG).astype(np.uint8), cv2.MORPH_CLOSE,
                                                np.ones((3, 3), np.uint8)), scale, min_area_px=40)
    wall_geom = mask_polygons(m == WALL, scale)
    win_geom = mask_polygons(m == WINDOW, scale)
    door_geom = mask_polygons(door_in_wall, scale, min_area_px=3)

    def join(*meshes):
        meshes = [x for x in meshes if x is not None]
        return trimesh.util.concatenate(meshes) if meshes else None

    glass_geom = win_geom.buffer(-0.02) if win_geom is not None else None
    parts = {
        "floor": extrude(floor_geom, -0.05, 0.0),
        "walls": extrude(wall_geom, 0.0, wall_height),
        "window_frame": join(extrude(win_geom, 0.0, sill), extrude(win_geom, head, wall_height)),
        "glass": extrude(glass_geom, sill, head),
        "door_lintel": extrude(door_geom, door_head, wall_height),
    }

    rot = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)  # Z-up -> Y-up
    scene = trimesh.Scene()
    for name, mesh in parts.items():
        if mesh is None or len(mesh.faces) == 0:
            continue
        mesh.apply_transform(rot)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    if len(scene.geometry) == 0:
        raise ValueError("Could not build a 3D model from this plan.")
    # centre on the origin, floor at y = 0
    b = scene.bounds
    scene.apply_translation([-(b[0][0] + b[1][0]) / 2, 0, -(b[0][2] + b[1][2]) / 2])
    return scene, {"width_m": round(float(b[1][0] - b[0][0]), 2),
                   "depth_m": round(float(b[1][2] - b[0][2]), 2)}


def png_b64(arr_or_img) -> str:
    img = Image.fromarray(arr_or_img) if isinstance(arr_or_img, np.ndarray) else arr_or_img
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


