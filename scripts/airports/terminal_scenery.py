"""Add surveyed terminal geometry to the private MSFS scenery exports."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from shapely import contains_xy, make_valid, union_all
from shapely.geometry import Polygon


def panel(points, uv):
    vertices = np.array(points, dtype=np.float32)
    normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
    normals = np.tile(normal / np.linalg.norm(normal), (len(points), 1))
    uv = np.array(uv, dtype=np.float32)
    faces = np.array((0, 1, 2, 0, 2, 3) if len(points) == 4 else (0, 1, 2))
    return vertices, normals, uv, np.zeros_like(uv), faces


def surveyed_buildings(code):
    directory = Path(__file__).with_name("terminal-footprints")
    data = json.loads((directory / f"{code}.json").read_text())
    return [
        (
            entry["name"],
            union_all([Polygon(rings[0], rings[1:]) for rings in entry["polygons"]]),
            entry.get("height"),
        )
        for entry in data
    ]


def game_terminals(airport):
    directory = Path(__file__).resolve().parents[2] / "public" / airport
    data = json.loads((directory / "airport.json").read_text())
    return [make_valid(Polygon(points)) for points in data["terminal"]]


def naha_terminal_outline():
    return union_all([footprint for _, footprint, _ in surveyed_buildings("roah")])


def native_facade_outlines(code):
    if code == "rjff":
        return {"FF-DT": game_terminals("fuk")[2].boundary.buffer(6)}
    if code == "roah":
        return {"h044_terminal": naha_terminal_outline().boundary.buffer(7)}
    return {}


def close_facade_feet(batches, outline, materials):
    """Continue the imported wall surfaces to grade at open exterior edges."""
    edge_counts = Counter()
    exposed = defaultdict(list)
    for material, chunks in batches.items():
        if material is None or materials[material].get("alphaMode") == "BLEND":
            continue
        for xyz, normals, uv0, _, packed in chunks:
            faces = packed.reshape(-1, 3)
            bounds = xyz[faces]
            near_ground = bounds[:, :, 1].min(axis=1) < 4.8
            # Welding the split vertices accommodates seams between material batches.
            coordinates = np.round(xyz * 40).astype(np.int32)
            for i in np.flatnonzero(near_ground):
                corners = faces[i]
                triangle = bounds[i]
                for side in range(3):
                    first, second, third = side, (side + 1) % 3, (side + 2) % 3
                    a, b, c = triangle[[first, second, third]]
                    delta = b - a
                    height = (a[1] + b[1]) * 0.5
                    length = np.hypot(delta[0], delta[2])
                    if not (0.35 < height < 4.8 and abs(delta[1]) < 0.16 and length > 0.45):
                        continue
                    ia, ib = corners[[first, second]]
                    key = tuple(sorted((tuple(coordinates[ia]), tuple(coordinates[ib]))))
                    edge_counts[key] += 1
                    if c[1] < height + 0.3 or abs(normals[[ia, ib], 1]).max() > 0.35:
                        continue
                    midpoint = (a + b) * 0.5
                    if contains_xy(outline, midpoint[0], midpoint[2]):
                        exposed[material].append((key, a, b, uv0[ia], uv0[ib]))
    for material, edges in exposed.items():
        for key, a, b, uv_a, uv_b in edges:
            if edge_counts[key] == 1:
                floor_a = (a[0], 0, a[2])
                floor_b = (b[0], 0, b[2])
                batches[material].append(panel((b, a, floor_a, floor_b), (uv_b, uv_a, uv_a, uv_b)))


def trim_naha_apron_mesh(mesh, outline):
    """Remove stretched terminal panels spanning the apron outside the gate piers."""
    xyz, normals, uv0, uv1, indices = mesh
    faces = indices.reshape(-1, 3)
    triangles = xyz[faces]
    x, y, z = triangles.mean(axis=1).T
    spread = np.ptp(triangles, axis=1)
    remove = (
        (x < 1720)
        & (y > 2)
        & (y < 17)
        & (z > -2380)
        & (z < -1490)
        & ((spread[:, 0] > 18) | (spread[:, 2] > 18))
        & ~contains_xy(outline, x, z)
    )
    if not np.any(remove):
        return mesh
    used, packed = np.unique(faces[~remove].ravel(), return_inverse=True)
    return xyz[used], normals[used], uv0[used], uv1[used], packed


def polygon_parts(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygon_parts(part)
