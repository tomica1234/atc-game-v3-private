"""Repair distorted airside concourses in the imported KADO Itami scenery."""

import json
from collections import defaultdict
from itertools import pairwise

import numpy as np
from shapely import constrained_delaunay_triangles, contains_xy, union_all
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient

from terminal_scenery import panel, polygon_parts


def itami_terminal_footprints(path):
    """Use the same terminal and jet bridge survey as the game field."""
    layout = json.loads(path.read_text())
    main, _, south_outer, south, north = map(Polygon, layout["terminal"])
    # The outer north concourse shares a footprint with the main terminal.
    north_outer = main.intersection(box(2450, 550, 2600, 729))
    # Set the infill behind the existing terminal facade and rooftop details.
    core = (
        main.intersection(box(1807, 700, 2488, 813))
        .difference(north_outer)
        .buffer(-0.75, join_style="mitre")
    )
    piers = {
        "kado_01": (
            ("South outer concourse", orient(south_outer), 95),
            ("South airside pier", orient(south), 35),
            ("North airside pier", orient(north), 35),
        ),
        "kado_02": (("North outer concourse", orient(north_outer), 100),),
    }
    bridges = union_all(
        [LineString(points) for points in layout["bridge"] if len(points) > 1]
    )
    return piers, bridges.buffer(4), orient(core)


def trim_itami_pier_mesh(mesh, piers, bridges):
    """Remove the panels skewed sideways across the apron, retaining the attached bridges."""
    xyz, normals, uv0, uv1, indices = mesh
    faces = indices.reshape(-1, 3)
    triangles = xyz[faces]
    centers = triangles.mean(axis=1)
    x, y, z = centers.T
    remove = np.zeros(len(faces), dtype=bool)
    for _, pier, apron_depth in piers:
        left, nose, right, terminal = pier.bounds
        nearby = (
            (x > left - 55)
            & (x < right + 55)
            & (z > nose - apron_depth)
            & (z < terminal)
            & (y > 2)
            & (y < 16)
        )
        if not np.any(nearby):
            continue
        selected = triangles[nearby]
        u, v = x[nearby], z[nearby]
        x_extent = np.ptp(selected[:, :, 0], axis=1)
        z_extent = np.ptp(selected[:, :, 2], axis=1)
        bridge = contains_xy(bridges, u, v) & (x_extent < 15) & (z_extent < 15)
        # Keep the model's doors, equipment and bridge ends near the real slab.
        outline = pier.buffer(2.5)
        outside = ~contains_xy(outline, u, v)
        stretched = (x_extent > 15) | (z_extent > 15)
        overhang = ~contains_xy(outline, selected[:, :, 0], selected[:, :, 2]).all(axis=1)
        remove[nearby] |= (outside | (stretched & overhang)) & ~bridge
    if not np.any(remove):
        return mesh
    used, packed = np.unique(faces[~remove].ravel(), return_inverse=True)
    return xyz[used], normals[used], uv0[used], uv1[used], packed


def add_itami_terminal(scene, textures, piers, core):
    def material(name, color, atlas=None):
        pbr = {
            "baseColorFactor": [*color, 1],
            "metallicFactor": 0,
            "roughnessFactor": 0.85,
        }
        if atlas in textures:
            pbr["baseColorTexture"] = {"index": scene.texture(textures[atlas])}
        return scene.add("materials", {"name": name, "pbrMetallicRoughness": pbr})

    concrete = material("Terminal precast panels", (0.79, 0.77, 0.7), "kado01h.png.png")
    panes = material("Terminal window bays", (0.76, 0.86, 0.95), "kado05h.png.png")
    trim = material("Terminal fascia", (0.72, 0.73, 0.7))
    roof = material("Terminal roof", (0.59, 0.62, 0.62), "kado01h.png.png")
    structures = [("Terminal lower facade", core, 12.6)]
    structures.extend(
        (name, pier, 11.3) for group in piers.values() for name, pier, _ in group
    )
    for name, outline, height in structures:
        left, nose, right, end = outline.bounds
        # Both middle piers have a raised gate hall above the narrow connector.
        step = "airside pier" in name
        divisions = (nose, 639, 646, end) if step else (nose, end)

        def roof_height(z):
            return height - 2.1 * float(np.clip((z - 639) / 7, 0, 1)) if step else height

        batches = defaultdict(list)
        for (x0, z0), (x1, z1) in pairwise(outline.exterior.coords):
            length = np.hypot(x1 - x0, z1 - z0)
            if length < 0.001:
                continue
            bays = max(1, round(length / 5.5))
            cuts = set(np.linspace(0, 1, bays + 1))
            if abs(z1 - z0) > 0.001:
                cuts.update(t for z in divisions[1:-1] if 0.0001 < (t := (z - z0) / (z1 - z0)) < 0.9999)
            normal = np.array((z1 - z0, x0 - x1)) / length
            for a, b in pairwise(sorted(cuts)):
                if (b - a) * length < 0.001:
                    continue
                x, z = x0 + a * (x1 - x0), z0 + a * (z1 - z0)
                xx, zz = x0 + b * (x1 - x0), z0 + b * (z1 - z0)
                y, yy = roof_height(z), roof_height(zz)
                bands = (
                    (concrete, 0, 0, 4.55, 4.55, (0.02, 0.025, 0.41, 0.16)),
                    (panes, 4.55, 4.55, y - 0.8, yy - 0.8, (0.025, 0.014, 0.925, 0.067)),
                    (trim, y - 0.8, yy - 0.8, y, yy, (0, 0, 0, 0)),
                )
                for mid, lo, end_lo, hi, end_hi, (u0, v0, u1, v1) in bands:
                    batches[mid].append(
                        panel(
                            ((x, lo, z), (x, hi, z), (xx, end_hi, zz), (xx, end_lo, zz)),
                            ((u0, v1), (u0, v0), (u1, v0), (u1, v1)),
                        )
                    )
                # The repaired pier walls have shallow mullions between window bays.
                if name != "Terminal lower facade" and (b - a) * length > 1:
                    m = np.array((x, z)) + normal * 0.12
                    n = m + np.array((x1 - x0, z1 - z0)) / length * 0.21
                    batches[trim].append(panel(
                        ((m[0], 4.55, m[1]), (m[0], y - 0.8, m[1]), (n[0], y - 0.8, n[1]), (n[0], 4.55, n[1])),
                        [(0, 0)] * 4,
                    ))
        for start, finish in pairwise(divisions):
            for part in polygon_parts(outline.intersection(box(left, start, right, finish))):
                for triangle in constrained_delaunay_triangles(part).geoms:
                    coords = list(orient(triangle, sign=-1).exterior.coords)[:3]
                    uv = [
                        (0.02 + 0.46 * (x - left) / (right - left), 0.02 + 0.14 * (z - nose) / (end - nose))
                        for x, z in coords
                    ]
                    batches[roof].append(panel([(x, roof_height(z), z) for x, z in coords], uv))
        scene.mesh(name, batches)
