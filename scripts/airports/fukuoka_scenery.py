"""Exterior finishes and the newer concourses of Fukuoka's international terminal."""

from collections import defaultdict
from io import BytesIO
from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw
from shapely import constrained_delaunay_triangles, union_all
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

from terminal_scenery import game_terminals, panel, polygon_parts


def international_materials(scene):
    # Tile the elevation in bays rather than stretching a single window over a wall.
    facade = Image.new("RGB", (256, 512), "#a1a09b")
    draw = ImageDraw.Draw(facade)
    for row, height in ((99, 33), (176, 57), (280, 66), (387, 66)):
        draw.rectangle((0, row - 5, 255, row + height + 4), fill="#bfc4c3")
        for col, tint in enumerate(("#52646a", "#60747c", "#536870", "#61727a")):
            x = col * 64
            draw.rectangle((x + 4, row, x + 58, row + height), fill=tint)
            draw.rectangle((x + 4, row, x + 58, row + 5), fill="#869395")
    for y in (65, 143, 256, 366, 480):
        draw.line((0, y, 255, y), fill="#858d8d", width=2)
    draw.line((0, 0, 0, 511), fill="#c7c8c2", width=3)

    steel = Image.new("RGB", (128, 32), "#bac0c2")
    draw = ImageDraw.Draw(steel)
    for x, tint in ((0, "#9aa6ac"), (32, "#acb5b9"), (64, "#9da9af"), (96, "#a4afb3")):
        draw.line((x, 0, x, 31), fill=tint, width=3)
        draw.line((x + 3, 0, x + 3, 31), fill="#d2d6d7", width=2)

    def material(name, image, color, metallic, roughness):
        pbr = {
            "baseColorFactor": [*color, 1],
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        }
        if image:
            buf = BytesIO()
            image.save(buf, format="WEBP", lossless=True)
            pbr["baseColorTexture"] = {"index": scene.webp_texture(buf.getvalue())}
        return scene.add("materials", {"name": name, "pbrMetallicRoughness": pbr})

    return {
        "wall": material("International curtain wall", facade, (1, 1, 1), 0.08, 0.56),
        "roof": material("International standing seam roof", steel, (1, 1, 1), 0.14, 0.46),
        "soffit": material("International soffit and mullions", None, (0.26, 0.31, 0.33), 0, 0.7),
        "skylight": material("International roof glazing", None, (0.20, 0.28, 0.32), 0.13, 0.34),
    }


def facade_uv(vertices, normal):
    horizontal = np.array((-normal[2], normal[0]))
    return np.column_stack((vertices[:, [0, 2]] @ horizontal / 7.2, 1 - vertices[:, 1] / 27))


def finish_survey_faces(batches, materials, positions, normals, faces):
    """Assign finishes to the measured faces without remeshing the envelope."""
    for face in faces:
        points = positions[face]
        normal = normals[face].mean(axis=0)
        if normal[1] > 0.42:
            # The original terminal's central roof has a glazed spine.
            skylight = points[:, 0].min() > 1555 and points[:, 0].max() < 1599 and points[:, 1].min() > 18
            material = materials["skylight" if skylight else "roof"]
            uv = points[:, [0, 2]] / (2.4, 12)
        elif normal[1] < -0.42:
            material = materials["soffit"]
            uv = np.zeros((3, 2))
        else:
            material = materials["wall"]
            uv = facade_uv(points, normal)
        batches[material].append((points, normals[face], uv, np.zeros_like(uv), np.arange(3)))


def add_international_extension(scene, materials):
    international, extension, _, _ = game_terminals("fuk")
    link = international.intersection(box(1762, -370, 1767, -275))
    concourse = union_all([link, extension])
    # The landside wing sits behind the airside concourse. Its tapered metal
    # exterior and fold line follow the contractor's references for the rebuild.
    wing = Polygon([(1668, -427), (1759, -427), (1766, -408), (1766, -326), (1668, -325)])

    def airside_height(x, z):
        cross_section = np.clip(1 - abs(z + 310) / 38, 0, 1)
        return 12.3 + 4.0 * np.sin(np.pi * cross_section / 2) + 0.9 * (x - 1762) / 248

    def landside_height(x, z):
        t = (x - 1668) / 98
        return 18.1 + 6.1 * np.sin(np.pi * t * 0.82) + 1.4 * (z + 427) / 102

    def face(batches, finish, points, uv=None):
        batch = panel(points, uv if uv is not None else np.zeros((len(points), 2)))
        batches[materials[finish]].append(batch)

    for name, outline, height in (
        ("International north concourse", concourse, airside_height),
        ("International landside wing", wing, landside_height),
    ):
        batches = defaultdict(list)
        for polygon in polygon_parts(outline):
            polygon = orient(polygon)
            x0, z0, x1, z1 = polygon.bounds
            width = max(1, int(np.ceil((x1 - x0) / 7)))
            depth = max(1, int(np.ceil((z1 - z0) / 6)))
            columns = np.linspace(x0, x1, width + 1)
            rows = np.linspace(z0, z1, depth + 1)
            for left, right in pairwise(columns):
                for bottom, top in pairwise(rows):
                    for cell in polygon_parts(polygon.intersection(box(left, bottom, right, top))):
                        for triangle in constrained_delaunay_triangles(cell).geoms:
                            coords = np.array(orient(triangle, sign=-1).exterior.coords)[:3]
                            face(batches, "roof", [(x, height(x, z), z) for x, z in coords], coords / (2.4, 12))
            # Densify the same roof lines along the walls so their upper edges
            # meet the curved roof without cracks.
            for a, b in pairwise(np.array(polygon.exterior.coords)):
                dx, dz = b - a
                length = np.hypot(dx, dz)
                if length < 0.001:
                    continue
                knots = {0, 1}
                for value, origin, delta in ((columns, a[0], dx), (rows, a[1], dz)):
                    if abs(delta) > 0.001:
                        knots.update(t for t in (value - origin) / delta if 1e-5 < t < 1 - 1e-5)
                normal = (dz / length, 0, -dx / length)
                for start, end in pairwise(sorted(knots)):
                    x, z = a + start * (b - a)
                    xx, zz = a + end * (b - a)
                    y, yy = height(x, z), height(xx, zz)
                    stainless = outline is wing and normal[2] < -0.65
                    if stainless:
                        fold = 13 + 1.4 * ((x - 1700) / 49) ** 2
                        end_fold = 13 + 1.4 * ((xx - 1700) / 49) ** 2
                        heel = 8.5 + 2.6 * max(0, 1 - (x - 1668) / 48) ** 2
                        end_heel = 8.5 + 2.6 * max(0, 1 - (xx - 1668) / 48) ** 2
                        lower = np.array(((x, heel, z), (x, fold, z - 1.55), (xx, end_fold, zz - 1.55), (xx, end_heel, zz)))
                        upper = np.array(((x, fold, z - 1.55), (x, y, z), (xx, yy, zz), (xx, end_fold, zz - 1.55)))
                        for sheet in (lower, upper):
                            face(batches, "roof", sheet, sheet[:, [0, 1]] / (2.4, 12))
                        glazing = np.array(((x, 0, z), (x, heel, z), (xx, end_heel, zz), (xx, 0, zz)))
                    else:
                        glazing = np.array(((x, 0, z), (x, y - 0.8, z), (xx, yy - 0.8, zz), (xx, 0, zz)))
                        cornice = np.array(((x, y - 0.8, z), (x, y, z), (xx, yy, zz), (xx, yy - 0.8, zz)))
                        face(batches, "roof", cornice, cornice[:, [0, 1]] / (2.4, 12))
                    face(batches, "wall", glazing, facade_uv(glazing, normal))
        scene.mesh(name, batches)
