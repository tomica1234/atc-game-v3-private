"""Architectural parts for the airport GLBs, modeled in world coordinates."""

from dataclasses import dataclass
from itertools import pairwise
from math import ceil, cos, hypot, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely import constrained_delaunay_triangles, contains_xy
from shapely.geometry import LineString, Point, box
from shapely.geometry.polygon import orient

from airport_mesh import Mesh


def polygons(shape):
    if shape.geom_type == "Polygon" and shape.area > 0.01:
        yield orient(shape)
    elif hasattr(shape, "geoms"):
        for part in shape.geoms:
            yield from polygons(part)


def roof_texture():
    """Original standing seams, transverse joints and weathering at repeat scale."""
    texture = Image.new("RGB", (256, 128), (227, 230, 232))
    draw = ImageDraw.Draw(texture)
    for i, x in enumerate(range(0, 256, 32)):
        shade = [229, 220, 231, 224, 225, 222, 230, 226][i]
        draw.rectangle((x, 0, x + 31, 127), (shade, shade + 2, shade + 4))
        draw.line((x, 0, x, 127), (164, 171, 178), 2)
        draw.line((x + 2, 0, x + 2, 127), (246, 248, 249))
        joint = 43 if i % 2 else 102
        draw.line((x + 2, joint, x + 31, joint), (194, 201, 207))
    return texture


def make_materials(scene, palette):
    plaster, trim, dark_glass, glass, roof = palette
    mat = scene.material
    return {
        "wall": mat("Wall panels", plaster),
        "trim": mat("Satin aluminum frame", trim, 0.44, 0.26),
        "concrete": mat("Exposed base and concrete slabs", "92928a"),
        "soffit": mat("Recessed soffit", "535b61"),
        "post": mat("Painted steel", "cfd6d8", 0.52, 0.14),
        "glass": mat("Blue curtain glazing", glass, 0.26, 0.18),
        "shade": mat("Recessed tinted glazing", dark_glass, 0.34, 0.16),
        "opaque": mat("Spandrel and louvers", "57646a", 0.59),
        "roof": mat("Standing seam roof", roof, 0.5, 0.18, roof_texture()),
        "skylight": mat("Roof glazing", "425c68", 0.3, 0.19),
        "solar": mat("Photovoltaic cells", "263c59", 0.43, 0.14),
        "yellow": mat("Airside equipment paint", "d1ae54"),
        "road": mat("Open parking deck membrane", "62676a"),
        "pavement": mat("Terminal forecourt concrete", "9a9c97"),
        "asphalt": mat("Forecourt asphalt", "666c70"),
        "paint": mat("White line paint", "dcded4"),
        "wood": mat("Terrace canopy slats", "a68c71"),
        "plant": mat("Terrace planting", "697550"),
        "beacon": mat("Obstruction light", "d32020", light="8c0e05"),
    }


@dataclass(frozen=True)
class Facade:
    bay: float = 4.8
    floor: float = 4.4
    glass: float = 0.7
    base: float = 0.9
    fin: float = 0.28
    fascia: float = 1.15
    overhang: float = 0.8


def edge_bays(a, b, spacing, grid=()):
    dx, dz = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dz)
    if length < 0.035:
        return
    unit = (dx / length, dz / length)
    cuts = list(np.linspace(0, 1, max(1, round(length / spacing)) + 1))
    for coords, start, delta in zip(grid, a, (dx, dz)):
        if abs(delta) > 0.035:
            cuts.extend(t for q in coords if 1e-5 < (t := (q - start) / delta) < 0.99999)
    cuts = sorted(cuts)
    for u, v in pairwise(cuts):
        if (v - u) * length > 1e-4:
            yield (a[0] + u * dx, a[1] + u * dz), (a[0] + v * dx, a[1] + v * dz), unit


def surface(mesh, material, footprint, height, grid=None, scale=(5.6, 9.6)):
    cells = [footprint]
    if grid:
        cells = [footprint.intersection(box(a, c, b, d))
                 for a, b in pairwise(grid[0]) for c, d in pairwise(grid[1])]
    for cell in cells:
        for part in polygons(cell):
            for triangle in constrained_delaunay_triangles(part).geoms:
                xy = list(orient(triangle, sign=-1).exterior.coords)[:3]
                mesh.face(material, [(x, height(x, z), z) for x, z in xy],
                          [(x / scale[0], z / scale[1]) for x, z in xy])


def grid_of(footprint, step):
    x0, z0, x1, z1 = footprint.bounds
    return (np.linspace(x0, x1, max(1, ceil((x1 - x0) / step)) + 1),
            np.linspace(z0, z1, max(1, ceil((z1 - z0) / step)) + 1))


def envelope(mesh, m, outline, height, style=Facade(), ground=0, skyline=()):
    """Make a continuous shell with inset glazing, slab bands and a roof eave."""
    for footprint in polygons(outline):
        roof = footprint.buffer(style.overhang, join_style="mitre", mitre_limit=1.5)
        grid = grid_of(roof, 9.5)
        surface(mesh, m["roof"], roof, height, grid)
        for ring in (roof.exterior, *roof.interiors):
            for a, b in pairwise(ring.coords):
                for x, z, _ in edge_bays(a, b, 9.5, grid):
                    y, yy = height(*x), height(*z)
                    mesh.wall(m["trim"], x, z, y - 0.48, yy - 0.48, y, yy)
        # Reverse the roof normal on the underside of the overhang.
        if style.overhang:
            for part in polygons(roof.difference(footprint)):
                for tri in constrained_delaunay_triangles(part).geoms:
                    mesh.face(m["soffit"], [(x, height(x, z) - 0.48, z) for x, z in list(orient(tri).exterior.coords)[:3]])
        for ring in (footprint.exterior, *footprint.interiors):
            for a, b in pairwise(ring.coords):
                for i, (left, right, tangent) in enumerate(edge_bays(a, b, style.bay)):
                    facade_bay(mesh, m, left, right, tangent, height, ground, style, i)
    for strip in skyline:
        skylights(mesh, m, outline.intersection(strip), height)


def facade_bay(mesh, m, a, b, tangent, height, ground, style, index):
    length = hypot(b[0] - a[0], b[1] - a[1])
    degrees = (tangent[1], -tangent[0])
    y, yy = height(*a) - 0.46, height(*b) - 0.46
    if length < 0.85 or style.glass <= 0:
        mesh.wall(m["wall"], a, b, ground, ground, y, yy)
        return
    top = min(y, yy) - style.fascia
    start = ground + style.base
    mesh.wall(m["concrete"], a, b, ground, ground, start, start)
    count = max(1, round((top - start) / style.floor))
    step = (top - start) / count
    left, right = (a[0] + tangent[0] * 0.14, a[1] + tangent[1] * 0.14), (b[0] - tangent[0] * 0.14, b[1] - tangent[1] * 0.14)

    def inside(p):
        return p[0] - degrees[0] * 0.13, p[1] - degrees[1] * 0.13

    for level in range(count):
        floor = start + level * step
        ledge = floor + step * ((1 - style.glass) * 0.64)
        lintel = ledge + step * style.glass
        mesh.wall(m["wall"], a, b, floor, floor, ledge, ledge)
        mesh.wall(m["wall"], a, b, lintel, lintel, floor + step, floor + step)
        mesh.wall(m["trim"], a, left, ledge, ledge, lintel, lintel)
        mesh.wall(m["trim"], right, b, ledge, ledge, lintel, lintel)
        glazing = m["shade" if (index + level * 3) % 7 in (3, 6) else "glass"]
        mesh.wall(glazing, inside(left), inside(right), ledge, ledge, lintel, lintel)
        cx, cz = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        mesh.box(m["post"], cx, cz, 0.11, 0.24, ledge, lintel - ledge, tangent)
        mesh.box(m["trim"], cx, cz, length - 0.24, 0.24, lintel - 0.13, 0.15, tangent)
    mesh.wall(m["trim"], a, b, top, top, y, yy)
    cx, cz = a[0] + tangent[0] * 0.09, a[1] + tangent[1] * 0.09
    mesh.box(m["post"], cx, cz, 0.17, style.fin, start, top - start, tangent)


def skylights(mesh, m, outline, height):
    for part in polygons(outline):
        grid = grid_of(part, 4.5)
        surface(mesh, m["skylight"], part, lambda x, z: height(x, z) + 0.55, grid)
        for a, b in pairwise(part.exterior.coords):
            for left, right, _ in edge_bays(a, b, 4.5, grid):
                y, yy = height(*left), height(*right)
                mesh.wall(m["post"], left, right, y, yy, y + 0.55, yy + 0.55)
        x0, z0, x1, z1 = part.bounds
        cross_x = x1 - x0 >= z1 - z0
        cuts = grid[0 if cross_x else 1][1:-1]
        for cut in cuts:
            line = LineString([(cut, z0 - 1), (cut, z1 + 1)] if cross_x else [(x0 - 1, cut), (x1 + 1, cut)])
            rib = part.intersection(line.buffer(0.09))
            surface(mesh, m["trim"], rib, lambda x, z: height(x, z) + 0.64)


def plant(mesh, m, footprint, height, stride=55, spacing=22):
    x0, z0, x1, z1 = footprint.bounds
    inside = footprint.buffer(-6.5)
    for i, x in enumerate(np.arange(x0 + 11, x1 - 7, stride)):
        for j, z in enumerate(np.arange(z0 + 10 + 6 * (i % 2), z1 - 7, spacing)):
            if not contains_xy(inside, x, z) or (i * 7 + j * 11) % 5 == 4:
                continue
            y = height(x, z) - 0.2
            length = 5.7 if (i + j) % 3 else 9.2
            mesh.box(m["soffit"], x, z, length + 0.65, 3.45, y, 0.55)
            mesh.box(m["trim"], x, z, length, 2.85, y + 0.5, 1.35)
            for louver in range(4):
                mesh.box(m["opaque"], x, z - 1.43, length - 0.5, 0.08, y + 0.65 + louver * 0.27, 0.12)
            for offset in (-1.35, 1.35):
                mesh.box(m["soffit"], x + offset, z, 1.05, 1.45, y + 1.86, 0.09)


def garage(mesh, m, footprint, levels, height):
    for part in polygons(footprint):
        step = height / levels
        inset = part.buffer(-0.42)
        for n in range(levels + 1):
            y = 0.18 + n * step
            surface(mesh, m["road" if n == levels else "concrete"], part, lambda *_: y)
            for a, b in pairwise(part.exterior.coords):
                mesh.wall(m["trim"], a, b, y - 0.42, y - 0.42, y + 0.1, y + 0.1)
        for a, b in pairwise(part.exterior.coords):
            for left, right, tangent in edge_bays(a, b, 4.8):
                length = hypot(right[0] - left[0], right[1] - left[1])
                if length < 0.3:
                    continue
                mesh.box(m["wall"], *left, 0.48, 0.66, 0, height + 0.45, tangent)
                mesh.wall(m["trim"], left, right, height + 0.14, height + 0.14, height + 1.03, height + 1.03)
                for level in range(1, levels):
                    y = step * level
                    mesh.wall(m["opaque"], left, right, y + 0.21, y + 0.21, y + 0.77, y + 0.77)
        for block in polygons(inset):
            for a, b in pairwise(block.exterior.coords):
                mesh.wall(m["soffit"], a, b, 0, 0, height - 0.5, height - 0.5)
        point = part.representative_point()
        mesh.box(m["wall"], point.x, point.y, 8, 7, 0, height + 2.8)
        mesh.box(m["trim"], point.x, point.y, 8.6, 7.6, height + 2.8, 0.35)
        parking_rows(mesh, m, part, height + 0.21, point)


def parking_rows(mesh, m, footprint, floor, core):
    a, b, c = list(footprint.minimum_rotated_rectangle.exterior.coords)[:3]
    u = (b[0] - a[0], b[1] - a[1])
    v = (c[0] - b[0], c[1] - b[1])
    span, depth = hypot(*u), hypot(*v)
    if not span or not depth:
        return
    direction = (u[0] / span, u[1] / span)
    normal = (v[0] / depth, v[1] / depth)
    park = footprint.buffer(-1.4).difference(core.buffer(6))
    for row in np.arange(4, depth - 3, 16.5):
        for station in np.arange(3, span - 2, 2.65):
            x = a[0] + u[0] * station / span + v[0] * row / depth
            z = a[1] + u[1] * station / span + v[1] * row / depth
            if park.covers(LineString([(x - 2.35 * normal[0], z - 2.35 * normal[1]),
                                       (x + 2.35 * normal[0], z + 2.35 * normal[1])])):
                mesh.box(m["paint"], x, z, 0.12, 4.7, floor, 0.015, direction)


def pier(mesh, m, path, ground=0):
    """Boarding corridor with glazing, two sleeves, accordion head and wheel bogie."""
    for i, (a, b) in enumerate(pairwise(path)):
        dx, dz = b[0] - a[0], b[1] - a[1]
        length = hypot(dx, dz)
        if length < 0.5:
            continue
        tangent = (dx / length, dz / length)
        x, z = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        floor = ground + (4.6 if i == 0 else 3.95)
        w = 3.3 if i == 0 else 2.75
        mesh.box(m["wall"], x, z, length + 0.12, w, floor - 0.43, 0.48, tangent)
        mesh.box(m["trim"], x, z, length + 0.13, w + 0.15, floor + 2.4, 0.28, tangent)
        mesh.box(m["shade"], x, z, length, w - 0.14, floor, 2.41, tangent)
        for t in np.linspace(0, 1, max(2, round(length / 1.75))):
            xx, zz = a[0] + dx * t, a[1] + dz * t
            mesh.box(m["post"], xx, zz, 0.12, w, floor, 2.41, tangent)
        if i == 0:
            mesh.box(m["concrete"], x, z, 1.45, 1.8, ground, floor - 0.33, tangent)
        else:
            mesh.box(m["post"], x, z, 0.8, 1.1, ground + 0.42, floor - 0.5, tangent)
            for side in (-1, 1):
                mesh.box(m["soffit"], x - tangent[1] * side * 0.67, z + tangent[0] * side * 0.67,
                         1.08, 0.48, ground, 0.9, tangent)
        if i == len(path) - 2:
            mesh.box(m["concrete"], *b, 2.0, 3.54, floor - 0.25, 2.85, tangent)
            mesh.box(m["soffit"], b[0] + tangent[0] * 0.94, b[1] + tangent[1] * 0.94,
                     0.65, 3.4, floor - 0.06, 2.55, tangent)


def canopy(mesh, m, spine, width, height, base=0):
    """Raised kerbside roof with piers, seams and a recessed underside."""
    for a, b in pairwise(spine):
        dx, dz = b[0] - a[0], b[1] - a[1]
        length = hypot(dx, dz)
        angle = (dx / length, dz / length)
        for i, t in enumerate(np.linspace(0, 1, max(2, round(length / 7.8)))):
            x, z = a[0] + dx * t, a[1] + dz * t
            mesh.box(m["trim"], x, z, 0.2, width, height + 0.24, 0.19, angle)
            if not i % 2:
                mesh.box(m["post"], x, z, 0.46, 0.46, base, height - base, angle)
                mesh.box(m["soffit"], x, z, 0.42, width - 0.5, height - 0.38, 0.33, angle)
        x, z = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        mesh.box(m["trim"], x, z, length + 0.2, width, height, 0.28, angle)


def terrace(mesh, m, x, z, width, depth, y):
    mesh.box(m["concrete"], x, z, width, depth, y - 0.45, 0.45)
    mesh.box(m["wood"], x, z, width - 1, depth - 1, y, 0.1)
    for offset in (-depth / 2, depth / 2):
        line = z + offset
        mesh.box(m["glass"], x, line, width, 0.11, y, 1.42)
        mesh.box(m["trim"], x, line, width, 0.17, y + 1.4, 0.12)
        for xx in np.arange(x - width / 2, x + width / 2, 3.8):
            mesh.box(m["post"], xx, line, 0.09, 0.15, y, 1.48)
    for xx in np.arange(x - width / 2 + 6, x + width / 2 - 4, 12):
        mesh.box(m["concrete"], xx, z + depth / 2 - 2, 4.2, 1.7, y, 0.55)
        mesh.box(m["plant"], xx, z + depth / 2 - 2, 3.9, 1.4, y + 0.44, 0.42)


def control_tower(mesh, m, x, z, height, shaft, cab, sides=8, phase=pi / 8):
    """Stack a service core, maintenance galleries and a sloped glass cab."""
    def ring(radius):
        return [(x + radius * cos(phase + 2 * pi * j / sides),
                 z + radius * sin(phase + 2 * pi * j / sides)) for j in range(sides)]

    def tier(mat, base, top, lower, upper, glass=False):
        low, high = ring(lower), ring(upper)
        for i in range(sides):
            j = (i + 1) % sides
            mesh.face(mat, [(low[i][0], base, low[i][1]), (high[i][0], top, high[i][1]),
                            (high[j][0], top, high[j][1]), (low[j][0], base, low[j][1])])
            if glass:
                a, b = low[i], high[i]
                width = 0.19
                mesh.face(m["post"], [(a[0] - width, base, a[1]), (b[0] - width, top, b[1]),
                                      (b[0] + width, top, b[1]), (a[0] + width, base, a[1])])
        mesh.face(mat, [(xx, top, zz) for xx, zz in reversed(high)])

    bottom = height - 14
    tier(m["wall"], 0, bottom, shaft * 1.12, shaft)
    for y in np.arange(8, bottom - 2, 7.5):
        tier(m["trim"], y, y + 0.19, shaft * 1.13, shaft * 1.13)
    tier(m["soffit"], bottom, bottom + 4, shaft, cab * 0.86)
    tier(m["trim"], bottom + 4, bottom + 6, cab * 0.91, cab)
    tier(m["shade"], bottom + 6, height - 0.9, cab * 0.83, cab, True)
    tier(m["roof"], height - 1, height + 0.55, cab * 1.05, cab * 0.76)
    mesh.box(m["post"], x, z, 0.46, 0.46, height + 0.55, 4.2)
    mesh.box(m["post"], x, z, 5.0, 0.65, height + 3.6, 0.5)
    for shift in (-0.62, 0, 0.62):
        mesh.box(m["beacon"], x + cab * shift, z, 0.46, 0.46, height + 0.45, 0.46)


def sign(scene, mesh, x, z, y, text, width, tangent=(1, 0)):
    image = Image.new("RGB", (512, 64), "#122333")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=min(31, round(535 / len(text))))
    draw.rectangle((0, 0, 511, 63), outline="#838f94", width=2)
    draw.text((256, 31), text, font=font, fill="#eeeee5", anchor="mm")
    material = scene.material(text, "ffffff", image=image, light="121b24")
    a = (x - tangent[0] * width / 2, z - tangent[1] * width / 2)
    b = (x + tangent[0] * width / 2, z + tangent[1] * width / 2)
    mesh.wall(material, a, b, y, y, y + width / 6, y + width / 6,
              [(1, 1), (1, 0), (0, 0), (0, 1)])
