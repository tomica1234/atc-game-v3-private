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


def deck_wood_texture():
    """Warm timber planks with subtle tone variation and longitudinal seams for La Sora deck."""
    texture = Image.new("RGB", (256, 256), (168, 126, 86))
    draw = ImageDraw.Draw(texture)
    tones = [
        (171, 129, 88), (161, 120, 81), (176, 134, 93), (156, 115, 77),
        (168, 127, 87), (163, 121, 82), (174, 132, 91), (159, 118, 79),
    ]
    for i, y in enumerate(range(0, 256, 16)):
        c = tones[i % len(tones)]
        draw.rectangle((0, y, 255, y + 14), c)
        draw.line((0, y + 15, 255, y + 15), (108, 78, 52), 1)
        butt = (i * 73 + 37) % 240 + 8
        draw.line((butt, y, butt, y + 15), (118, 86, 58), 1)
    return texture


def make_materials(scene, palette):
    plaster, trim, dark_glass, glass, roof = palette
    mat = scene.material
    return {
        "wall": mat("Wall panels", plaster),
        "panel": mat("Bright architectural fascia", "d8dad5", 0.52, 0.14),
        "trim": mat("Satin aluminum frame", trim, 0.44, 0.26),
        "concrete": mat("Exposed base and concrete slabs", "92928a"),
        "soffit": mat("Recessed soffit", "4c545b"),
        "post": mat("Painted steel", "cfd6d8", 0.52, 0.14),
        "pergola": mat("Dark bronze architectural steel", "31373e", 0.48, 0.22),
        "glass": mat("Blue curtain glazing", glass, 0.24, 0.20),
        "glass_clear": mat("Observation lounge glazing", "7b9dae", 0.20, 0.22),
        "shade": mat("Recessed tinted glazing", dark_glass, 0.34, 0.16),
        "opaque": mat("Spandrel and louvers", "536068", 0.58),
        "roof": mat("Standing seam roof", roof, 0.5, 0.18, roof_texture()),
        "deck_wood": mat("Observation deck timber", "ffffff", 0.78, 0.02, deck_wood_texture()),
        "skylight": mat("Roof glazing", "425c68", 0.3, 0.19),
        "solar": mat("Photovoltaic cells", "263c59", 0.43, 0.14),
        "yellow": mat("Airside equipment paint", "d1ae54"),
        "road": mat("Open parking deck membrane", "62676a"),
        "pavement": mat("Terminal forecourt concrete", "9a9c97"),
        "asphalt": mat("Forecourt asphalt", "666c70"),
        "paint": mat("White line paint", "dcded4"),
        "wood": mat("Terrace canopy slats", "a68462", 0.76),
        "plant": mat("Terrace planting", "5c7347", 0.85),
        "turf": mat("Rooftop plaza lawn", "547a49", 0.90),
        "water": mat("Splash pad water", "4c8ca8", 0.18, 0.12),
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
    uniform_glass: bool = False
    ground_service: bool = False
    louver_band: bool = False
    parapet: float = 0.0
    glass_mat: str = "glass"
    fascia_mat: str = "trim"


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
        eave_drop = 0.52 if style.parapet > 0 else 0.48
        fascia_m = m[style.fascia_mat]
        for ring in (roof.exterior, *roof.interiors):
            for a, b in pairwise(ring.coords):
                for x, z, tangent in edge_bays(a, b, 9.5, grid):
                    y, yy = height(*x), height(*z)
                    mesh.wall(fascia_m, x, z, y - eave_drop, yy - eave_drop, y, yy)
                    if style.parapet > 0:
                        px, pz = (x[0] + z[0]) / 2, (x[1] + z[1]) / 2
                        seg_len = hypot(z[0] - x[0], z[1] - x[1])
                        nx, nz = -tangent[1], tangent[0]
                        mesh.box(fascia_m, px + nx * 0.22, pz + nz * 0.22, seg_len + 0.04, 0.44,
                                 min(y, yy), style.parapet, tangent)
                        mesh.box(m["trim"], px + nx * 0.22, pz + nz * 0.22, seg_len + 0.08, 0.50,
                                 min(y, yy) + style.parapet, 0.09, tangent)
        # Reverse the roof normal on the underside of the overhang.
        if style.overhang:
            for part in polygons(roof.difference(footprint)):
                for tri in constrained_delaunay_triangles(part).geoms:
                    mesh.face(m["soffit"], [(x, height(x, z) - eave_drop, z) for x, z in list(orient(tri).exterior.coords)[:3]])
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
    inset = 0.24 if style.uniform_glass else 0.13

    def inside(p):
        return p[0] - degrees[0] * inset, p[1] - degrees[1] * inset

    cx, cz = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    for level in range(count):
        floor = start + level * step
        if style.ground_service and level == 0 and count >= 2:
            # 1F airside/landside concrete service level with recessed dark bays and sturdy piers
            bay_top = floor + step * 0.72
            mesh.wall(m["wall"], a, b, bay_top, bay_top, floor + step, floor + step)
            if index % 3 == 1:
                mesh.wall(m["trim"], a, left, floor, floor, bay_top, bay_top)
                mesh.wall(m["trim"], right, b, floor, floor, bay_top, bay_top)
                mesh.wall(m["soffit"], inside(left), inside(right), floor, floor, bay_top, bay_top)
                mesh.box(m["opaque"], cx, cz, length - 0.36, 0.18, floor + 0.08, bay_top - floor - 0.16, tangent)
            else:
                mesh.wall(m["concrete"], a, b, floor, floor, bay_top, bay_top)
                if index % 3 == 0:
                    mesh.box(m["wall"], cx, cz, 0.62, 0.42, floor, step, tangent)
            # Projecting 2F concrete/aluminum transfer slab band
            mesh.box(m[style.fascia_mat], cx + degrees[0] * 0.18, cz + degrees[1] * 0.18,
                     length + 0.04, 0.46, floor + step - 0.34, 0.42, tangent)
            continue
        ledge = floor + step * ((1 - style.glass) * 0.64)
        lintel = ledge + step * style.glass
        mesh.wall(m["wall"], a, b, floor, floor, ledge, ledge)
        mesh.wall(m["wall"], a, b, lintel, lintel, floor + step, floor + step)
        mesh.wall(m["trim"], a, left, ledge, ledge, lintel, lintel)
        mesh.wall(m["trim"], right, b, ledge, ledge, lintel, lintel)
        if style.uniform_glass:
            glazing = m[style.glass_mat]
        else:
            glazing = m["shade" if (index + level * 3) % 7 in (3, 6) else style.glass_mat]
        mesh.wall(glazing, inside(left), inside(right), ledge, ledge, lintel, lintel)
        # Window mullion and transom bar
        mullion_mat = m["pergola"] if style.uniform_glass else m["post"]
        mesh.box(mullion_mat, cx, cz, 0.10, 0.24, ledge, lintel - ledge, tangent)
        mesh.box(m["trim"], cx, cz, length - 0.24, 0.24, lintel - 0.13, 0.15, tangent)
        if style.louver_band:
            # Projecting modernist horizontal spandrel ledge + shadow reveal at each upper floor
            mesh.box(m[style.fascia_mat], cx + degrees[0] * 0.20, cz + degrees[1] * 0.20,
                     length + 0.04, 0.42, floor + step - 0.30, 0.36, tangent)
            mesh.box(m["soffit"], cx + degrees[0] * 0.16, cz + degrees[1] * 0.16,
                     length + 0.02, 0.34, floor + step - 0.38, 0.09, tangent)
            if level >= 1:
                # Slim mid-window horizontal aluminum transom bar
                mesh.box(m["trim"], cx - degrees[0] * 0.04, cz - degrees[1] * 0.04,
                         length - 0.28, 0.12, (ledge + lintel) * 0.5, 0.09, tangent)
    mesh.wall(m[style.fascia_mat], a, b, top, top, y, yy)
    fx, fz = a[0] + tangent[0] * 0.09, a[1] + tangent[1] * 0.09
    mesh.box(m["post"], fx, fz, 0.17, style.fin, start, top - start, tangent)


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
        mesh.box(m["wall"], point.x, point.y, 8.6, 7.6, 0, height + 3.4)
        mesh.box(m["glass_clear"], point.x, point.y, 8.75, 4.2, height + 0.6, 2.2)
        mesh.box(m["panel"], point.x, point.y, 9.2, 8.2, height + 3.35, 0.42)
        # Rooftop perimeter light masts (compact, crisp aerial silhouette)
        x0, z0, x1, z1 = part.bounds
        for lx in np.linspace(x0 + 14, x1 - 14, max(2, round((x1 - x0) / 34))):
            for lz in (z0 + 4.5, z1 - 4.5):
                if contains_xy(part.buffer(-2.5), lx, lz):
                    mesh.box(m["post"], lx, lz, 0.24, 0.24, height + 0.2, 4.8)
                    mesh.box(m["panel"], lx, lz, 1.35, 0.42, height + 4.9, 0.22)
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

    bottom = height - 15.5
    # Ground-level concrete plinth & main tapered shaft with crisp vertical structural ribs
    tier(m["concrete"], 0, 4.2, shaft * 1.24, shaft * 1.15)
    tier(m["wall"], 4.2, bottom, shaft * 1.14, shaft)
    for k in range(sides):
        ang = phase + 2 * pi * k / sides
        rx, rz = x + shaft * 1.07 * cos(ang), z + shaft * 1.07 * sin(ang)
        mesh.box(m["panel"], rx, rz, 0.46, 0.46, 4.2, bottom - 4.2, (cos(ang), sin(ang)))
    for y in np.arange(10, bottom - 2, 7.5):
        tier(m["trim"], y, y + 0.22, shaft * 1.13, shaft * 1.13)
    # Lower equipment pod & cantilevered radar/observation gallery deck with perimeter rail
    tier(m["soffit"], bottom, bottom + 4.2, shaft, cab * 0.88)
    tier(m["panel"], bottom + 4.2, bottom + 5.6, cab * 0.96, cab * 1.06)
    # Gallery safety railing posts & top rail
    gal_ring = ring(cab * 1.04)
    for i in range(sides):
        j = (i + 1) % sides
        mesh.wall(m["post"], gal_ring[i], gal_ring[j], bottom + 6.45, bottom + 6.45, bottom + 6.62, bottom + 6.62)
        mesh.box(m["post"], gal_ring[i][0], gal_ring[i][1], 0.14, 0.14, bottom + 5.55, 1.12)
    # Sub-cab mechanical collar + dramatic outward-flared ATC glass cab with angled dark mullions
    tier(m["trim"], bottom + 5.6, bottom + 7.2, cab * 0.86, cab * 0.84)
    tier(m["shade"], bottom + 7.2, height - 1.1, cab * 0.82, cab * 1.04, True)
    # Sun-visor cantilevered brow overhang & rooftop equipment penthouse
    tier(m["panel"], height - 1.15, height - 0.55, cab * 1.14, cab * 1.12)
    tier(m["roof"], height - 0.55, height + 0.55, cab * 1.06, cab * 0.80)
    # Rooftop ASDE surface-movement radar radome + VHF antenna mast
    dome_y = height + 0.55
    tier(m["panel"], dome_y, dome_y + 1.4, cab * 0.42, cab * 0.36)
    tier(m["panel"], dome_y + 1.4, dome_y + 2.6, cab * 0.36, cab * 0.18)
    mesh.box(m["post"], x + cab * 0.32, z + cab * 0.18, 0.34, 0.34, dome_y, 5.4)
    mesh.box(m["post"], x + cab * 0.32, z + cab * 0.18, 3.8, 0.45, dome_y + 4.3, 0.36)
    for shift in (-0.58, 0, 0.58):
        mesh.box(m["beacon"], x + cab * shift, z, 0.46, 0.46, dome_y + 0.25, 0.46)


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


def rooftop_truss_sign(scene, mesh, x, z, y, text, width, height=3.2, tangent=(1, 0)):
    """Raised rooftop fascia sign with white steel truss backing (Itami La Sora style)."""
    image = Image.new("RGB", (1024, 128), "#f4f7fa")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=min(56, round(1020 / max(1, len(text)))))
    draw.rectangle((4, 4, 1019, 123), outline="#9ba7b4", width=5)
    draw.line((12, 14, 1011, 14), fill="#1b4d89", width=3)
    draw.line((12, 113, 1011, 113), fill="#1b4d89", width=3)
    draw.text((512, 65), text, font=font, fill="#0e3a6e", anchor="mm",
              stroke_width=2, stroke_fill="#0e3a6e")
    material = scene.material(f"Rooftop {text}", "ffffff", image=image, light="182838")
    tx, tz = tangent
    nx, nz = -tz, tx  # rear direction (+Z when tangent=(1,0))
    a = (x - tx * width / 2, z - tz * width / 2)
    b = (x + tx * width / 2, z + tz * width / 2)
    # Front face (facing airside -Z when tangent=(1,0))
    mesh.wall(material, a, b, y, y, y + height, y + height, [(1, 1), (1, 0), (0, 0), (0, 1)])
    # Crisp structural steel truss frame & rear diagonal struts
    back_m = next((idx for idx, mat in enumerate(scene.document["materials"]) if mat["name"] == "Painted steel"), None)
    if back_m is not None:
        mesh.box(back_m, x + nx * 0.16, z + nz * 0.16, width + 0.5, 0.24, y - 0.16, 0.26, tangent)
        mesh.box(back_m, x + nx * 0.16, z + nz * 0.16, width + 0.5, 0.24, y + height - 0.08, 0.22, tangent)
        for s in np.linspace(-width / 2 + 1.2, width / 2 - 1.2, max(4, round(width / 4.2))):
            px, pz = x + tx * s, z + tz * s
            mesh.box(back_m, px + nx * 0.22, pz + nz * 0.22, 0.18, 0.18, y - 0.25, height + 0.25, tangent)
            mesh.box(back_m, px + nx * 0.95, pz + nz * 0.95, 0.14, 1.55, y + height * 0.42, 0.14, tangent)


def screened_penthouse(mesh, m, x, z, width, depth, base_y, height=2.6, tangent=(1, 0)):
    """Louvered rooftop mechanical equipment screen wall with horizontal slats."""
    mesh.box(m["concrete"], x, z, width + 0.5, depth + 0.5, base_y - 0.1, 0.35, tangent)
    mesh.box(m["soffit"], x, z, width - 0.6, depth - 0.6, base_y + 0.2, height - 0.4, tangent)
    tx, tz = tangent
    for side in (-1, 1):
        ox, oz = x - tz * side * (depth / 2), z + tx * side * (depth / 2)
        for k in range(5):
            ly = base_y + 0.35 + k * (height - 0.55) / 4.2
            mesh.box(m["trim"], ox, oz, width, 0.12, ly, 0.16, tangent)
    mesh.box(m["panel"], x, z, width + 0.3, depth + 0.3, base_y + height - 0.16, 0.18, tangent)


def observation_deck(mesh, m, x, z, width, depth, y, *, lawn_x=None, pergolas=()):
    """Itami 'La Sora' style rooftop timber observation deck with angled wire safety fence,
    shade pergolas, raised planters, and central lawn/splash-pad plaza."""
    deck_rect = box(x - width / 2, z - depth / 2, x + width / 2, z + depth / 2)
    # Concrete perimeter curb + textured timber plank decking
    mesh.box(m["concrete"], x, z, width + 0.6, depth + 0.6, y - 0.32, 0.32)
    surface(mesh, m["deck_wood"], deck_rect, lambda _x, _z: y + 0.04, grid=grid_of(deck_rect, 12), scale=(6.0, 6.0))
    # Raised inner promenade step along the 4F pavilion edge (+Z side)
    prom_d = min(5.4, depth * 0.24)
    prom_z = z + depth / 2 - prom_d / 2
    prom_rect = box(x - width / 2 + 1.0, prom_z - prom_d / 2, x + width / 2 - 1.0, prom_z + prom_d / 2)
    mesh.box(m["concrete"], x, prom_z, width - 1.8, prom_d, y + 0.04, 0.38)
    surface(mesh, m["deck_wood"], prom_rect, lambda _x, _z: y + 0.44, grid=grid_of(prom_rect, 12), scale=(6.0, 6.0))
    # Airside angled wire-mesh safety fence (-Z edge) with inward-leaning steel posts & viewing rail
    fence_z = z - depth / 2 + 0.45
    mesh.box(m["concrete"], x, fence_z - 0.18, width, 0.42, y, 0.55)
    for rail_y, rail_dz, rail_t in ((0.95, 0.06, 0.09), (1.55, 0.22, 0.07), (2.25, 0.44, 0.09), (2.85, 0.66, 0.11)):
        mesh.box(m["post"], x, fence_z + rail_dz, width, rail_t, y + rail_y, rail_t)
    # Translucent tinted glass windbreak lower band + angled structural posts
    mesh.box(m["glass_clear"], x, fence_z + 0.14, width - 0.4, 0.06, y + 0.55, 1.05)
    for xx in np.arange(x - width / 2 + 0.8, x + width / 2, 4.4):
        mesh.box(m["post"], xx, fence_z + 0.04, 0.13, 0.14, y + 0.45, 1.15)
        mesh.box(m["post"], xx, fence_z + 0.34, 0.11, 0.14, y + 1.50, 1.40)
    # End guardrails
    for end_x in (x - width / 2 + 0.3, x + width / 2 - 0.3):
        mesh.box(m["post"], end_x, z, 0.16, depth, y + 1.18, 0.10)
        mesh.box(m["glass_clear"], end_x, z, 0.08, depth - 0.8, y + 0.10, 1.10)
    # Central green lawn & circular blue splash-pad plaza (ref: north-deck.jpg 2025)
    if lawn_x is not None:
        lw, ld = 36.0, min(11.5, depth * 0.44)
        lz = z - 1.2
        mesh.box(m["turf"], lawn_x, lz, lw, ld, y + 0.06, 0.10)
        mesh.box(m["wood"], lawn_x, lz + ld / 2 + 0.5, lw + 1.2, 0.8, y + 0.06, 0.48)
        mesh.box(m["wood"], lawn_x, lz - ld / 2 - 0.5, lw + 1.2, 0.8, y + 0.06, 0.48)
        # Octagonal splash-pad / fountain basin
        r_pad = 3.4
        pts = [(lawn_x + r_pad * cos(2 * pi * k / 12), lz + r_pad * sin(2 * pi * k / 12)) for k in range(12)]
        mesh.face(m["water"], [(px, y + 0.19, pz) for px, pz in reversed(pts)])
        for k in range(12):
            a, b = pts[k], pts[(k + 1) % 12]
            mesh.wall(m["concrete"], a, b, y + 0.08, y + 0.08, y + 0.24, y + 0.24)
    # Dark-frame timber-slat shade pergolas & raised wooden planter beds (ref: south-deck.jpg 2025)
    for px, pw in pergolas:
        pz = z - 0.8
        pd = min(7.2, depth * 0.30)
        ph = 3.35
        for sx in (-pw / 2 + 0.8, pw / 2 - 0.8):
            for sz in (-pd / 2 + 0.6, pd / 2 - 0.6):
                mesh.box(m["pergola"], px + sx, pz + sz, 0.26, 0.26, y + 0.06, ph)
        mesh.box(m["pergola"], px, pz, pw, pd, y + ph - 0.12, 0.22)
        for slat_x in np.arange(px - pw / 2 + 0.6, px + pw / 2 - 0.4, 0.95):
            mesh.box(m["wood"], slat_x, pz, 0.26, pd - 0.4, y + ph + 0.08, 0.14)
        # Flanking wooden platform + dark trapezoidal planter + tapered octagonal ornamental tree
        for side in (-1, 1):
            bx = px + side * (pw / 2 + 3.4)
            bz = pz + 1.2
            if abs(bx - x) < width / 2 - 3:
                mesh.box(m["wood"], bx, bz, 4.4, 4.0, y + 0.06, 0.46)
                mesh.box(m["pergola"], bx, bz, 2.5, 2.3, y + 0.50, 0.78)
                mesh.box(m["wood"], bx, bz, 0.34, 0.34, y + 1.25, 0.95)
                # Tapered two-tier octagonal tree crown (crisp silhouette from Tower Camera)
                for y0, y1, r0, r1 in ((y + 1.75, y + 2.75, 1.35, 1.65), (y + 2.75, y + 3.75, 1.65, 0.55)):
                    lo = [(bx + r0 * cos(2 * pi * k / 8), bz + r0 * sin(2 * pi * k / 8)) for k in range(8)]
                    hi = [(bx + r1 * cos(2 * pi * k / 8), bz + r1 * sin(2 * pi * k / 8)) for k in range(8)]
                    for k in range(8):
                        kn = (k + 1) % 8
                        mesh.face(m["plant"], [
                            (lo[k][0], y0, lo[k][1]), (hi[k][0], y1, hi[k][1]),
                            (hi[kn][0], y1, hi[kn][1]), (lo[kn][0], y0, lo[kn][1]),
                        ])
                    mesh.face(m["plant"], [(hx, y1, hz) for hx, hz in reversed(hi)])
        # Slatted timber viewing bench underneath each pergola facing the apron
        mesh.box(m["pergola"], px, pz - 1.2, pw * 0.58, 0.75, y + 0.06, 0.40)
        mesh.box(m["wood"], px, pz - 1.2, pw * 0.62, 0.92, y + 0.46, 0.12)
        mesh.box(m["wood"], px, pz - 0.72, pw * 0.62, 0.12, y + 0.56, 0.42)
    # Continuous timber seating benches along the airside observation promenade
    for bx in np.arange(x - width / 2 + 18, x + width / 2 - 14, 34):
        if lawn_x is not None and abs(bx - lawn_x) < 22:
            continue
        mesh.box(m["pergola"], bx, fence_z + 2.6, 5.2, 0.68, y + 0.06, 0.38)
        mesh.box(m["wood"], bx, fence_z + 2.6, 5.5, 0.85, y + 0.44, 0.11)


def pitched_canopy(mesh, m, spine, width, front_y, back_y, base=0, pitch_dir=1):
    """Sloped kerbside entrance canopy with tapered rafters, soffit and grounded columns."""
    for a, b in pairwise(spine):
        dx, dz = b[0] - a[0], b[1] - a[1]
        length = hypot(dx, dz)
        if length < 0.5:
            continue
        tangent = (dx / length, dz / length)
        nx, nz = -tangent[1] * pitch_dir, tangent[0] * pitch_dir  # direction toward front edge
        cx, cz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        # Continuous sloped top roof surface & dark recessed underside
        p_back_a = (a[0] - nx * width / 2, a[1] - nz * width / 2)
        p_back_b = (b[0] - nx * width / 2, b[1] - nz * width / 2)
        p_front_a = (a[0] + nx * width / 2, a[1] + nz * width / 2)
        p_front_b = (b[0] + nx * width / 2, b[1] + nz * width / 2)
        thick = 0.28
        top_quad = [
            (p_back_a[0], back_y, p_back_a[1]),
            (p_front_a[0], front_y, p_front_a[1]),
            (p_front_b[0], front_y, p_front_b[1]),
            (p_back_b[0], back_y, p_back_b[1]),
        ]
        bot_quad = [
            (p_back_b[0], back_y - thick, p_back_b[1]),
            (p_front_b[0], front_y - thick, p_front_b[1]),
            (p_front_a[0], front_y - thick, p_front_a[1]),
            (p_back_a[0], back_y - thick, p_back_a[1]),
        ]
        if pitch_dir < 0:
            top_quad.reverse()
            bot_quad.reverse()
        mesh.face(m["panel"], top_quad)
        mesh.face(m["soffit"], bot_quad)
        # Front & rear fascia edge trim
        mesh.wall(m["trim"], p_front_a, p_front_b, front_y - thick, front_y - thick, front_y, front_y)
        mesh.wall(m["trim"], p_back_b, p_back_a, back_y - thick, back_y - thick, back_y, back_y)
        # Concrete passenger curb island beneath canopy
        mesh.box(m["concrete"], cx + nx * (width * 0.14), cz + nz * (width * 0.14),
                 length, width * 0.72, base - 0.35, 0.52, tangent)
        # Rhythmic structural columns & transverse roof beams
        for i, t in enumerate(np.linspace(0, 1, max(2, round(length / 8.5)))):
            px, pz = a[0] + dx * t, a[1] + dz * t
            mid_y = (front_y + back_y) * 0.5
            mesh.box(m["trim"], px, pz, 0.22, width, mid_y - 0.32, 0.24, tangent)
            if i % 2 == 0 or i == max(2, round(length / 8.5)) - 1:
                col_x, col_z = px + nx * (width * 0.30), pz + nz * (width * 0.30)
                col_h = front_y + (back_y - front_y) * 0.20 - base
                mesh.box(m["post"], col_x, col_z, 0.44, 0.44, base, col_h, tangent)
                mesh.box(m["concrete"], col_x, col_z, 0.72, 0.72, base - 0.20, 0.65, tangent)


def skybridge(mesh, m, a, b, width, floor_y, height=4.1, base=0):
    """Elevated enclosed glazed pedestrian walkway connecting monorail/station to 2F terminal."""
    dx, dz = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dz)
    if length < 1.0:
        return
    tangent = (dx / length, dz / length)
    nx, nz = -tangent[1], tangent[0]
    cx, cz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    # Floor soffit box & overhanging white roof deck
    mesh.box(m["panel"], cx, cz, length + 0.6, width + 0.2, floor_y - 0.75, 0.78, tangent)
    mesh.box(m["soffit"], cx, cz, length + 0.4, width - 0.2, floor_y - 0.85, 0.14, tangent)
    mesh.box(m["panel"], cx, cz, length + 0.8, width + 0.7, floor_y + height - 0.45, 0.55, tangent)
    mesh.box(m["roof"], cx, cz, length + 0.8, width + 0.7, floor_y + height + 0.08, 0.12, tangent)
    # Recessed glazed side walls + rhythmic vertical structural mullions
    for side in (-1, 1):
        sx, sz = cx + nx * side * (width / 2 - 0.16), cz + nz * side * (width / 2 - 0.16)
        mesh.box(m["glass_clear"], sx, sz, length, 0.14, floor_y + 0.55, height - 1.15, tangent)
        mesh.box(m["panel"], sx, sz, length, 0.24, floor_y, 0.62, tangent)
    for t in np.linspace(0.06, 0.94, max(4, round(length / 3.8))):
        px, pz = a[0] + dx * t, a[1] + dz * t
        for side in (-1, 1):
            mesh.box(m["pergola"], px + nx * side * (width / 2 - 0.08), pz + nz * side * (width / 2 - 0.08),
                     0.18, 0.26, floor_y, height - 0.42, tangent)
    # Grounded concrete support piers at 1/3 and 2/3 span
    for frac in (0.30, 0.70):
        px, pz = a[0] + dx * frac, a[1] + dz * frac
        for side in (-1, 1):
            mesh.box(m["concrete"], px + nx * side * (width * 0.36), pz + nz * side * (width * 0.36),
                     0.95, 0.95, base - 0.35, floor_y - 0.45 - base, tangent)
        mesh.box(m["concrete"], px, pz, 1.05, width * 0.86, floor_y - 1.15, 0.55, tangent)


def gate_vestibule(mesh, m, x, z, tangent, floor_y=4.15, width=4.6, depth=3.6):
    """Architectural 2F boarding-bridge attachment vestibule & rotunda support at pier/hall wall."""
    tx, tz = tangent
    mesh.box(m["concrete"], x, z, 1.45, 1.45, -0.25, floor_y - 0.05, tangent)
    mesh.box(m["panel"], x, z, depth, width, floor_y - 0.38, 0.44, tangent)
    mesh.box(m["glass_clear"], x, z, depth - 0.3, width - 0.3, floor_y + 0.06, 2.55, tangent)
    mesh.box(m["panel"], x, z, depth + 0.25, width + 0.3, floor_y + 2.60, 0.46, tangent)
    for sy in (-width / 2 + 0.14, width / 2 - 0.14):
        mesh.box(m["pergola"], x - tz * sy, z + tx * sy, 0.20, 0.20, floor_y, 2.65, tangent)


def monorail_station(mesh, m, x, z, width, depth, height=16.4):
    """Elevated monorail/rail airport station with concrete viaduct beam, piers,
    glazed concourse, overhanging station roof, and central skylight monitor."""
    # Elevated concrete monorail guideway beams & T-piers extending beyond station ends
    guide_len = width + 56
    for dz in (-2.4, 2.4):
        mesh.box(m["concrete"], x, z + dz, guide_len, 1.45, 5.8, 1.35)
    for px in np.linspace(x - guide_len / 2 + 6, x + guide_len / 2 - 6, 8):
        mesh.box(m["concrete"], px, z, 1.65, 2.1, -0.35, 6.2)
        mesh.box(m["concrete"], px, z, 1.85, 7.2, 5.2, 0.95)
    # 1F entrance lobby core + 2F/3F glazed concourse & platform enclosure
    mesh.box(m["concrete"], x, z, width * 0.55, depth * 0.68, -0.35, 6.2)
    mesh.box(m["panel"], x, z, width, depth, 6.2, 1.4)
    mesh.box(m["glass_clear"], x, z, width - 1.2, depth - 0.6, 7.6, height - 9.4)
    # Rhythmic structural portal frames along platform facade
    for sx in np.linspace(x - width / 2 + 1.2, x + width / 2 - 1.2, max(6, round(width / 5.4))):
        for side in (-1, 1):
            mesh.box(m["panel"], sx, z + side * (depth / 2 - 0.12), 0.42, 0.55, 6.2, height - 7.4)
        mesh.box(m["trim"], sx, z, 0.24, depth + 2.2, height - 1.45, 0.28)
    # Overhanging white station roof & longitudinal skylight monitor
    mesh.box(m["panel"], x, z, width + 3.2, depth + 2.6, height - 1.3, 1.15)
    mesh.box(m["roof"], x, z, width + 3.0, depth + 2.4, height - 0.15, 0.22)
    mesh.box(m["pergola"], x, z, width * 0.72, 5.6, height + 0.05, 1.45)
    mesh.box(m["skylight"], x, z, width * 0.70, 5.0, height + 1.45, 0.25)


def maintenance_hangar(mesh, m, footprint, height_fn, *, door_side="-x"):
    """High-bay airport maintenance hangar with sliding hangar bay doors, overhead door box truss,
    corrugated steel rib pilasters, clerestory ribbon glazing, and low side workshop annex."""
    x0, z0, x1, z1 = footprint.bounds
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    w, d = x1 - x0, z1 - z0
    envelope(
        mesh, m, footprint, height_fn,
        Facade(bay=9.5, floor=6.5, glass=0.22, base=1.2, fin=0.42, fascia=1.4, overhang=0.65,
               uniform_glass=True, louver_band=True, fascia_mat="panel"),
    )
    # Massive sliding hangar doors + overhead steel truss box on the airside face
    door_h = 15.8
    if door_side == "-x":
        door_x = x0 - 0.35
        mesh.box(m["soffit"], door_x, cz, 0.55, d * 0.84, 0.0, door_h)
        # Overhead sliding-door guide track & structural box beam
        mesh.box(m["panel"], door_x - 0.55, cz, 1.8, d * 0.88, door_h, 2.4)
        mesh.box(m["trim"], door_x - 0.55, cz, 1.9, d * 0.88, door_h + 2.35, 0.28)
        # Vertical sliding door leaf seams & upper translucent clerestory band
        for pz in np.linspace(z0 + d * 0.10, z1 - d * 0.10, 10):
            mesh.box(m["trim"], door_x - 0.28, pz, 0.22, 0.28, 0.0, door_h)
        mesh.box(m["glass_clear"], door_x - 0.18, cz, 0.18, d * 0.82, door_h + 2.8, 1.6)
        # Low 2-story workshop/office annex along the opposite (+X) rear wall
        mesh.box(m["wall"], x1 + 4.5, cz, 9.0, d * 0.72, 0.0, 8.2)
        mesh.box(m["glass"], x1 + 9.02, cz, 0.12, d * 0.68, 4.4, 2.1)
        mesh.box(m["panel"], x1 + 4.5, cz, 9.6, d * 0.74, 8.1, 0.55)
