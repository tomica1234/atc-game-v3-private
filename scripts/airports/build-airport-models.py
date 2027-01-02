"""Build the original airport GLBs using NumPy, Pillow 10.1+ and Shapely 2.1+.

Run from any directory. Optional ICAO codes limit which airports are written.
Input outlines are in the repository. No scenery addon or network is required.
"""

import argparse
import json
from math import cos, hypot, pi, sin
from pathlib import Path

import numpy as np
from shapely import make_valid, union_all
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points

from airport_buildings import (
    Facade, canopy, control_tower, envelope, garage, make_materials, pier, plant, polygons,
    sign, surface, terrace,
)
from airport_mesh import AirportScene, Mesh


ROOT = Path(__file__).resolve().parents[2]
OUTLINES = Path(__file__).with_name("terminal-footprints")
PALETTES = {
    "rjoo": ("c0b9ab", "9b9e9b", "2d3941", "647c85", "a6a7a1"),
    "rjbb": ("b3b9ba", "a3b4bf", "233a4b", "51778d", "bdc5c9"),
    "rjff": ("d1c9ba", "aeb5b6", "33464d", "709093", "b9c2bf"),
    "rjtt": ("c9cdd0", "949da6", "314959", "62859a", "bcc4ca"),
    "roah": ("d6cbbb", "9fa9a5", "374a44", "7b9290", "b6b5a9"),
}


def airport_plan(name):
    return json.loads((ROOT / "public" / name / "airport.json").read_text())


def survey_buildings(code):
    entries = json.loads((OUTLINES / f"{code}-buildings.json").read_text())
    return [(entry, union_all([make_valid(Polygon(rings[0], rings[1:])) for rings in entry["polygons"]]))
            for entry in entries]


def rectangle(x, z, width, length):
    return box(x - width / 2, z - length / 2, x + width / 2, z + length / 2)


def bump(value, center, half_width):
    relative = min(1, abs(value - center) / half_width)
    return 0.5 + 0.5 * cos(pi * relative)


def dome(value, center, radius):
    return max(0, 1 - ((value - center) / radius) ** 2)


def flat(height):
    def roof(_x, _z):
        return height
    return roof


def wall_sign(scene, mesh, shape, height, anchor, text, width):
    target = Point(anchor)
    edges = [LineString((a, b)) for part in polygons(shape)
             for a, b in zip(part.exterior.coords, part.exterior.coords[1:]) if hypot(b[0] - a[0], b[1] - a[1]) >= 7]
    if not edges:
        return
    line = min(edges, key=lambda edge: edge.distance(target) + 0.27 * max(0, width - edge.length))
    width = min(width, line.length * 0.92)
    along = float(np.clip(line.project(target), width / 2, line.length - width / 2))
    a, b = line.coords
    tx, tz = (b[0] - a[0]) / line.length, (b[1] - a[1]) / line.length
    mid = line.interpolate(along)
    left, right = line.interpolate(along - width / 2), line.interpolate(along + width / 2)
    top = min(height(left.x, left.y), height(right.x, right.y)) - 0.85
    sign(scene, mesh, mid.x + 0.19 * tz, mid.y - 0.19 * tx, top - width / 6, text, width, (tx, tz))


def building(scene, m, name, shape, height, *, style=Facade(), skyline=(), hvac=True, plaque=None):
    mesh = Mesh()
    envelope(mesh, m, shape, height, style, skyline=skyline)
    if hvac:
        roof_plant = shape.difference(union_all(skyline).buffer(4)) if skyline else shape
        if not roof_plant.is_empty:
            plant(mesh, m, roof_plant, height)
    if plaque:
        wall_sign(scene, mesh, shape, height, *plaque)
    scene.object(name, mesh)


def parking(scene, m, name, shape, levels, height):
    mesh = Mesh()
    garage(mesh, m, shape, levels, height)
    scene.object(name, mesh)


def tower(scene, m, name, x, z, height, shaft, cab, sides=8, view_side=-1):
    mesh = Mesh()
    control_tower(mesh, m, x, z, height, shaft, cab, sides)
    scene.object(name, mesh)
    scene.add("nodes", {"name": "Tower_camera", "translation": [x, height - 3.1, z + view_side * (cab + 3.2)]})


def bridges(scene, m, paths):
    mesh = Mesh()
    for path in paths:
        pier(mesh, m, path)
    if mesh.triangles:
        scene.object("Static_boarding_bridges", mesh)


def forecourt(scene, m, areas, streets):
    mesh = Mesh()
    surface(mesh, m["pavement"], union_all(areas), flat(-0.37))
    for width, points in streets:
        path = LineString(points)
        surface(mesh, m["asphalt"], path.buffer(width / 2, cap_style="flat", join_style="mitre"), flat(-0.33))
        for t in range(3, round(path.length) - 3, 9):
            a = path.interpolate(t)
            b = path.interpolate(t + 4.2)
            stripe = LineString([(a.x, a.y), (b.x, b.y)]).buffer(0.09, cap_style="flat")
            surface(mesh, m["paint"], stripe, flat(-0.31))
    scene.object("Forecourt_pavement", mesh)


def survey_paths(outline, paths, maximum=70):
    for raw in paths:
        if len(raw) < 2:
            continue
        first, last = Point(raw[0]), Point(raw[-1])
        path = raw[::-1] if last.distance(outline) < first.distance(outline) else raw
        start = Point(path[0])
        anchor = nearest_points(outline.boundary, start)[0]
        if start.distance(outline) < 17 and 6 < LineString(path).length < maximum:
            yield [(anchor.x, anchor.y), *[tuple(point) for point in path[1:]]]


def gate_rows(outline, gates):
    """Anchor architectural bridge corridors to the mapped gate faces in the preview."""
    for i, ((x, z), (dx, dz)) in enumerate(gates):
        end = Point(x, z)
        anchor = nearest_points(outline.boundary, end)[0]
        if end.distance(anchor) > 48:
            continue
        a, b = (anchor.x, anchor.y), (anchor.x + 7 * dx, anchor.y + 7 * dz)
        c = (b[0] + (12 + i % 4 * 2.1) * dx - 6 * dz,
             b[1] + (12 + i % 4 * 2.1) * dz + 6 * dx)
        if not outline.contains(Point(c)):
            yield [a, b, c]


def airport_support(scene, m, name, entries, bounds, exclude):
    area = box(*bounds)
    mesh = Mesh()
    for height, points in entries:
        footprint = make_valid(Polygon(points))
        if not area.covers(footprint) or footprint.area < 150 or exclude.intersects(footprint):
            continue
        elevation = float(np.clip(height, 4.5, 33))
        style = Facade(bay=6.4, glass=0.22 if elevation < 12 else 0.55, overhang=0.55)
        envelope(mesh, m, footprint, flat(elevation), style)
        if footprint.area > 950:
            plant(mesh, m, footprint, flat(elevation), stride=30)
    if mesh.triangles:
        scene.object(name, mesh)


def itami(scene, m):
    plan = airport_plan("itm")
    whole, south_link, south_outer, south, north = map(lambda p: make_valid(Polygon(p)), plan["terminal"])
    north_outer = whole.intersection(box(2450, 565, 2580, 710))
    main = whole.difference(north_outer)
    halls = [(1800, 2077), (2077, 2265), (2265, 2555)]

    def roof(x, z):
        central = 10.7 * bump(x, 2159, 134) * dome(z, 760, 72)
        south_hall = 5.3 * dome(x, 1990, 122) * dome(z, 775, 70)
        north_hall = 5.9 * dome(x, 2343, 124) * dome(z, 775, 69)
        return 14.4 + central + south_hall + north_hall

    for (left, right), name in zip(halls, ("South terminal hall", "Central terminal atrium", "North terminal hall"), strict=True):
        shape = main.intersection(box(left - 0.02, 700, right + 0.02, 861))
        skylight = (rectangle(2166, 758, 91, 17),) if name == "Central terminal atrium" else ()
        building(scene, m, name, shape, roof, skyline=skylight,
                 style=Facade(bay=4.8, glass=0.64, overhang=0.52))
    plaza = Mesh()
    terrace(plaza, m, 2145, 727, 126, 13.8, 20.8)
    canopy(plaza, m, [(2090, 730.7), (2135, 730.7), (2198, 730.7)], 6.4, 24.2, base=20.8)
    canopy(plaza, m, [(1920, 822), (2045, 821), (2205, 818), (2394, 812)], 10.4, 6.4)
    sign(scene, plaza, 2145, 727.3, 20.72, "OSAKA INTERNATIONAL AIRPORT", 19)
    scene.object("Itami observation deck and entrance canopy", plaza)
    # Split gate halls from their lower stems so their stepped roofline reads at apron height.
    for name, shape in (("South outer concourse", south_outer), ("North outer concourse", north_outer),
                        ("South airside pier", south), ("North airside pier", north), ("South terminal link", south_link)):
        x0, z0, x1, z1 = shape.bounds

        def pier_roof(x, z):
            head = max(0, min(1, (z1 - z - 46) / 12))
            return 9.4 + 2.75 * head + 1.1 * dome(x, (x0 + x1) / 2, max(16, (x1 - x0) / 2))

        building(scene, m, name, shape, pier_roof, style=Facade(bay=4.4, floor=3.8, base=1.6, glass=0.67), hvac=False)
    for name, x, z, width, depth, h in (("South parking structure", 1952, 894, 116, 55, 13.5),
                                          ("North parking structure", 2300, 881, 105, 60, 13.5)):
        parking(scene, m, name, rectangle(x, z, width, depth), 4, h)
    building(scene, m, "Osaka Airport station", rectangle(2149, 863, 111, 18), flat(18.8), hvac=False)
    building(scene, m, "East maintenance hangar", rectangle(2900, 786, 91, 159),
             lambda x, _: 20 + 7 * dome(x, 2900, 47), style=Facade(bay=10, glass=0.28), hvac=False)
    tower(scene, m, "Itami control tower", 1788.4, 773.5, 65.2, 7.5, 9.5)
    bridges(scene, m, survey_paths(union_all((whole, south, north, south_outer, south_link)), plan["bridge"]))
    forecourt(scene, m, [box(1830, 799, 2446, 926), box(1744, 735, 1844, 845)], [
        (14, [(1785, 827), (1895, 842), (2184, 843), (2350, 834), (2460, 828)]),
        (10, [(1865, 915), (2176, 917), (2360, 919), (2450, 875)]),
    ])


def kansai(scene, m):
    plan = airport_plan("kix")
    terminal, station, west, east = map(lambda p: make_valid(Polygon(p)), plan["terminal"])

    def wing(x, z):
        body = bump(x, 3190, 265)
        crest = (1748 - body * 75)
        return 13.6 + (5.8 + body * 12.6) * dome(z, crest, 38 + 64 * body) + 4 * body

    skylights = [rectangle(x, 1749, 66, 3.7) for x in range(2365, 4025, 105) if abs(x - 3190) > 242]
    skylights.extend(rectangle(x, 1669, 5.1, 128) for x in range(3075, 3320, 28))
    building(scene, m, "Kansai Terminal 1", terminal, wing, skyline=skylights,
             style=Facade(bay=6.4, glass=0.82, fin=0.42, overhang=1.85),
             plaque=((3190, 1777), "KANSAI INTERNATIONAL AIRPORT", 43))
    building(scene, m, "Kansai Airport station", station, lambda x, _: 21.5 + 7 * dome(x, 3205, 111),
             style=Facade(bay=5.2, glass=0.78, overhang=1.25))
    for name, shape, h in (("Terminal 2 international hall", west, 11.2), ("Terminal 2 domestic hall", east, 12.3)):
        x0, z0, x1, z1 = shape.bounds
        center = (z0 + z1) / 2
        height = lambda _x, z: h + 2.4 * dome(z, center, max(15, (z1 - z0) / 2))
        mesh = Mesh()
        envelope(mesh, m, shape, height, Facade(bay=5.4, glass=0.48, base=1.7))
        # Rows of raised modules follow the domestic hall's photovoltaic roof.
        if name.endswith("domestic hall"):
            inside = shape.buffer(-5)
            for i, x in enumerate(np.arange(x0 + 8, x1 - 6, 8.0)):
                for j, z in enumerate(np.arange(z0 + 9, z1 - 6, 6.3)):
                    module = rectangle(x, z, 6.8, 4.8)
                    if (i + 2 * j) % 7 < 5 and inside.covers(module):
                        mesh.box(m["post"], x, z, 6.9, 4.9, height(x, z) + 0.25, 0.24)
                        mesh.box(m["solar"], x, z, 6.68, 4.68, height(x, z) + 0.47, 0.05)
                        for k in (-1.7, 0, 1.7):
                            mesh.box(m["trim"], x + k, z, 0.045, 4.69, height(x, z) + 0.518, 0.02)
            for x in (2445, 2500, 2560, 2618):
                canopy(mesh, m, [(x, 591), (x, 570), (x + 7.2, 550)], 5.3, 5.8)
            wall_sign(scene, mesh, shape, height, (2593, 577), "TERMINAL 2", 21)
        scene.object(name, mesh)
    tower(scene, m, "Kansai control tower", 2850, 1440, 82, 9.2, 13.3, 12, view_side=1)
    airport_support(scene, m, "Kansai cargo buildings", plan["buildings"], (617, 1334, 1832, 1837), terminal)
    airport_support(scene, m, "Terminal 1 forecourt buildings", plan["buildings"], (2306, 1331, 4044, 1798), union_all((terminal, station)).buffer(1))
    gates = [((x, 1779), (0, 1)) for x in range(2350, 4040, 47)]
    bridges(scene, m, gate_rows(terminal, gates))
    forecourt(scene, m, [box(2758, 1393, 3552, 1710), box(2240, 545, 2725, 837)], [
        (17, [(2685, 1544), (2920, 1561), (3200, 1561), (3470, 1561), (3643, 1573)]),
        (12, [(2327, 808), (2447, 820), (2631, 811), (2720, 753)]),
    ])


def fukuoka(scene, m):
    plan = airport_plan("fuk")
    international, extension, domestic, cargo = map(lambda p: make_valid(Polygon(p)), plan["terminal"])

    def domestic_roof(x, z):
        hall = 10.2 * bump(x, 2715, 245) * dome(z, 614, 88)
        curved_deck = 4.7 * bump(x, 2822, 170) * dome(z, 652, 52)
        return 12 + hall + curved_deck

    skylights = [rectangle(x, 640, 6, 57) for x in range(2720, 2900, 23)]
    building(scene, m, "Fukuoka_Domestic_Terminal", domestic, domestic_roof, skyline=skylights,
             style=Facade(bay=4.1, glass=0.81, overhang=1.18),
             plaque=((2782, 607), "FUKUOKA AIRPORT", 29))

    def intl_roof(x, z):
        return 13.6 + 11.9 * dome(x, 1576, 130) * dome(z, -372, 88) + 3.6 * dome(z, -313, 35)

    spine = rectangle(1575, -354, 15, 135)
    building(scene, m, "Fukuoka_International_Terminal", international, intl_roof, skyline=(spine,),
             style=Facade(bay=4.6, glass=0.76, overhang=0.85),
             plaque=((1580, -270), "INTERNATIONAL", 18))
    building(scene, m, "International north concourse", extension,
             lambda x, z: 12.1 + 3.4 * dome(z, -313, 42) + 1.8 * bump(x, 1834, 175),
             style=Facade(bay=4.3, glass=0.74, overhang=1.15), hvac=False)
    landside = Polygon([(1669, -428), (1758, -431), (1769, -402), (1764, -327), (1669, -326)])
    building(scene, m, "International stainless wing", landside,
             lambda x, z: 15 + 8.1 * sin(pi * min(1, max(0, (x - 1640) / 178))) * dome(z, -384, 65),
             style=Facade(bay=4.2, glass=0.43, fascia=3.9, overhang=1.65), hvac=False)
    building(scene, m, "International cargo building", cargo, flat(11.1), style=Facade(glass=0.14))
    airport_support(scene, m, "Domestic forecourt buildings", plan["buildings"], (2228, 529, 3162, 788), domestic.buffer(0.8))
    tower(scene, m, "Fukuoka_Control_Tower", 2187.4, 582.7, 53.8, 7.8, 9.5)
    entrance = Mesh()
    canopy(entrance, m, [(1469, -432), (1528, -433), (1654, -433), (1764, -432)], 7.8, 6.8)
    canopy(entrance, m, [(2573, 688), (2725, 690), (2901, 688)], 8.8, 6.5)
    terrace(entrance, m, 2739, 671, 112, 8, 20.25)
    scene.object("Fukuoka canopies and observation deck", entrance)
    gates = [((x, 588), (0, -1)) for x in range(2335, 3135, 44)]
    gates.extend(((x, -277), (0, 1)) for x in range(1360, 2005, 46))
    bridges(scene, m, gate_rows(union_all((domestic, international, extension)), gates))
    forecourt(scene, m, [box(2265, 633, 3101, 752), box(1445, -466, 1793, -374)], [
        (14, [(2270, 729), (2494, 728), (2740, 719), (2974, 715), (3094, 707)]),
        (12, [(1448, -450), (1585, -446), (1696, -444), (1810, -453)]),
    ])


def haneda(scene, m):
    footprints = survey_buildings("rjtt")
    roofs = {
        "Terminal 1": lambda x, z: 12.2 + 13.6 * bump(z, 424, 550) * dome(x - 0.57 * z, -1288, 88),
        "Terminal 2": lambda x, z: 14.1 + 16.4 * bump(z, 205, 485) * dome(x - 0.60 * z, -767, 79),
        "Terminal 3": lambda x, z: 12.9 + 12.0 * dome(z, 862, 141) * dome(x, -2430, 182)
                      + 2.8 * bump(z, 875, 172) * (0.5 + 0.5 * cos(x * pi / 11.3)),
    }
    styles = {
        "Terminal 1": Facade(bay=5.1, glass=0.66, fascia=1.8, overhang=1.15),
        "Terminal 2": Facade(bay=4.55, glass=0.85, fascia=0.91, overhang=1.22),
        "Terminal 3": Facade(bay=5.5, glass=0.78, fascia=1.45, overhang=1.6),
    }
    terminal_shapes = []
    for entry, shape in footprints:
        name, usage = entry["name"], entry["use"]
        point = shape.centroid
        if usage == "terminal":
            terminal_shapes.append(shape)
            if name == "Terminal 3":
                skyline = [rectangle(x, 860, 3.3, 112) for x in range(-2522, -2330, 16)]
            else:
                terminal2 = name == "Terminal 2"
                x, z = (-638, 215) if terminal2 else (-1049, 420)
                ridge = LineString([(x - 111, z - 185), (x + 111, z + 185)]).buffer(4 if terminal2 else 3)
                skyline = [ridge]
            plaques = {
                "Terminal 1": ((-1228, 114), "TERMINAL 1", 23),
                "Terminal 2": ((-573, 244), "TERMINAL 2", 24),
                "Terminal 3": ((-2528, 913), "HANEDA TERMINAL 3", 31),
            }
            building(scene, m, name, shape, roofs[name], style=styles[name], skyline=skyline, plaque=plaques[name])
        elif usage == "parking":
            floors = int(entry["levels"])
            parking(scene, m, name, shape, floors, min(entry.get("height", 3.45 * floors), 37))
        elif usage == "tower":
            if "legacy" in name:
                building(scene, m, "Haneda operations block", shape, flat(18.8), style=Facade(glass=0.62))
            else:
                tower(scene, m, name, point.x, point.y, 113, 7.3, 11.8, 12)
        elif usage == "hotel":
            garden = Mesh()
            envelope(garden, m, shape, flat(12.8), Facade(bay=5.6, glass=0.72))
            hotels = [shape.intersection(rectangle(-2780, 983, 110, 128)).buffer(-4.0),
                      shape.intersection(rectangle(-2695, 970, 89, 142)).buffer(-3.2)]
            for i, hotel in enumerate(hotels):
                envelope(garden, m, hotel, flat(38.6 - 7 * i), Facade(bay=3.8, floor=3.55, glass=0.52), ground=12.8)
                if not hotel.is_empty:
                    plant(garden, m, hotel, flat(38.6 - 7 * i), stride=25, spacing=18)
            scene.object(name, garden)
        else:
            y = 17.7 if usage == "hangar" else 11.4
            building(scene, m, name, shape, flat(y), style=Facade(bay=8.7, glass=0.25))
    gates = []
    for z in range(-325, 880, 39):
        gates.append(((-1332 + 0.55 * z, z), (-0.87, 0.49)))
    for z in range(-544, 632, 41):
        gates.append(((-669 + 0.57 * z, z), (0.85, -0.52)))
    for z in range(399, 584, 34):
        start = -2398 - (z - 400) * 1.74
        gates.extend((((start - 9, z), (-1, -0.2)), ((start + 78, z), (0.92, 0.38))))
    for z in range(975, 1224, 35):
        gates.append(((-2280 + 0.51 * (z - 1000) + 31, z), (0.94, 0.34)))
    bridges(scene, m, gate_rows(union_all(terminal_shapes), gates))
    aprons = Mesh()
    canopy(aprons, m, [(-2555, 829), (-2510, 914), (-2475, 974), (-2451, 1017)], 12.5, 9.3)
    canopy(aprons, m, [(-2640, 966), (-2590, 951), (-2537, 930)], 8.8, 10.5, base=6.9)
    scene.object("Haneda Terminal 3 landside canopies", aprons)
    forecourt(scene, m, [box(-2866, 800, -2464, 1090), box(-1104, -40, -614, 624)], [
        (19, [(-2843, 1068), (-2710, 1059), (-2567, 1021), (-2525, 956), (-2593, 821)]),
        (13, [(-1046, 52), (-993, 166), (-908, 306), (-795, 483), (-737, 540)]),
    ])


def naha(scene, m):
    footprints = survey_buildings("roah")
    terminal_shapes = []
    for entry, shape in footprints:
        name, usage = entry["name"], entry["use"]
        point = shape.centroid
        if usage == "terminal":
            terminal_shapes.append(shape)
            center = -1732 if "Domestic" in name else -2200 if "International" in name else -1982
            radius = 132 if "connector" not in name else 78

            def roof(x, z):
                hall = 6.9 * dome(x, 1768, 64) * dome(z, center, radius)
                return 10.9 + hall + 3.3 * dome(x, 1758, 65)

            skylight = rectangle(1765, center, 11, radius * 1.4)
            plaque = ((1807, -1743), "NAHA AIRPORT", 23) if "Domestic" in name else None
            building(scene, m, name, shape, roof, skyline=(skylight,), plaque=plaque,
                     style=Facade(bay=4.7, glass=0.69, fascia=1.4, overhang=1.38))
        elif usage == "parking":
            parking(scene, m, name, shape, 3, 10.25)
        else:
            tower(scene, m, name, point.x, point.y, 64, 8.1, 10.4)
    gates = [((1722, z), (-1, 0)) for z in range(-2295, -1560, 41)]
    for x in (1589, 1620, 1654, 1690):
        gates.extend((((x, -1908), (0, -1)), ((x, -1847), (0, 1)),
                      ((x, -1597), (0, -1)), ((x, -1531), (0, 1))))
    bridges(scene, m, gate_rows(union_all(terminal_shapes), gates))
    plaza = Mesh()
    canopy(plaza, m, [(1818, -2236), (1818, -2110), (1825, -1898), (1835, -1585)], 9.8, 7.3)
    scene.object("Naha entrance canopy", plaza)
    forecourt(scene, m, [box(1736, -2275, 1907, -1539)], [
        (16, [(1806, -2260), (1813, -2070), (1819, -1880), (1828, -1680), (1836, -1535)]),
        (9, [(1899, -2055), (1905, -1852), (1914, -1690), (1914, -1558)]),
    ])


AIRPORTS = {"rjoo": itami, "rjbb": kansai, "rjff": fukuoka, "rjtt": haneda, "roah": naha}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("airports", nargs="*", metavar="ICAO")
    parser.add_argument("--output", type=Path, default=ROOT / "public" / "local-scenery")
    args = parser.parse_args()
    if code := next((arg for arg in args.airports if arg not in AIRPORTS), None):
        parser.error(f"unknown airport {code}; choose from {', '.join(AIRPORTS)}")
    args.output.mkdir(parents=True, exist_ok=True)
    for code in args.airports or AIRPORTS:
        scene = AirportScene()
        materials = make_materials(scene, PALETTES[code])
        AIRPORTS[code](scene, materials)
        path = args.output / f"{code}.glb"
        scene.write(path, {"airport": code, "architecture": "Original SKYPORT airport buildings"})
        print(f"{code.upper()} {len(scene.document['nodes'])} objects, {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
