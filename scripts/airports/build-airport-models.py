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
    Facade, canopy, control_tower, envelope, garage, gate_vestibule, grid_of, maintenance_hangar,
    make_materials, monorail_station, observation_deck, pier, pitched_canopy, plant, polygons,
    rooftop_truss_sign, screened_penthouse, sign, skybridge, surface, terrace,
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
    pave = union_all(areas)
    surface(mesh, m["pavement"], pave, flat(-0.37), grid=grid_of(pave, 26))
    for width, points in streets:
        path = LineString(points)
        road = path.buffer(width / 2, cap_style="flat", join_style="mitre")
        surface(mesh, m["asphalt"], road, flat(-0.33), grid=grid_of(road, 24))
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
        style = Facade(
            bay=6.8, floor=4.4, glass=0.26 if elevation < 12 else 0.58, overhang=0.60,
            uniform_glass=True, louver_band=False, parapet=0.0, fascia_mat="panel",
        )
        envelope(mesh, m, footprint, flat(elevation), style)
        if footprint.area > 950:
            plant(mesh, m, footprint, flat(elevation), stride=36)
    if mesh.triangles:
        scene.object(name, mesh)


def itami(scene, m):
    plan = airport_plan("itm")
    whole, south_link, south_outer, south, north = map(lambda p: make_valid(Polygon(p)), plan["terminal"])
    north_outer = whole.intersection(box(2450, 565, 2580, 710))
    main = whole.difference(north_outer)

    # P0 Review Unit 1: Crisp stepped modernist massing for South Terminal Hall (1806..2077)
    # and Central Terminal Atrium (2077..2265), joined cleanly at y=14.4m to North Terminal Hall.
    # Ref: Osaka Itami 2020 grand renewal (4F La Sora rooftop wood deck, set-back 4F glass pavilion,
    # rising Central Block / Osaka Airport Hotel core, elevated monorail skybridge & landside canopies).
    base_style = Facade(
        bay=4.6, floor=4.4, glass=0.66, base=0.75, fin=0.34, fascia=1.05, overhang=0.85,
        uniform_glass=True, ground_service=True, louver_band=True, parapet=0.0, fascia_mat="panel",
    )
    pavilion_style = Facade(
        bay=4.2, floor=4.4, glass=0.78, base=0.35, fin=0.26, fascia=1.20, overhang=2.10,
        uniform_glass=True, louver_band=False, parapet=0.0, glass_mat="glass_clear", fascia_mat="panel",
    )
    upper_core_style = Facade(
        bay=4.6, floor=3.6, glass=0.58, base=0.45, fin=0.38, fascia=1.10, overhang=0.65,
        uniform_glass=True, louver_band=True, parapet=0.85, fascia_mat="panel",
    )

    # 1. South Terminal Hall (1F-3F base y=0..14.4m + 4F set-back observation pavilion + skylight)
    south_shape = main.intersection(box(1800, 700, 2077.02, 861))
    south_mesh = Mesh()
    envelope(south_mesh, m, south_shape, flat(14.4), base_style)
    # 4F set-back glazed observation/commercial pavilion (leaves wide z=705..735 open for La Sora wood deck)
    south_pav = south_shape.intersection(box(1914, 735, 2077.02, 800))
    south_skylight = (rectangle(1995, 760, 74, 8),)
    envelope(south_mesh, m, south_pav, flat(19.2), pavilion_style, ground=14.4, skyline=south_skylight)
    screened_penthouse(south_mesh, m, 1995, 782, 42, 11, 19.2, 2.0)
    # Architectural 2F gate vestibules at South hall bridge roots (bridge[7..10])
    for gx, gz in ((1860.4, 719.4), (1951.2, 715.7)):
        gate_vestibule(south_mesh, m, gx, gz - 1.4, (0, -1))
    scene.object("South terminal hall", south_mesh)

    # 2. Central Terminal Atrium (1F-3F base + 4F pavilion + rising 5F-6F Central Block / Hotel Core + Skylight)
    central_shape = main.intersection(box(2076.98, 700, 2265.02, 861))
    central_mesh = Mesh()
    envelope(central_mesh, m, central_shape, flat(14.4), base_style)
    central_pav = central_shape.intersection(box(2076.98, 735, 2265.02, 802))
    envelope(central_mesh, m, central_pav, flat(19.2), pavilion_style, ground=14.4)
    # Rising Central Block & Osaka Airport Hotel upper volume (y=19.2..26.8m) with atrium skylight monitor
    central_core = central_shape.intersection(box(2092, 747, 2248, 801))
    skylight = (rectangle(2170, 764, 96, 16),)
    envelope(central_mesh, m, central_core, flat(26.8), upper_core_style, ground=19.2, skyline=skylight)
    screened_penthouse(central_mesh, m, 2170, 787, 88, 12, 26.8, 2.7)
    # Architectural 2F gate vestibules at Central hall bridge roots (bridge[11..14])
    for gx, gz in ((2093.4, 703.9), (2199.5, 704.0)):
        gate_vestibule(central_mesh, m, gx, gz - 1.4, (0, -1))
    scene.object("Central terminal atrium", central_mesh)

    # 3. North Terminal Hall (JAL North Wing: crisp stepped 1F-3F base + 4F set-back pavilion + skylight,
    #    joined cleanly at y=14.4m to Central Terminal Atrium at x=2265)
    north_shape = main.intersection(box(2264.98, 700, 2555, 861))
    north_mesh = Mesh()
    envelope(north_mesh, m, north_shape, flat(14.4), base_style)
    north_pav = north_shape.intersection(box(2264.98, 742, 2436, 782))
    north_skylight = (rectangle(2348, 761, 66, 7),)
    envelope(north_mesh, m, north_pav, flat(19.2), pavilion_style, ground=14.4, skyline=north_skylight)
    screened_penthouse(north_mesh, m, 2348, 774, 34, 7.5, 19.2, 1.9)
    # 2F boarding-bridge vestibules along North hall airside facade (bridge[17..20])
    for gx, gz in ((2338.2, 718.0), (2431.0, 719.0)):
        gate_vestibule(north_mesh, m, gx, gz - 1.4, (0, -1))
    scene.object("North terminal hall", north_mesh)

    # 4. Itami Observation Deck ("La Sora" 4F across South + Central + North) & Landside Canopies / Monorail Skybridge
    plaza = Mesh()
    # Full unobstructed 4F La Sora timber deck across South + Central airside roof (y=14.45m, z=705..735)
    observation_deck(
        plaza, m, 2090, 720.2, 344, 28.8, 14.45,
        lawn_x=2158,
        pergolas=((1968, 16), (2048, 18), (2108, 15), (2218, 18)),
    )
    # North Wing 4F La Sora timber observation deck extension (ref: north-deck.jpg 2025)
    observation_deck(
        plaza, m, 2344, 731.5, 164, 21.0, 14.45,
        pergolas=((2305, 16), (2385, 16)),
    )
    # Iconic raised white-truss 'OSAKA INTERNATIONAL AIRPORT' rooftop sign atop the 4F airside white fascia
    rooftop_truss_sign(scene, plaza, 2166, 733.0, 19.45, "OSAKA INTERNATIONAL AIRPORT", 42, 3.3)

    # Landside pitched entrance canopies (ref: terminal-ext.jpg) attached flush to 1F/2F terminal front
    pitched_canopy(plaza, m, [(1906, 816), (1985, 817), (2058, 817)], 12.6, 4.9, 6.5, pitch_dir=1)
    pitched_canopy(plaza, m, [(2074, 809), (2165, 809), (2260, 815)], 13.8, 5.0, 6.7, pitch_dir=1)
    # North Terminal landside pitched entrance canopies matching South/Central
    pitched_canopy(plaza, m, [(2265, 815), (2344, 815)], 12.6, 4.9, 6.5, pitch_dir=1)
    pitched_canopy(plaza, m, [(2358, 787), (2428, 787)], 11.4, 4.9, 6.5, pitch_dir=1)
    # Parallel bus & taxi island shelters along the forecourt traffic islands (ref: terminal-ext.jpg)
    pitched_canopy(plaza, m, [(1910, 845), (2065, 846)], 5.2, 3.6, 4.4, pitch_dir=-1)
    pitched_canopy(plaza, m, [(2195, 844), (2325, 839)], 5.2, 3.6, 4.4, pitch_dir=-1)
    # Elevated enclosed glazed pedestrian skybridge connecting Osaka Airport Monorail Station to 2F Central Block
    skybridge(plaza, m, (2152, 801), (2152, 855), 11.4, 5.4, 4.2)
    # Side enclosed escalator/stairway pavilion leading down from skybridge to landside bus island
    plaza.box(m["panel"], 2138, 846, 16, 6.2, 0, 5.6)
    plaza.box(m["glass_clear"], 2138, 849.0, 14.5, 0.2, 1.0, 4.0)
    plaza.box(m["trim"], 2138, 846, 16.6, 6.8, 5.55, 0.28)
    scene.object("Itami observation deck and entrance canopy", plaza)

    # 4. South Airside Pier (Stepped neck + taller glazed polygonal gate head + bridge vestibules),
    #    South Terminal Link & South Outer Concourse (Review Unit 1)
    pier_neck_style = Facade(
        bay=4.2, floor=4.2, glass=0.72, base=0.75, fin=0.26, fascia=0.95, overhang=0.75,
        uniform_glass=True, ground_service=True, louver_band=True, parapet=0.55, fascia_mat="panel",
    )
    pier_head_style = Facade(
        bay=4.0, floor=5.0, glass=0.76, base=0.80, fin=0.30, fascia=1.15, overhang=1.15,
        uniform_glass=True, ground_service=True, louver_band=True, parapet=0.68, fascia_mat="panel",
    )

    south_pier_mesh = Mesh()
    # Split South airside pier cleanly at z=666 into narrow boarding corridor neck & stepped gate lounge head
    south_neck = south.intersection(box(2000, 665.5, 2040, 710))
    south_head = south.intersection(box(2000, 600, 2040, 666.0))
    envelope(south_pier_mesh, m, south_neck, flat(9.2), pier_neck_style)
    envelope(south_pier_mesh, m, south_head, flat(12.2), pier_head_style)
    screened_penthouse(south_pier_mesh, m, 2019.5, 639, 10.5, 28, 12.2, 1.65)
    # 2F boarding-bridge vestibules matched to South pier's exact bridge anchors (bridge[5], bridge[6], bridge[34])
    gate_vestibule(south_pier_mesh, m, 2005.6, 635.0, (-1, 0), floor_y=4.1)
    gate_vestibule(south_pier_mesh, m, 2005.5, 614.6, (-1, 0), floor_y=4.1)
    gate_vestibule(south_pier_mesh, m, 2020.2, 607.2, (0, -1), floor_y=4.1)
    scene.object("South airside pier", south_pier_mesh)

    south_link_mesh = Mesh()
    envelope(south_link_mesh, m, south_link, flat(10.2), pier_neck_style)
    scene.object("South terminal link", south_link_mesh)

    south_outer_mesh = Mesh()
    envelope(south_outer_mesh, m, south_outer, flat(11.6), pier_head_style)
    screened_penthouse(south_outer_mesh, m, 1775, 682, 10, 26, 11.6, 1.55, tangent=(0.50, 0.866))
    scene.object("South outer concourse", south_outer_mesh)

    # North Airside Pier & North Outer Concourse (Review Unit 2: matching stepped neck/head + vestibules)
    north_pier_mesh = Mesh()
    north_neck = north.intersection(box(2235, 660.5, 2280, 706))
    north_head = north.intersection(box(2235, 600, 2280, 661.0))
    envelope(north_pier_mesh, m, north_neck, flat(9.2), pier_neck_style)
    envelope(north_pier_mesh, m, north_head, flat(12.2), pier_head_style)
    screened_penthouse(north_pier_mesh, m, 2256.5, 636, 10.5, 28, 12.2, 1.65)
    # Exact 2F bridge vestibules matched to North pier's anchors (bridge[35], bridge[36], bridge[37])
    gate_vestibule(north_pier_mesh, m, 2239.2, 634.0, (-1, 0), floor_y=4.1)
    gate_vestibule(north_pier_mesh, m, 2239.3, 614.1, (-1, 0), floor_y=4.1)
    gate_vestibule(north_pier_mesh, m, 2256.0, 607.3, (0, -1), floor_y=4.1)
    scene.object("North airside pier", north_pier_mesh)

    north_outer_mesh = Mesh()
    envelope(north_outer_mesh, m, north_outer, flat(11.6), pier_head_style)
    screened_penthouse(north_outer_mesh, m, 2501.7, 652.6, 10, 26, 11.6, 1.55, tangent=(0.416, -0.909))
    scene.object("North outer concourse", north_outer_mesh)

    for name, x, z, width, depth, h in (("South parking structure", 1952, 894, 116, 55, 13.5),
                                          ("North parking structure", 2300, 881, 105, 60, 13.5)):
        parking(scene, m, name, rectangle(x, z, width, depth), 4, h)
    station_mesh = Mesh()
    monorail_station(station_mesh, m, 2149, 863, 111, 18, 16.4)
    scene.object("Osaka Airport station", station_mesh)

    hangar_mesh = Mesh()
    maintenance_hangar(hangar_mesh, m, rectangle(2900, 786, 91, 159), lambda x, _: 20 + 7 * dome(x, 2900, 47))
    scene.object("East maintenance hangar", hangar_mesh)

    tower(scene, m, "Itami control tower", 1788.4, 773.5, 65.2, 7.5, 9.5)
    bridges(scene, m, survey_paths(union_all((whole, south, north, south_outer, south_link)), plan["bridge"]))
    forecourt(scene, m, [
        box(1830, 799, 2446, 926),
        box(1744, 735, 1922, 845),
        # Viewer-only concrete apron fill beneath South, Central, and North piers & bridges
        box(1802, 694, 2498, 756),
        box(1985, 598, 2295, 718),
        box(1718, 616, 1824, 745),
        box(2435, 588, 2555, 735),
    ], [
        (14, [(1785, 827), (1895, 842), (2184, 843), (2350, 834), (2460, 828)]),
        (10, [(1865, 915), (2176, 917), (2360, 919), (2450, 875)]),
    ])


def kansai(scene, m):
    plan = airport_plan("kix")
    terminal, station, west, east = map(lambda p: make_valid(Polygon(p)), plan["terminal"])
    surveyed_gates = json.loads((ROOT / "src" / "content" / "airports" / "rjbb-gates.json").read_text())

    # P1 Kansai Terminal 1: Renzo Piano aerodynamic stainless-steel airfoil vault (spotless roof,
    # distinct Central Hall arch + sweeping North/South Wings + Wing Shuttle station nodes + skybridge).
    def wing(x, z):
        body = bump(x, 3190, 275)
        taper = 1.0 - 0.14 * min(1.0, abs(x - 3190) / 860.0)
        crest = 1744 - body * 74
        return 13.4 * taper + (5.8 + body * 14.2) * dome(z, crest, 36 + 66 * body) + 4.4 * body

    t1_style = Facade(
        bay=6.4, floor=4.6, glass=0.82, base=0.8, fin=0.38, fascia=1.15, overhang=2.15,
        uniform_glass=True, ground_service=False, louver_band=False,
        glass_mat="glass_clear", fascia_mat="panel",
    )
    skylights = [rectangle(x, 1749, 68, 4.0) for x in range(2375, 4015, 108) if abs(x - 3190) > 250]
    skylights.extend(rectangle(x, 1669, 5.2, 132) for x in range(3050, 3340, 28))
    t1_mesh = Mesh()
    envelope(t1_mesh, m, terminal, wing, t1_style, skyline=skylights)
    # Wing Shuttle intermediate glazed clerestory station nodes marking North/South structural divisions
    for wx in (2645, 3735):
        wy = wing(wx, 1748)
        t1_mesh.box(m["panel"], wx, 1748, 34, 18, wy - 0.4, 2.2)
        t1_mesh.box(m["glass_clear"], wx, 1748, 31, 18.2, wy + 0.1, 1.35)
        t1_mesh.box(m["roof"], wx, 1748, 35.5, 19.2, wy + 1.75, 0.28)
    # 2F boarding-bridge attachment vestibules anchored flush to T1's exact airside wall/pier teeth
    for gx, gz in surveyed_gates.values():
        anchor = nearest_points(terminal.boundary, Point(gx, gz))[0]
        gate_vestibule(t1_mesh, m, anchor.x, anchor.y + 0.7, (0, 1), floor_y=4.3)
    # Raised airside 'KANSAI INTERNATIONAL AIRPORT' fascia sign & 4F landside departure canopy
    rooftop_truss_sign(scene, t1_mesh, 3190, 1793.5, 19.2, "KANSAI INTERNATIONAL AIRPORT", 52, 3.4, tangent=(-1, 0))
    pitched_canopy(t1_mesh, m, [(2950, 1597), (3190, 1595), (3430, 1597)], 14.5, 6.2, 8.2, pitch_dir=-1)
    # Wide glazed pedestrian concourse deck linking Kansai Airport Station directly into T1 2F
    skybridge(t1_mesh, m, (3195, 1442), (3195, 1603), 26.0, 6.2, 5.2)
    scene.object("Kansai Terminal 1", t1_mesh)

    # Kansai Airport Station (JR/Nankai) with vaulted skylight & twin rail viaduct approaches
    st_mesh = Mesh()
    st_height = lambda x, _: 20.5 + 7.2 * dome(x, 3205, 110)
    envelope(
        st_mesh, m, station, st_height,
        Facade(bay=5.4, floor=4.6, glass=0.78, overhang=1.35, uniform_glass=True,
               louver_band=False, glass_mat="glass_clear", fascia_mat="panel"),
        skyline=(rectangle(3200, 1409, 130, 12),),
    )
    for vx in (3042, 3358):
        for dz in (-7.5, 7.5):
            st_mesh.box(m["concrete"], vx, 1409 + dz, 124, 5.4, 5.6, 1.8)
        for px in np.linspace(vx - 48, vx + 48, 4):
            st_mesh.box(m["concrete"], px, 1409, 2.2, 22.0, 4.8, 1.2)
            for dz in (-7.0, 7.0):
                st_mesh.box(m["concrete"], px, 1409 + dz, 2.0, 2.0, -0.35, 5.4)
    scene.object("Kansai Airport station", st_mesh)

    # Terminal 2 (LCC International & Domestic): crisp low-slung modern halls, banded solar roof
    # with maintenance aisles, covered outdoor boarding walkways, and central bus/shuttle canopy plaza
    t2_style = Facade(
        bay=5.4, floor=4.4, glass=0.58, base=0.85, fin=0.28, fascia=1.05, overhang=1.25,
        uniform_glass=True, ground_service=False, louver_band=False,
        glass_mat="glass_clear", fascia_mat="panel",
    )
    for name, shape, h in (("Terminal 2 international hall", west, 10.6), ("Terminal 2 domestic hall", east, 11.4)):
        x0, z0, x1, z1 = shape.bounds
        center = (z0 + z1) / 2
        height = lambda _x, z, base_h=h, ctr=center, half=max(15, (z1 - z0) / 2): base_h + 2.2 * dome(z, ctr, half)
        mesh = Mesh()
        envelope(mesh, m, shape, height, t2_style)
        if name.endswith("international hall"):
            # Covered LCC outdoor apron boarding walkways along west/south airside apron
            for z_walk in (635, 695, 755):
                pitched_canopy(mesh, m, [(2313, z_walk), (2282, z_walk)], 4.8, 3.8, 4.6, pitch_dir=1)
            # Landside bus/taxi entrance canopy along east courtyard face
            pitched_canopy(mesh, m, [(2431, 752), (2431, 816)], 8.6, 4.4, 5.6, pitch_dir=-1)
            screened_penthouse(mesh, m, 2370, 710, 18, 36, height(2370, 710), 1.8)
        else:
            # Clean banded photovoltaic arrays with realistic maintenance aisles
            inside = shape.buffer(-6.5)
            for i, x in enumerate(np.arange(x0 + 10, x1 - 8, 9.2)):
                if i % 6 == 5:
                    continue  # transverse maintenance walkway aisle
                for j, z in enumerate(np.arange(z0 + 10, z1 - 8, 6.8)):
                    if j % 5 == 4:
                        continue  # longitudinal maintenance aisle
                    module = rectangle(x, z, 7.6, 5.2)
                    if inside.covers(module):
                        hy = height(x, z)
                        mesh.box(m["post"], x, z, 7.7, 5.3, hy + 0.22, 0.24)
                        mesh.box(m["solar"], x, z, 7.46, 5.06, hy + 0.44, 0.06)
                        for k in (-1.9, 0, 1.9):
                            mesh.box(m["trim"], x + k, z, 0.05, 5.08, hy + 0.49, 0.025)
            # Covered LCC outdoor boarding walkways extending toward north apron stands
            for x in (2450, 2505, 2565, 2625):
                pitched_canopy(mesh, m, [(x, 580), (x, 548)], 5.2, 3.8, 4.6, pitch_dir=1)
            # Landside shuttle-bus & entrance plaza canopies hugging T2 domestic wing & courtyard bus island
            pitched_canopy(mesh, m, [(2602, 747), (2706, 747)], 10.8, 4.5, 5.9, pitch_dir=1)
            pitched_canopy(mesh, m, [(2445, 792), (2645, 792)], 6.0, 3.6, 4.4, pitch_dir=-1)
            rooftop_truss_sign(scene, mesh, 2655, 741.8, 11.7, "TERMINAL 2", 26, 2.5, tangent=(-1, 0))
        scene.object(name, mesh)

    tower(scene, m, "Kansai control tower", 2850, 1440, 82, 9.2, 13.3, 12, view_side=1)
    airport_support(scene, m, "Kansai cargo buildings", plan["buildings"], (617, 1334, 1832, 1837), terminal)
    airport_support(scene, m, "Terminal 1 forecourt buildings", plan["buildings"], (2306, 1331, 4044, 1798), union_all((terminal, station)).buffer(1))
    gates = [((gx, gz), (0, 1)) for gx, gz in surveyed_gates.values()]
    bridges(scene, m, gate_rows(terminal, gates))
    forecourt(scene, m, [box(2758, 1393, 3552, 1710), box(2240, 545, 2725, 837)], [
        (17, [(2685, 1544), (2920, 1561), (3200, 1561), (3470, 1561), (3643, 1573)]),
        (12, [(2327, 808), (2447, 820), (2631, 811), (2720, 753)]),
    ])


def fukuoka(scene, m):
    plan = airport_plan("fuk")
    international, extension, domestic, cargo = map(lambda p: make_valid(Polygon(p)), plan["terminal"])
    surveyed_gates = json.loads((ROOT / "src" / "content" / "airports" / "rjff-gates.json").read_text())

    # P1 Fukuoka Domestic Terminal: crisp stepped modern 2020 terminal with soaring curved central
    # hall (set back behind the 4F airside wooden observation deck), skylights, and flush gate vestibules.
    dom_base_style = Facade(
        bay=4.4, floor=4.3, glass=0.78, base=0.75, fin=0.30, fascia=1.15, overhang=1.45,
        uniform_glass=True, louver_band=False, glass_mat="glass_clear", fascia_mat="panel",
    )
    dom_upper_style = Facade(
        bay=4.4, floor=4.4, glass=0.80, base=0.35, fin=0.28, fascia=1.25, overhang=1.85,
        uniform_glass=True, louver_band=False, glass_mat="glass_clear", fascia_mat="panel",
    )
    dom_mesh = Mesh()
    # Continuous 1F-3F concourse base (y=13.2m) across full Domestic Terminal footprint
    envelope(dom_mesh, m, domestic, flat(13.2), dom_base_style)
    # Rising central departure atrium set back cleanly behind airside observation deck (z>=628)
    dom_hall = domestic.intersection(box(2620, 628, 2935, 682))
    dom_hall_roof = lambda x, z: 18.6 + 5.8 * bump(x, 2778, 165) * dome(z, 654, 28)
    dom_skylights = [rectangle(x, 654, 5.8, 36) for x in range(2690, 2875, 24)]
    envelope(dom_mesh, m, dom_hall, dom_hall_roof, dom_upper_style, ground=13.2, skyline=dom_skylights)
    # Compact screened equipment penthouses on lower North/South concourse roofs
    screened_penthouse(dom_mesh, m, 2490, 622, 26, 9, 13.2, 1.7)
    screened_penthouse(dom_mesh, m, 3045, 606, 26, 9, 13.2, 1.7)
    # Flush 2F boarding-bridge vestibules for surveyed Domestic gates (2..12)
    dom_gates = []
    for gid, (gx, gz) in surveyed_gates.items():
        num = int(gid)
        if num <= 12:
            dom_gates.append(((gx, gz), (0, -1)))
            anchor = nearest_points(domestic.boundary, Point(gx, gz))[0]
            if Point(gx, gz).distance(anchor) < 42:
                gate_vestibule(dom_mesh, m, anchor.x, anchor.y - 0.8, (0, -1), floor_y=4.2)
    rooftop_truss_sign(scene, dom_mesh, 2795, 627.0, 18.9, "FUKUOKA AIRPORT", 34, 3.0)
    scene.object("Fukuoka_Domestic_Terminal", dom_mesh)

    # P1 Fukuoka International Terminal (existing main hall with curved central nose & skylight spine)
    intl_style = Facade(
        bay=4.6, floor=4.4, glass=0.78, base=0.75, fin=0.30, fascia=1.15, overhang=1.25,
        uniform_glass=True, louver_band=False, glass_mat="glass_clear", fascia_mat="panel",
    )
    def intl_roof(x, z):
        return 13.4 + 10.6 * dome(x, 1576, 128) * dome(z, -372, 86) + 2.8 * dome(z, -310, 34)

    spine = rectangle(1575, -354, 15, 132)
    intl_mesh = Mesh()
    envelope(intl_mesh, m, international, intl_roof, intl_style, skyline=(spine,))
    rooftop_truss_sign(scene, intl_mesh, 1575, -281.5, 16.5, "INTERNATIONAL", 24, 2.5, tangent=(-1, 0))
    intl_gates = []
    for gid, (gx, gz) in surveyed_gates.items():
        if int(gid) >= 50:
            intl_gates.append(((gx, gz), (0, 1)))
            if gx <= 1768:
                anchor = nearest_points(international.boundary, Point(gx, gz))[0]
                gate_vestibule(intl_mesh, m, anchor.x, anchor.y + 0.8, (0, 1), floor_y=4.2)
    scene.object("Fukuoka_International_Terminal", intl_mesh)

    # International North Concourse (sleek glazed wing joined smoothly at x=1767)
    ext_mesh = Mesh()
    ext_roof = lambda x, z: 13.4 + 2.6 * dome(z, -304, 34) + 1.4 * bump(x, 1875, 135)
    envelope(ext_mesh, m, extension, ext_roof, intl_style, skyline=(rectangle(1885, -302, 165, 6.5),))
    for gid, (gx, gz) in surveyed_gates.items():
        if int(gid) >= 50 and gx > 1768:
            anchor = nearest_points(extension.boundary, Point(gx, gz))[0]
            gate_vestibule(ext_mesh, m, anchor.x, anchor.y + 0.8, (0, 1), floor_y=4.2)
    scene.object("International north concourse", ext_mesh)

    # 2025 International Stainless-Steel Expansion Wing (ref: sankometal.co.jp curved roof & deep eaves)
    landside = Polygon([(1669, -428), (1760, -430), (1768, -402), (1766, -326.2), (1669, -326.2)])
    wing_roof = lambda x, z: 14.8 + 8.4 * sin(pi * min(1, max(0, (x - 1665) / 112))) * dome(z, -382, 56)
    building(
        scene, m, "International stainless wing", landside, wing_roof,
        style=Facade(bay=4.4, floor=4.4, glass=0.62, fascia=2.8, overhang=1.85,
                     uniform_glass=True, glass_mat="glass_clear", fascia_mat="panel"),
        hvac=False,
    )
    building(
        scene, m, "International cargo building", cargo, flat(11.1),
        style=Facade(bay=7.2, glass=0.18, uniform_glass=True, fascia_mat="panel"),
    )
    airport_support(scene, m, "Domestic forecourt buildings", plan["buildings"], (2228, 529, 3162, 788), domestic.buffer(0.8))
    tower(scene, m, "Fukuoka_Control_Tower", 2187.4, 582.7, 53.8, 7.8, 9.5)

    # Canopies & 4F Fukuoka Domestic Wooden Observation Deck (unobstructed airside view over RWY 34R)
    entrance = Mesh()
    pitched_canopy(entrance, m, [(1472, -434), (1565, -435), (1665, -435), (1758, -434)], 9.6, 5.2, 6.8, pitch_dir=-1)
    pitched_canopy(entrance, m, [(2655, 684), (2780, 685), (2918, 684)], 10.6, 5.2, 6.8, pitch_dir=1)
    pitched_canopy(entrance, m, [(2680, 712), (2885, 711)], 5.2, 3.6, 4.4, pitch_dir=-1)
    observation_deck(
        entrance, m, 2810, 619.5, 134, 15.0, 13.25,
        pergolas=((2772, 14), (2848, 14)),
    )
    scene.object("Fukuoka canopies and observation deck", entrance)

    bridges(scene, m, gate_rows(union_all((domestic, international, extension)), dom_gates + intl_gates))
    forecourt(scene, m, [box(2265, 633, 3101, 752), box(1445, -466, 1793, -374)], [
        (14, [(2270, 729), (2494, 728), (2740, 719), (2974, 715), (3094, 707)]),
        (12, [(1448, -450), (1585, -446), (1696, -444), (1810, -453)]),
    ])


def haneda(scene, m):
    footprints = survey_buildings("rjtt")
    # P2 Haneda: distinct architectural profiles for T1 (Big Bird), T2 (ANA blue-glass vault),
    # and T3 (graceful sweeping wing vault — removing artificial washboard cosine ripples —
    # plus grounded double-deck curb canopies and enclosed pedestrian skybridges to Garden & P1..P5).
    roofs = {
        "Terminal 1": lambda x, z: 12.6 + 14.2 * bump(z, 424, 540) * dome(x - 0.57 * z, -1288, 86),
        "Terminal 2": lambda x, z: 14.2 + 17.0 * bump(z, 205, 475) * dome(x - 0.60 * z, -767, 78),
        "Terminal 3": lambda x, z: 13.0 + 13.2 * dome(z, 862, 140) * dome(x, -2430, 180)
                      + 2.4 * bump(z, 860, 120) * dome(x, -2430, 95),
    }
    styles = {
        "Terminal 1": Facade(
            bay=5.4, floor=4.4, glass=0.68, fascia=1.65, overhang=1.35,
            uniform_glass=True, fascia_mat="panel",
        ),
        "Terminal 2": Facade(
            bay=4.9, floor=4.5, glass=0.84, fascia=1.05, overhang=1.55,
            uniform_glass=True, glass_mat="glass_clear", fascia_mat="panel",
        ),
        "Terminal 3": Facade(
            bay=5.6, floor=4.5, glass=0.80, fascia=1.45, overhang=1.95,
            uniform_glass=True, glass_mat="glass_clear", fascia_mat="panel",
        ),
    }
    by_name = {}
    for entry, shape in footprints:
        name, usage = entry["name"], entry["use"]
        by_name[name] = shape
        point = shape.centroid
        if usage == "terminal":
            if name == "Terminal 3":
                # Sweeping clean skylight bands across the continuous graceful T3 wing roof
                skyline = [rectangle(x, 860, 4.2, 108) for x in range(-2514, -2338, 22)]
            else:
                terminal2 = name == "Terminal 2"
                x, z = (-638, 215) if terminal2 else (-1049, 420)
                ridge = LineString([(x - 118, z - 196), (x + 118, z + 196)]).buffer(4.8 if terminal2 else 3.6)
                skyline = [ridge]
            plaques = {
                "Terminal 1": ((-1228, 114), "TERMINAL 1", 25),
                "Terminal 2": ((-573, 244), "TERMINAL 2", 26),
                "Terminal 3": ((-2528, 913), "HANEDA TERMINAL 3", 34),
            }
            building(
                scene, m, name, shape, roofs[name], style=styles[name],
                skyline=skyline, hvac=(name != "Terminal 3"), plaque=plaques[name],
            )
        elif usage == "parking":
            floors = int(entry["levels"])
            parking(scene, m, name, shape, floors, min(entry.get("height", 3.45 * floors), 37))
        elif usage == "tower":
            if "legacy" in name:
                building(
                    scene, m, "Haneda operations block", shape, flat(18.8),
                    style=Facade(bay=5.2, glass=0.64, uniform_glass=True, fascia_mat="panel"),
                )
            else:
                tower(scene, m, name, point.x, point.y, 113, 7.3, 11.8, 12)
        elif usage == "hotel":
            garden = Mesh()
            podium_style = Facade(bay=5.8, floor=4.4, glass=0.74, overhang=1.05,
                                  uniform_glass=True, glass_mat="glass_clear", fascia_mat="panel")
            tower_style = Facade(bay=4.4, floor=3.6, glass=0.58, overhang=0.65,
                                 uniform_glass=True, fascia_mat="panel")
            envelope(garden, m, shape, flat(12.8), podium_style)
            hotels = [shape.intersection(rectangle(-2780, 983, 110, 128)).buffer(-4.0),
                      shape.intersection(rectangle(-2695, 970, 89, 142)).buffer(-3.2)]
            for i, hotel in enumerate(hotels):
                envelope(garden, m, hotel, flat(38.6 - 7 * i), tower_style, ground=12.8)
                if not hotel.is_empty:
                    plant(garden, m, hotel, flat(38.6 - 7 * i), stride=32, spacing=22)
            scene.object(name, garden)
        else:
            y = 17.7 if usage == "hangar" else 11.4
            building(
                scene, m, name, shape, flat(y),
                style=Facade(bay=8.8, glass=0.26, uniform_glass=True, fascia_mat="panel"),
            )

    # Anchor each terminal's boarding bridges strictly to its own footprint to avoid cross-wall picks
    bridge_paths = []
    if "Terminal 1" in by_name:
        t1_gates = [((-1332 + 0.55 * z, z), (-0.87, 0.49)) for z in range(-325, 880, 42)]
        bridge_paths.extend(gate_rows(by_name["Terminal 1"], t1_gates))
    if "Terminal 2" in by_name:
        t2_gates = [((-669 + 0.57 * z, z), (0.85, -0.52)) for z in range(-544, 632, 42)]
        bridge_paths.extend(gate_rows(by_name["Terminal 2"], t2_gates))
    if "Terminal 3" in by_name:
        t3_gates = []
        for z in range(399, 584, 36):
            start = -2398 - (z - 400) * 1.74
            t3_gates.extend((((start - 9, z), (-1, -0.2)), ((start + 78, z), (0.92, 0.38))))
        for z in range(975, 1224, 36):
            t3_gates.append(((-2280 + 0.51 * (z - 1000) + 31, z), (0.94, 0.34)))
        bridge_paths.extend(gate_rows(by_name["Terminal 3"], t3_gates))
    bridges(scene, m, bridge_paths)

    # Grounded T3 landside curb canopies + enclosed glass pedestrian skybridges linking T3↔Garden/P5,
    # T1↔P1/P2, and T2↔P3/P4 (eliminating floating mid-air canopy segments).
    aprons = Mesh()
    pitched_canopy(aprons, m, [(-2554, 832), (-2510, 912), (-2475, 974), (-2452, 1016)], 13.0, 5.4, 7.2, pitch_dir=-1)
    for src, dst, w, fy in (
        ("Terminal 3", "Haneda Airport Garden", 11.0, 6.4),
        ("Terminal 3", "Parking P5", 9.0, 6.2),
        ("Terminal 1", "Parking P1", 8.5, 6.0),
        ("Terminal 1", "Parking P2", 8.5, 6.0),
        ("Terminal 2", "Parking P3", 8.5, 6.0),
        ("Terminal 2", "Parking P4", 8.5, 6.0),
    ):
        if src in by_name and dst in by_name:
            pa, pb = nearest_points(by_name[src].boundary, by_name[dst].boundary)
            if 8.0 < pa.distance(pb) < 160.0:
                skybridge(aprons, m, (pa.x, pa.y), (pb.x, pb.y), w, fy, 4.3)
    scene.object("Haneda Terminal 3 landside canopies", aprons)

    forecourt(scene, m, [box(-2866, 800, -2464, 1090), box(-1104, -40, -614, 624)], [
        (19, [(-2843, 1068), (-2710, 1059), (-2567, 1021), (-2525, 956), (-2593, 821)]),
        (13, [(-1046, 52), (-993, 166), (-908, 306), (-795, 483), (-737, 540)]),
    ])


def naha(scene, m):
    footprints = survey_buildings("roah")
    by_name = {}
    # P2 Naha: differentiate Domestic Atrium (+ smooth wrap-around rounded piers & observation deck),
    # Yuina Terminal Connector (stepped glazed retail link), and International Tropical Wave Hall,
    # plus grounded pitched landside canopies and enclosed skybridges linking P1/P2/P3 garages.
    for entry, shape in footprints:
        name, usage = entry["name"], entry["use"]
        by_name[name] = shape
        point = shape.centroid
        if usage == "terminal":
            if "Domestic" in name:
                dom_mesh = Mesh()
                # Split rounded airside finger piers (x < 1720) from main Domestic Hall (x >= 1718)
                # so the semicircular pier tips use tight bay spacing for continuous smooth glazing!
                pier_style = Facade(
                    bay=3.8, floor=4.4, glass=0.78, base=0.80, fin=0.26, fascia=1.15, overhang=1.45,
                    uniform_glass=True, louver_band=False, glass_mat="glass_clear", fascia_mat="panel",
                )
                hall_style = Facade(
                    bay=4.6, floor=4.5, glass=0.72, base=0.80, fin=0.32, fascia=1.45, overhang=1.75,
                    uniform_glass=True, louver_band=False, glass_mat="glass_clear", fascia_mat="panel",
                )
                piers_part = shape.intersection(box(1555, -1915, 1720.5, -1530))
                hall_part = shape.intersection(box(1719.5, -1915, 1825, -1530))
                envelope(dom_mesh, m, piers_part, flat(11.4), pier_style)
                dom_roof = lambda x, z: 12.6 + 8.4 * dome(x, 1770, 56) * dome(z, -1732, 134)
                dom_skylight = (rectangle(1768, -1732, 13, 185),)
                envelope(dom_mesh, m, hall_part, dom_roof, hall_style, skyline=dom_skylight)
                # Compact screened rooftop equipment units on both rounded finger piers
                screened_penthouse(dom_mesh, m, 1645, -1877, 26, 9, 11.4, 1.5)
                screened_penthouse(dom_mesh, m, 1645, -1564, 26, 9, 11.4, 1.5)
                # Raised 'NAHA AIRPORT' rooftop sign facing airside (-X) and landside (+X)
                rooftop_truss_sign(scene, dom_mesh, 1722, -1732, 13.8, "NAHA AIRPORT", 32, 2.8, tangent=(0, 1))
                rooftop_truss_sign(scene, dom_mesh, 1810, -1732, 13.8, "NAHA AIRPORT", 32, 2.8, tangent=(0, -1))
                scene.object(name, dom_mesh)
            elif "connector" in name:
                # Yuina Inter-Terminal Connector: distinct stepped glazed shopping/check-in pavilion
                conn_roof = lambda x, z: 11.6 + 4.8 * dome(x, 1766, 38) * dome(z, -1992, 86)
                conn_skylight = (rectangle(1766, -1992, 10, 128),)
                building(
                    scene, m, name, shape, conn_roof, skyline=conn_skylight,
                    style=Facade(bay=4.4, floor=4.4, glass=0.82, fascia=1.15, overhang=1.45,
                                 uniform_glass=True, glass_mat="glass_clear", fascia_mat="panel"),
                    hvac=False,
                )
            else:
                # Naha International Terminal: sweeping tropical cantilevered wave roof & deep eaves
                intl_mesh = Mesh()
                intl_roof = lambda x, z: 11.8 + 8.0 * dome(x, 1756, 52) * dome(z, -2195, 118)
                intl_skylight = (rectangle(1756, -2195, 12, 160),)
                envelope(
                    intl_mesh, m, shape, intl_roof,
                    Facade(bay=4.6, floor=4.5, glass=0.78, fascia=1.55, overhang=2.10,
                           uniform_glass=True, glass_mat="glass_clear", fascia_mat="panel"),
                    skyline=intl_skylight,
                )
                rooftop_truss_sign(scene, intl_mesh, 1791, -2195, 13.6, "INTERNATIONAL", 28, 2.6, tangent=(0, -1))
                scene.object(name, intl_mesh)
        elif usage == "parking":
            parking(scene, m, name, shape, 3, 10.25)
        else:
            tower(scene, m, name, point.x, point.y, 64, 8.1, 10.4)

    # Anchor boarding bridges per terminal footprint & along both rounded finger piers
    bridge_paths = []
    if "Naha Domestic Terminal" in by_name:
        dom_s = by_name["Naha Domestic Terminal"]
        dom_gates = [((1722, z), (-1, 0)) for z in range(-1830, -1610, 42)]
        for x in (1592, 1624, 1656, 1690):
            dom_gates.extend((((x, -1908), (0, -1)), ((x, -1847), (0, 1)),
                              ((x, -1597), (0, -1)), ((x, -1531), (0, 1))))
        bridge_paths.extend(gate_rows(dom_s, dom_gates))
    if "Naha terminal connector" in by_name:
        conn_gates = [((1726, z), (-1, 0)) for z in range(-2050, -1920, 44)]
        bridge_paths.extend(gate_rows(by_name["Naha terminal connector"], conn_gates))
    if "Naha International Terminal" in by_name:
        intl_gates = [((1716, z), (-1, 0)) for z in range(-2295, -2085, 44)]
        bridge_paths.extend(gate_rows(by_name["Naha International Terminal"], intl_gates))
    bridges(scene, m, bridge_paths)

    # Grounded pitched landside entrance canopies + enclosed glass pedestrian skybridges to P1/P2/P3
    plaza = Mesh()
    pitched_canopy(plaza, m, [(1802, -2255), (1806, -2100), (1814, -1898), (1822, -1575)], 11.2, 5.0, 6.8, pitch_dir=1)
    for src, dst in (
        ("Naha Domestic Terminal", "Parking P2"),
        ("Naha Domestic Terminal", "Parking P1"),
        ("Naha terminal connector", "Parking P3"),
    ):
        if src in by_name and dst in by_name:
            pa, pb = nearest_points(by_name[src].boundary, by_name[dst].boundary)
            if 6.0 < pa.distance(pb) < 90.0:
                skybridge(plaza, m, (pa.x, pa.y), (pb.x, pb.y), 8.2, 5.4, 4.1)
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
