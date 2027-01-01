"""Build private SKYPORT scenery from msfs-bgl-to-blender's converted folders.

Run from the project root with the converter and its Python dependencies on
PYTHONPATH. Pass the directory containing the extracted packages, followed by
the converter's output directory (one matching subdirectory per package).
This script also needs pyproj and Shapely 2.1 or newer. RJTT and RJFF need
DracoPy and requests for the PLATEAU terminal tiles. For the larger RJTT
GLB, apply glTF Transform meshopt compression with 16-bit positions after export.
"""

import argparse
import copy
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import re
import struct

from msfs2blender import bgl, gltf
import numpy as np
from PIL import Image, ImageOps
from shapely import make_valid, union_all
from shapely.geometry import LineString, Polygon

from config import Projection, load_config
from itami_scenery import (
    add_itami_terminal,
    itami_terminal_footprints,
    trim_itami_pier_mesh,
)
from terminal_scenery import (
    close_facade_feet,
    naha_terminal_outline,
    native_facade_outlines,
    trim_naha_apron_mesh,
)

PACKAGES = {
    "rjff": "rjff-dt",
    "rjbb": "rjbb-kansai-intl",
    "rjoo": "kado_osaka_rjoo",
    "rjtt": "airport-rjtt-haneda-fix",
    "roah": "kaze_kuro-airport-roah-naha",
}


def airport_projection(code, origin):
    if code == "rjoo":
        projection = Projection(
            load_config(Path(__file__).with_name("rjoo-geodata.json"))
        )

        def project(lon, lat):
            return projection.metric(*projection.utm.transform(lon, lat))

        # Use true north at the airport to account for UTM meridian convergence.
        lon, lat = projection.utm.transform(
            projection.x0, projection.y0, direction="INVERSE"
        )
        x, z = project(lon, lat)
        north_x, north_z = project(lon, lat + 0.0001)
        return project, math.atan2(north_x - x, z - north_z)
    if code == "rjff":
        lon0, lat0, east, north, c, s = (
            130.4561492,
            33.5741156,
            92708,
            110915,
            -0.496011,
            0.868316,
        )
    elif code == "rjbb":
        lon0, lat0, east, north, c, s = (
            135.2061511,
            34.4285336,
            91900,
            110930,
            0.7769,
            0.6296,
        )
    else:
        lon0, lat0 = origin["lon"], origin["lat"]
        east, north, c, s = 111320 * math.cos(math.radians(lat0)), 110854, 1, 0

    def project(lon, lat):
        e, n = (lon - lon0) * east, (lat - lat0) * north
        return c * e + s * n, s * e - c * n

    return project, math.atan2(s, c)


def rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def transform(node):
    if "matrix" in node:
        return np.array(node["matrix"]).reshape((4, 4), order="F")
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    quaternion = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion * node.get("scale", (1, 1, 1))
    matrix[:3, 3] = node.get("translation", (0, 0, 0))
    return matrix


class Scene:
    def __init__(self):
        self.data = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}]}
        for key in (
            "bufferViews",
            "accessors",
            "nodes",
            "meshes",
            "materials",
            "images",
            "textures",
        ):
            self.data[key] = []
        self.binary = bytearray()
        self.textures = {}

    def add(self, key, value):
        items = self.data[key]
        items.append(value)
        return len(items) - 1

    def view(self, raw):
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        index = self.add(
            "bufferViews",
            {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(raw)},
        )
        self.binary.extend(raw)
        return index

    def accessor(self, array, bounds=False):
        kind = "SCALAR" if array.ndim == 1 else f"VEC{array.shape[1]}"
        item = {
            "bufferView": self.view(array.tobytes()),
            "type": kind,
            "count": len(array),
            "componentType": 5125 if array.ndim == 1 else 5126,
        }
        if bounds:
            item.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        return self.add("accessors", item)

    def texture(self, path, directx_normal=False):
        key = (path, directx_normal)
        if key not in self.textures:
            with Image.open(path) as image:
                buffer = io.BytesIO()
                if directx_normal:
                    r, g, b = image.convert("RGB").split()
                    image = Image.merge("RGB", (r, ImageOps.invert(g), b))
                image.save(buffer, format="WEBP", quality=93, method=4)
            self.textures[key] = self.webp_texture(buffer.getvalue())
        return self.textures[key]

    def webp_texture(self, data):
        image = self.add("images", {"bufferView": self.view(data), "mimeType": "image/webp"})
        return self.add("textures", {"extensions": {"EXT_texture_webp": {"source": image}}})

    def materials(self, source, textures):
        source_extensions = source["asset"].get("extensions", {})
        directx = (
            source_extensions.get("ASOBO_normal_map_convention", {})
            .get("tangent_space_convention") == "DirectX"
        )
        models = []
        for original in source.get("materials", []):
            extensions = original.get("extensions", {})
            if "ASOBO_material_invisible" in extensions:
                models.append(None)
                continue
            material = copy.deepcopy(original)
            material.pop("extensions", None)
            material.pop("extras", None)
            pbr = material.setdefault("pbrMetallicRoughness", {})
            pbr["metallicFactor"] = min(pbr.get("metallicFactor", 0), 0.55)
            if "ASOBO_material_kitty_glass" in extensions or "ASOBO_material_glass" in extensions:
                # MSFS uses a separate reflection mask. Retain the window frames
                # and tinted panes when rendering without that reflection pass.
                color = pbr.get("baseColorFactor", [1, 1, 1, 1])
                pbr["baseColorFactor"] = [*color[:3], max(color[3], 0.58)]
                pbr["roughnessFactor"] = min(pbr.get("roughnessFactor", 1), 0.34)
            for parent, keys in (
                (material, ("normalTexture", "occlusionTexture", "emissiveTexture")),
                (pbr, ("baseColorTexture", "metallicRoughnessTexture")),
            ):
                for key in keys:
                    if key not in parent:
                        continue
                    props = parent[key]
                    texture = source["textures"][props["index"]]
                    dds = texture.get("extensions", {}).get("MSFT_texture_dds", {})
                    image = source["images"][dds.get("source", texture.get("source"))]
                    uri = image.get("uri", "").replace(chr(92), "/")
                    path = (
                        textures.get(Path(uri).with_suffix(".png").name.casefold())
                        if uri
                        else None
                    )
                    if path is None:
                        del parent[key]
                        continue
                    props["index"] = self.texture(path, directx and key == "normalTexture")
                    props.pop("extensions", None)
            models.append(self.add("materials", material))
        return models

    def mesh(self, label, batches):
        primitives = []
        for material, chunks in batches.items():
            offset = 0
            indices = []
            for points, _, _, _, faces, *_ in chunks:
                indices.append(faces + offset)
                offset += len(points)
            attributes = {}
            for i, attribute in enumerate(
                ("POSITION", "NORMAL", "TEXCOORD_0", "TEXCOORD_1")
            ):
                values = np.concatenate([chunk[i] for chunk in chunks]).astype("<f4")
                if i < 2 or values.any():
                    attributes[attribute] = self.accessor(values, bounds=i == 0)
            if any(len(chunk) > 5 for chunk in chunks):
                colors = np.concatenate([
                    chunk[5] if len(chunk) > 5 else np.ones((len(chunk[0]), 3))
                    for chunk in chunks
                ]).astype("<f4")
                attributes["COLOR_0"] = self.accessor(colors)
            primitive = {
                "attributes": attributes,
                "indices": self.accessor(np.concatenate(indices).astype("<u4")),
            }
            if material is not None:
                primitive["material"] = material
            primitives.append(primitive)
        if not primitives:
            return
        mesh = self.add("meshes", {"name": label, "primitives": primitives})
        node = self.add("nodes", {"name": label, "mesh": mesh})
        self.data["scenes"][0]["nodes"].append(node)

    def write(self, path, metadata):
        self.data["extras"] = metadata
        if self.data["textures"]:
            self.data["extensionsUsed"] = self.data["extensionsRequired"] = [
                "EXT_texture_webp"
            ]
        for key in ("images", "textures"):
            if not self.data[key]:
                del self.data[key]
        self.data["buffers"] = [{"byteLength": len(self.binary)}]
        js = json.dumps(self.data, separators=(",", ":"), allow_nan=False).encode()
        js += b" " * (-len(js) % 4)
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        with path.with_suffix(".tmp").open("wb") as stream:
            stream.write(
                struct.pack(
                    "<4sIII4s",
                    b"glTF",
                    2,
                    28 + len(js) + len(self.binary),
                    len(js),
                    b"JSON",
                )
            )
            stream.write(js)
            stream.write(struct.pack("<I4s", len(self.binary), b"BIN\0"))
            stream.write(self.binary)
        path.with_suffix(".tmp").replace(path)


def placed_geometry(model, matrix):
    j, buf = model

    def visit(index, parent):
        node = j["nodes"][index]
        world = parent @ transform(node)
        axes = world[:3, :3]
        determinant = np.linalg.det(axes)
        if "mesh" in node and abs(determinant) > 1e-12:
            for p in j["meshes"][node["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                a = p["attributes"]
                position = gltf._read(j, buf, a["POSITION"])
                if "indices" in p:
                    idx = gltf._read(j, buf, p["indices"]).ravel().astype(np.uint32)
                    # Several MSFS materials share a single index buffer. Each
                    # draws only its own range of triangles.
                    batch = p.get("extras", {}).get("ASOBO_primitive", {})
                    if "PrimitiveCount" in batch:
                        start = batch.get("StartIndex", 0)
                        end = start + batch["PrimitiveCount"] * 3
                        if end > len(idx):
                            raise ValueError(
                                "MSFS primitive index range exceeds buffer"
                            )
                        idx = idx[start:end] + batch.get("BaseVertexIndex", 0)
                else:
                    idx = np.arange(len(position))
                if not len(idx):
                    continue
                if idx.max() >= len(position) or len(idx) % 3:
                    raise ValueError("Invalid MSFS triangle indices")
                used, idx = np.unique(idx, return_inverse=True)
                xyz = position[used] @ axes.T + world[:3, 3]
                uv = np.zeros((len(xyz), 2), dtype=np.float32)
                normals = (
                    gltf._read(j, buf, a["NORMAL"])[used, :3].astype(np.float32)
                    if "NORMAL" in a
                    else np.tile([0, 1, 0], (len(xyz), 1))
                )
                normals = normals @ np.linalg.inv(axes)
                normals /= np.maximum(
                    np.linalg.norm(normals, axis=1, keepdims=True), 1e-10
                )

                def texcoord(key):
                    if key not in a:
                        return uv
                    tex = gltf._read(j, buf, a[key])[used]
                    if tex.dtype.itemsize == 2:
                        tex = tex.view(np.float16)
                    return tex.astype(np.float32)

                # Compiled MSFS triangles are clockwise. Mirrored transforms
                # reverse that winding before export.
                clockwise = "ASOBO_primitive" in p.get("extras", {})
                if clockwise != (determinant < 0):
                    idx = idx.reshape(-1, 3)[:, [0, 2, 1]].ravel()
                yield p.get("material"), (
                    xyz,
                    normals,
                    texcoord("TEXCOORD_0"),
                    texcoord("TEXCOORD_1"),
                    idx,
                )
        for child in node.get("children", []):
            yield from visit(child, world)

    for index in j["scenes"][j.get("scene", 0)]["nodes"]:
        yield from visit(index, matrix)


def runway_and_taxiways(folder, project):
    designators = ["", "L", "R", "C", "W", "A", "B"]
    runways, taxiways = [], []
    for path in folder.rglob("*"):
        if path.suffix.lower() != ".bgl":
            continue
        raw = path.read_bytes()
        if not bgl.is_bgl(raw):
            continue
        for kind, sections in bgl.sections(raw):
            if kind != bgl.SECTION_AIRPORT:
                continue
            for _, _, offset, size in sections:
                end = offset + size
                while offset + 6 <= end:
                    ident, count = struct.unpack_from("<HI", raw, offset)
                    if not 6 <= count <= end - offset:
                        break
                    if ident == bgl.REC_AIRPORT:
                        taxi_points, taxi_paths = [], []
                        pos = offset + 0x44
                        while pos + 6 <= offset + count:
                            tag, length = struct.unpack_from("<HI", raw, pos)
                            if not 6 <= length <= offset + count - pos:
                                break
                            rec = raw[pos : pos + length]
                            if tag == bgl.REC_RUNWAY and length >= 44:
                                a, da, b, db = rec[8:12]
                                lon, lat, _ = struct.unpack_from("<IIi", rec, 20)
                                meters, width, heading = struct.unpack_from(
                                    "<fff", rec, 32
                                )
                                names = [
                                    f"{a:02}{designators[da]}",
                                    f"{b:02}{designators[db]}",
                                ]
                                runways.append(
                                    {
                                        "center": project(bgl.lon(lon), bgl.lat(lat)),
                                        "length": meters,
                                        "width": width,
                                        "heading": heading,
                                        "names": names,
                                    }
                                )
                            if tag == 0x1A:
                                for k in range(8, length - 11, 12):
                                    lon, lat = struct.unpack_from("<II", rec, k + 4)
                                    taxi_points.append(
                                        project(bgl.lon(lon), bgl.lat(lat))
                                    )
                            if tag == 0xD4:
                                k = 8
                                while k + 48 <= length:
                                    start, legacy = struct.unpack_from("<HH", rec, k)
                                    typ = rec[k + 4] & 15
                                    width = struct.unpack_from("<f", rec, k + 8)[0]
                                    target = struct.unpack_from("<H", rec, k + 46)[0]
                                    if typ in (1, 4, 5) and 3 <= width <= 90:
                                        taxi_paths.append(
                                            (
                                                start,
                                                target if target else legacy & 4095,
                                                width,
                                                bool(rec[k + 6] & 1),
                                            )
                                        )
                                    materials = rec[k + 44]
                                    k += 48 + 44 * materials
                            pos += length
                        taxiways.extend(
                            [taxi_points[a], taxi_points[b], width, centerline]
                            for a, b, width, centerline in taxi_paths
                            if a != b and a < len(taxi_points) and b < len(taxi_points)
                        )
                    offset += count
    return runways, taxiways


def preview_pavement(layout, project, runways, taxiways):
    origin = layout["origin"]
    east = 111320 * math.cos(math.radians(origin["lat"]))
    paved = []
    for airport in layout["airports"]:
        for area in airport["areas"]:
            color = area["color"]
            if (
                not color
                or not 35 <= sum(color) / 3 <= 205
                or max(color) - min(color) > 40
            ):
                continue
            points = [
                project(origin["lon"] + x / east, origin["lat"] + y / 110574)
                for x, y in area["v"]
            ]
            if len(points) < 3 or any(max(abs(x), abs(z)) > 14000 for x, z in points):
                continue
            shape = Polygon(points)
            if shape.area >= 300:
                paved.append(make_valid(shape))
    strips = []
    for runway in runways:
        x, z = runway["center"]
        h = math.radians(runway["heading"])
        dx = math.sin(h) * runway["length"] / 2
        dz = -math.cos(h) * runway["length"] / 2
        strips.append(
            LineString([(x - dx, z - dz), (x + dx, z + dz)]).buffer(
                runway["width"] / 2, cap_style="flat"
            )
        )
    lanes = [
        LineString([a, b]).buffer(width / 2)
        for a, b, width, _ in taxiways
        if math.dist(a, b) <= 500
    ]
    aprons = union_all(paved)
    land = union_all([aprons, *strips, *lanes]).buffer(88).simplify(4)

    def outlines(geometry, minimum):
        parts = (geometry,) if geometry.geom_type == "Polygon" else geometry.geoms
        return [
            [[round(x, 1), round(z, 1)] for x, z in part.exterior.coords[:-1]]
            for part in parts
            if part.geom_type == "Polygon" and part.area >= minimum
        ]

    return outlines(land, 4000), outlines(aprons.simplify(2), 300)


def convert_airport(code, source, converted, destination, plateau_cache=None):
    layout = json.loads((converted / "layout.json").read_text())
    runway = next(
        (r for airport in layout["airports"] for r in airport["runways"]), None
    )
    origin = runway or layout["origin"]
    project, bearing = airport_projection(code, origin)
    library = {}
    for path in source.rglob("*"):
        if path.suffix.lower() == ".bgl":
            data = path.read_bytes()
            if bgl.is_bgl(data):
                library.update(bgl.model_library(data))
    textures = {
        path.name.casefold(): path for path in (converted / "textures").glob("*.png")
    }
    scene, models = Scene(), {}
    itami_piers, itami_bridges, itami_core = (
        itami_terminal_footprints(
            Path(__file__).resolve().parents[2] / "public" / "itm" / "airport.json"
        )
        if code == "rjoo"
        else ({}, None, None)
    )
    naha_outline = naha_terminal_outline().buffer(7) if code == "roah" else None
    facade_outlines = native_facade_outlines(code)
    count = 0
    for o in layout["objects"]:
        guid = o["guid"]
        spec = library.get(guid)
        if not spec or not spec["lods"]:
            continue
        name = spec["name"]
        # MSFS-specific animated displays and light-only nodes do not render as scenery in Three.js.
        if re.search(
            r"vd[sg]{2}|-light-|^rjtt-ad|-collision|^rjtt-fix-test$",
            name,
            re.IGNORECASE,
        ):
            continue
        if guid not in models:
            model = gltf.split_glb(spec["lods"][0])
            models[guid] = (model, scene.materials(model[0], textures))
        model, materials = models[guid]
        x, z = project(o["lon"], o["lat"])
        y = o["alt"] if o["flags"] & 1 else o["alt"] - origin["alt"]
        pitch, bank, heading = map(math.radians, (o["pitch"], o["bank"], o["hdg"]))
        matrix = np.eye(4)
        matrix[:3, :3] = (
            rotation("y", math.pi - heading - bearing)
            @ rotation("x", pitch)
            @ rotation("z", -bank)
            * (o["scale"] or 1)
        )
        matrix[:3, 3] = (x, y, z)
        batches = defaultdict(list)
        piers = itami_piers.get(name)
        for mid, mesh in placed_geometry(model, matrix):
            if mid is None or materials[mid] is not None:
                if piers:
                    mesh = trim_itami_pier_mesh(mesh, piers, itami_bridges)
                if naha_outline is not None and name == "h044_terminal":
                    mesh = trim_naha_apron_mesh(mesh, naha_outline)
                if not len(mesh[-1]):
                    continue
                batches[materials[mid] if mid is not None else None].append(mesh)
        if not batches:
            continue
        if name in facade_outlines:
            close_facade_feet(batches, facade_outlines[name], scene.data["materials"])
        scene.mesh(name, batches)
        count += 1
    if not count:
        raise ValueError(f"{code}: no local geometry")
    if itami_piers:
        add_itami_terminal(scene, textures, itami_piers, itami_core)
    finishes = None
    if code == "rjff":
        from fukuoka_scenery import add_international_extension, international_materials

        finishes = international_materials(scene)
        add_international_extension(scene, finishes)
    if code in {"rjtt", "rjff"}:
        from plateau_terminals import append_plateau_terminals

        append_plateau_terminals(
            scene, code, project, plateau_cache or converted.parent / "plateau-tiles", finishes
        )
    scene.write(destination / f"{code}.glb", {"placements": count})
    if code in {"rjtt", "roah"}:
        runways, taxiways = runway_and_taxiways(source, project)
        if len(runways) != (4 if code == "rjtt" else 2):
            raise ValueError(f"{code}: unexpected runway count: {len(runways)}")
        write_preview(destination, code, layout, project, runways, taxiways)
        print(f"{code}: {len(runways)} runways, {len(taxiways)} taxiways")
    print(f"{code}: {count} custom objects")


def write_preview(destination, code, layout, project, runways, taxiways):
    land, aprons = preview_pavement(layout, project, runways, taxiways)
    if code == "rjtt":
        shoreline = Path(__file__).with_name("terminal-footprints") / "rjtt-land.json"
        land = json.loads(shoreline.read_text())["outlines"]
    data = {"runways": runways, "taxiways": taxiways, "land": land, "aprons": aprons}
    (destination / f"{code}.json").write_text(json.dumps(data, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("airports", nargs="*", metavar="ICAO")
    parser.add_argument("--plateau-cache", type=Path)
    args = parser.parse_args()
    if any(code not in PACKAGES for code in args.airports):
        parser.error(f"available airports: {', '.join(PACKAGES)}")
    output = Path(__file__).resolve().parents[2] / "public" / "local-scenery"
    output.mkdir(parents=True, exist_ok=True)
    for code in args.airports or PACKAGES:
        package = PACKAGES[code]
        convert_airport(
            code, args.packages / package, args.converted / package, output, args.plateau_cache
        )


if __name__ == "__main__":
    main()
