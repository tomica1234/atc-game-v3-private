"""Small GLB writer for the original airport buildings. Coordinates are metres, Y up."""

from collections import defaultdict
from io import BytesIO
import json
from struct import pack

import numpy as np


def linear_color(srgb):
    rgb = (int(srgb[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]


class AirportScene:
    def __init__(self):
        self.document = {"asset": {"version": "2.0", "generator": "SKYPORT airport modeling"}}
        for key in ("nodes", "meshes", "materials", "images", "textures", "accessors", "bufferViews"):
            self.document[key] = []
        self.binary = bytearray()

    def add(self, key, value):
        target = self.document[key]
        target.append(value)
        return len(target) - 1

    def view(self, data, target=None):
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        view = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.binary.extend(data)
        return self.add("bufferViews", view)

    def accessor(self, values, kind, component, target, bounds=False):
        description = {
            "bufferView": self.view(values.tobytes(), target), "componentType": component,
            "type": kind, "count": len(values),
        }
        if bounds:
            description.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        return self.add("accessors", description)

    def material(self, name, color, roughness=0.65, metalness=0, image=None, light=None):
        pbr = {
            "baseColorFactor": [*linear_color(color), 1],
            "roughnessFactor": roughness,
            "metallicFactor": metalness,
        }
        if image is not None:
            data = BytesIO()
            image.save(data, format="PNG", optimize=True)
            index = self.add("images", {"bufferView": self.view(data.getvalue()), "mimeType": "image/png"})
            pbr["baseColorTexture"] = {"index": self.add("textures", {"source": index})}
        material = {"name": name, "pbrMetallicRoughness": pbr}
        if light is not None:
            material["emissiveFactor"] = linear_color(light)
        return self.add("materials", material)

    def object(self, name, batch):
        primitives = []
        for material, entries in batch.triangles.items():
            # Deduplicate full vertices, retaining hard normals and texture seams.
            unique, indexed = np.unique(np.array(entries, dtype="<f4"), axis=0, return_inverse=True)
            small = len(unique) <= 65535
            indices = indexed.ravel().astype("<u2" if small else "<u4")
            attributes = {
                "POSITION": self.accessor(unique[:, :3], "VEC3", 5126, 34962, True),
                "NORMAL": self.accessor(unique[:, 3:6], "VEC3", 5126, 34962),
            }
            if "baseColorTexture" in self.document["materials"][material]["pbrMetallicRoughness"]:
                attributes["TEXCOORD_0"] = self.accessor(unique[:, 6:8], "VEC2", 5126, 34962)
            primitives.append({
                "attributes": attributes, "material": material,
                "indices": self.accessor(indices, "SCALAR", 5123 if small else 5125, 34963),
            })
        if not primitives:
            raise ValueError(f"No geometry for {name}")
        mesh = self.add("meshes", {"name": name, "primitives": primitives})
        self.add("nodes", {"name": name, "mesh": mesh})

    def write(self, path, metadata):
        document = self.document
        document["scene"] = 0
        document["scenes"] = [{"nodes": list(range(len(document["nodes"])))}]
        document["extras"] = metadata
        document["buffers"] = [{"byteLength": len(self.binary)}]
        data = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
        data += b" " * (-len(data) % 4)
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as output:
            output.write(pack("<4sIII4s", b"glTF", 2, len(data) + len(self.binary) + 28, len(data), b"JSON"))
            output.write(data)
            output.write(pack("<I4s", len(self.binary), b"BIN\0"))
            output.write(self.binary)
        tmp.replace(path)


class Mesh:
    def __init__(self):
        self.triangles = defaultdict(list)

    def face(self, material, points, uv=None, normals=None):
        if normals is None:
            # Faces are wound counterclockwise as seen from outside.
            a, b, c = points[:3]
            u = [b[i] - a[i] for i in range(3)]
            v = [c[i] - a[i] for i in range(3)]
            cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            length = sum(x * x for x in cross) ** 0.5
            if length < 1e-8:
                return
            normals = [tuple(x / length for x in cross)] * len(points)
        uv = uv if uv is not None else [(0, 0)] * len(points)
        rows = [(*p, *n, *t) for p, n, t in zip(points, normals, uv, strict=True)]
        for i in range(1, len(rows) - 1):
            self.triangles[material].extend((rows[0], rows[i], rows[i + 1]))

    def wall(self, material, a, b, ya, yb, top_a, top_b, uv=None):
        self.face(material, [(a[0], ya, a[1]), (a[0], top_a, a[1]),
                             (b[0], top_b, b[1]), (b[0], yb, b[1])], uv)

    def box(self, material, x, z, width, depth, base, height, tangent=(1, 0)):
        tx, tz = tangent
        points = [(x + tx * u - tz * v, z + tz * u + tx * v)
                  for u, v in ((-width / 2, -depth / 2), (width / 2, -depth / 2),
                               (width / 2, depth / 2), (-width / 2, depth / 2))]
        top = base + height
        for a, b in zip(points, points[1:] + points[:1]):
            self.wall(material, a, b, base, base, top, top)
        self.face(material, [(a, top, b) for a, b in reversed(points)])
        self.face(material, [(a, base, b) for a, b in points])
