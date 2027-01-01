"""Import selected PLATEAU buildings with their original faces and embedded textures."""

from collections import defaultdict
import json
from pathlib import Path
from struct import unpack

import DracoPy
import numpy as np
from pyproj import Transformer

from plateau import fetch

ECEF = Transformer.from_crs(4978, 4979, always_xy=True)


def tile_bytes(cache, url):
    name = url.rsplit("/", 1)[-1]
    if not name.endswith(".b3dm"):
        raise ValueError(f"Expected a PLATEAU B3DM tile, got {name}")
    path = cache / name
    if not path.exists():
        content = fetch(url)
        if content[:4] != b"b3dm" or len(content) != unpack("<I", content[8:12])[0]:
            raise ValueError(f"Invalid PLATEAU tile at {url}")
        path.write_bytes(content)
    return path.read_bytes()


def append_plateau_terminals(scene, code, project, cache, finishes=None):
    from msfs2blender import gltf

    assets = json.loads(Path(__file__).with_name("plateau-terminals.json").read_text())[code]
    cache = cache / code
    cache.mkdir(parents=True, exist_ok=True)
    for tile in assets["tiles"]:
        raw = tile_bytes(cache, tile["url"])
        feature_json, feature_bin, batch_json, batch_bin = unpack("<4I", raw[12:28])
        table = 28 + feature_json + feature_bin
        batch = json.loads(raw[table : table + batch_json])
        document, binary = gltf.split_glb(raw[table + batch_json + batch_bin :])
        ids = batch["gml_id"]
        names = {ids.index(key): name for key, name in tile["buildings"].items()}
        batches = {key: defaultdict(list) for key in names}
        center = np.array(document["extensions"]["CESIUM_RTC"]["center"])

        def local(ecef):
            lon, lat, elev = ECEF.transform(*ecef.T)
            x, z = project(lon, lat)
            return np.stack((x, elev - assets["groundHeight"], z), axis=1)

        # Approximate the local Jacobian over each small tile for the normals.
        gradient = local(center + np.eye(3)) - local(center[None, :])
        normal_transform = np.linalg.inv(gradient).T
        materials = {}
        textures = {}
        for mesh in document["meshes"]:
            for primitive in mesh["primitives"]:
                draco = primitive["extensions"]["KHR_draco_mesh_compression"]
                attrs = draco["attributes"]
                geometry = DracoPy.decode(buffer_view(document, binary, draco["bufferView"]))
                data = {a["unique_id"]: a["data"] for a in geometry.attributes}
                object_ids = data[attrs["_BATCHID"]].ravel()
                if not np.isin(object_ids, list(names)).any():
                    continue
                faces = geometry.faces
                groups = object_ids[faces[:, 0]]
                position = local(as_ecef(data[attrs["POSITION"]]) + center)
                normals = as_ecef(data[attrs["NORMAL"]]) @ normal_transform
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
                uv = data[attrs["TEXCOORD_0"]] if "TEXCOORD_0" in attrs else np.zeros(
                    (len(position), 2), dtype=np.float32
                )
                colors = data[attrs["COLOR_0"]] if "COLOR_0" in attrs else None
                if colors is not None and np.issubdtype(colors.dtype, np.integer):
                    colors = colors / np.iinfo(colors.dtype).max

                material_key = primitive["material"]
                if finishes is None and material_key not in materials:
                    materials[material_key] = append_material(
                        scene, document, binary, material_key, textures
                    )
                for key in names:
                    indices = faces[groups == key]
                    if len(indices) and finishes is not None:
                        from fukuoka_scenery import finish_survey_faces

                        finish_survey_faces(batches[key], finishes, position, normals, indices)
                    elif len(indices):
                        used, packed = np.unique(indices.ravel(), return_inverse=True)
                        chunks = (
                            position[used], normals[used], uv[used],
                            np.zeros((len(used), 2), dtype=np.float32), packed,
                        )
                        if colors is not None:
                            chunks = (*chunks, colors[used, :3])
                        batches[key][materials[material_key]].append(chunks)

        for key, name in names.items():
            if not batches[key]:
                raise ValueError(f"Missing geometry in {tile['url']} for {name}")
            scene.mesh(name, batches[key])


def buffer_view(document, binary, index):
    view = document["bufferViews"][index]
    start = view.get("byteOffset", 0)
    return binary[start : start + view["byteLength"]]


def as_ecef(values):
    return values[:, [0, 2, 1]] * [1, -1, 1]


def append_material(scene, document, binary, index, textures):
    source = document["materials"][index]
    pbr = dict(source.get("pbrMetallicRoughness", {}))
    if "baseColorTexture" in pbr:
        source_index = pbr["baseColorTexture"]["index"]
        if source_index not in textures:
            texture = document["textures"][source_index]
            image_index = texture["extensions"]["EXT_texture_webp"]["source"]
            image = document["images"][image_index]
            textures[source_index] = scene.webp_texture(
                buffer_view(document, binary, image["bufferView"])
            )
        pbr["baseColorTexture"] = {
            **pbr["baseColorTexture"], "index": textures[source_index],
        }
    return scene.add("materials", {**source, "pbrMetallicRoughness": pbr})
