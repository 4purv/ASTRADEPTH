"""Textured binary glTF export from the exact displayed preview mesh."""
import json
import struct
import numpy as np


def textured_glb(mesh, texture, relief=1.0):
    positions = np.asarray(mesh['positions'], dtype='<f4').reshape(-1, 3).copy()
    normals = np.asarray(mesh['normals'], dtype='<f4').reshape(-1, 3).copy()
    positions[:, 1] *= relief
    metric = mesh['horizontal_units'] == 'metres'
    if metric:
        positions /= mesh['display_scale']
    normals[:, 1] /= relief
    normals[np.linalg.norm(normals,axis=1)<1e-8] = [0,1,0]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    # Babylon's left-handed scene -> glTF right-handed geometry.
    positions[:, 2] *= -1
    normals[:, 2] *= -1
    indices = np.asarray(mesh['indices'], dtype='<u4').reshape(-1, 3)[:, [0, 2, 1]].copy()
    uv = np.asarray(mesh['uvs'], dtype='<f4').reshape(-1, 2)
    payload = bytearray(); views = []; accessors = []
    def view(data, target=None):
        while len(payload) % 4: payload.append(0)
        entry = {'buffer': 0, 'byteOffset': len(payload), 'byteLength': len(data)}
        if target: entry['target'] = target
        views.append(entry); payload.extend(data)
        return len(views)-1
    for a, typ, component, target in [(positions, 'VEC3', 5126, 34962), (normals, 'VEC3', 5126, 34962),
                                      (uv, 'VEC2', 5126, 34962), (indices.reshape(-1), 'SCALAR', 5125, 34963)]:
        entry = dict(bufferView=view(a.tobytes(), target), componentType=component, count=len(a), type=typ)
        if len(accessors) == 0: entry.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
        accessors.append(entry)
    texture_view = view(texture)
    doc = dict(asset={'version': '2.0', 'generator': 'ASTRADEPTH'}, scene=0,
        scenes=[{'nodes': [0]}], nodes=[{'mesh': 0, 'name': 'Textured elevation surface'}],
        meshes=[{'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1, 'TEXCOORD_0': 2}, 'indices': 3, 'material': 0}]}],
        materials=[{'name': 'Original RGB texture', 'doubleSided': True, 'alphaMode': 'MASK',
                    'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0, 'roughnessFactor': 1}}],
        textures=[{'source': 0, 'sampler': 0}], images=[{'bufferView': texture_view, 'mimeType': 'image/png'}],
        samplers=[{'magFilter': 9729, 'minFilter': 9729, 'wrapS': 33071, 'wrapT': 33071}],
        accessors=accessors, bufferViews=views, buffers=[{'byteLength': len(payload)}],
        extras={'coordinate_units': 'metres around local origin' if metric else 'arbitrary relative display scale; not physical metres', 'display_scale_per_source_unit': mesh['display_scale'],
                'relative_display_boost': mesh['relative_display_boost'], 'relief': relief,
                'origin_elevation': mesh['origin_elevation'],
                'note': 'Exact preview geometry and RGB texture. Lighting varies by glTF viewer. Use elevation TIFF for analysis.'})
    encoded = json.dumps(doc, separators=(',', ':'), allow_nan=False).encode()
    encoded += b' ' * (-len(encoded) % 4)
    payload.extend(b'\0' * (-len(payload) % 4))
    return (struct.pack('<III', 0x46546c67, 2, 12+8+len(encoded)+8+len(payload)) +
            struct.pack('<II', len(encoded), 0x4e4f534a) + encoded +
            struct.pack('<II', len(payload), 0x004e4942) + payload)
