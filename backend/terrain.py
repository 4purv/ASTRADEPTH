import numpy as np
from PIL import Image
from .raster import local_coordinates


def build_terrain(values, scene, slope, out, write_texture=True):
    h, w = scene.shape
    rows = np.unique(np.linspace(0, h-1, min(h, 180)).astype(int))
    cols = np.unique(np.linspace(0, w-1, min(w, 180)).astype(int))
    rr, cc = np.meshgrid(rows, cols, indexing='ij')
    x, z = local_coordinates(scene, rr, cc)
    x, z = np.asarray(x), np.asarray(z)
    width, depth = float(np.ptp(x)), float(np.ptp(z))
    origin = float(np.nanmin(values))
    display_scale = 1200/max(width, depth, 1)
    heights = values[rr, cc]
    valid = np.isfinite(heights) & scene.valid[rr, cc]
    y = np.where(valid, heights-origin, 0)
    relative_boost = max(width, depth)*.08 if not scene.crs else 1
    positions = np.stack(((x-(x.max()+x.min())/2)*display_scale,
                          y*display_scale*relative_boost,
                          (z-(z.max()+z.min())/2)*display_scale), axis=-1).reshape(-1, 3)
    ids = np.arange(rr.size).reshape(rr.shape)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    faces = np.stack((np.stack((a, c, b), -1), np.stack((b, c, d), -1)), -2).reshape(-1, 3)
    faces = faces[valid.ravel()[faces].all(axis=1)]
    if not len(faces):
        raise ValueError('Not enough adjacent valid pixels to create a terrain mesh.')
    # Orient upward even for rotated or flipped rasters.
    cross = np.cross(positions[faces[:, 1]]-positions[faces[:, 0]], positions[faces[:, 2]]-positions[faces[:, 0]])
    flip = cross[:, 1] < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    cross[flip] *= -1
    normals = np.zeros_like(positions)
    for i in range(3):
        np.add.at(normals, faces[:, i], cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    # UVs refer to pixel centers; texture uploaded with invertY=false.
    uvs = np.stack(((cc+.5)/w, (rr+.5)/h), -1).reshape(-1, 2)
    rgba = np.concatenate((scene.rgb, (scene.valid*255).astype('uint8')[..., None]), axis=2)
    texture = Image.fromarray(rgba)
    texture.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    if write_texture:
        texture.save(out / 'texture.png')
    def nullable(a):
        return [float(v) if np.isfinite(v) else None for v in a.ravel()]
    return dict(positions=positions.round(5).ravel().tolist(), indices=faces.ravel().tolist(),
                normals=normals.round(5).ravel().tolist(), uvs=uvs.ravel().tolist(),
                heights=nullable(heights), slopes=nullable(slope[rr, cc]) if slope is not None else None,
                rows=rr.ravel().tolist(), cols=cc.ravel().tolist(),
                origin_elevation=origin, horizontal_units='metres' if scene.crs else 'pixels',
                extent=[width, depth], display_scale=display_scale,
                relative_display_boost=relative_boost, vertices=len(positions))
