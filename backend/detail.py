"""Overlap-blended local inference registered to a whole-image relative prediction."""
import numpy as np


def starts(length, size, overlap):
    return sorted(set([*range(0, max(1, length-size+1), size-overlap), max(0, length-size)]))


def multiscale(rgb, infer, tile_size=768, overlap=192):
    global_depth = infer(rgb)
    h, w = global_depth.shape
    if max(h, w) <= tile_size:
        return global_depth, {'tiles': 0, 'rejected_tiles': 0}
    total = global_depth.astype('float64') * .35
    weight = np.full((h, w), .35, dtype='float64')
    count = rejected = 0
    for y in starts(h, tile_size, overlap):
        for x in starts(w, tile_size, overlap):
            tile = rgb[y:y+tile_size, x:x+tile_size]
            local = infer(tile)
            target = global_depth[y:y+tile_size, x:x+tile_size]
            a, b = local[::8, ::8].ravel(), target[::8, ::8].ravel()
            # Stable positive alignment; reject flipped/degenerate local geometry.
            ac, bc = a-a.mean(), b-b.mean()
            denom = float(ac@ac)
            scale = float(ac@bc)/max(denom, 1e-9)
            corr = float(ac@bc)/max(float(np.linalg.norm(ac)*np.linalg.norm(bc)), 1e-9)
            count += 1
            if denom < 1e-8 or scale <= 0 or corr < .25:
                rejected += 1
                continue
            aligned = scale*local + float(b.mean()-scale*a.mean())
            th, tw = local.shape
            taper = np.outer(np.hanning(th+2)[1:-1], np.hanning(tw+2)[1:-1])
            total[y:y+th, x:x+tw] += taper*aligned
            weight[y:y+th, x:x+tw] += taper
    return (total/weight).astype('float32'), {'tiles': count, 'rejected_tiles': rejected}
