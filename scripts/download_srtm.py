"""Cache SRTM-derived Mapzen/Tilezen HGT tiles for an explicit study area."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import urllib.request


def tile_names(bounds):
    west, south, east, north = bounds
    if not (-180 <= west < east <= 180 and -56 <= south < north <= 60):
        raise ValueError('Use west south east north within SRTM latitude coverage (-56 to 60). Split dateline-crossing areas.')
    tiles = [(lat, lon) for lat in range(math.floor(south), math.ceil(north)) for lon in range(math.floor(west), math.ceil(east))]
    if len(tiles)>16:
        raise ValueError('Download at most 16 tiles per request. Use a smaller bounding box.')
    return [f'{"N" if lat>=0 else "S"}{abs(lat):02d}{"E" if lon>=0 else "W"}{abs(lon):03d}.hgt' for lat,lon in tiles]


def download(bounds, output):
    names = tile_names(bounds)
    output.mkdir(parents=True, exist_ok=True)
    for name in names:
        ns=name[:3]
        dest=output/name
        if dest.exists() and dest.stat().st_size in (1201**2*2,3601**2*2):
            print(f'Already cached: {name}');continue
        url=f'https://s3.amazonaws.com/elevation-tiles-prod/skadi/{ns}/{name}.gz'
        print(f'Downloading {url}', flush=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            compressed=response.read(40_000_001)
            if len(compressed)>40_000_000: raise ValueError('DEM response exceeds size limit')
            data=gzip.decompress(compressed)
            sources=response.headers.get('X-Imagery-Sources','Not supplied by provider')
        size=int(math.sqrt(len(data)/2))
        if size not in (1201,3601) or size*size*2 != len(data):
            raise ValueError('Unexpected HGT tile dimensions')
        temporary=dest.with_suffix('.hgt.part')
        temporary.write_bytes(data)
        temporary.replace(dest)
        (output/(name+'.json')).write_text(json.dumps(dict(url=url, dimension=size,
            provider='Mapzen/Tilezen terrain tiles on AWS; SRTM-derived/multi-source, not a certified NASA original',
            source_header=sources, sha256=hashlib.sha256(data).hexdigest(),
            attribution='NASA/USGS SRTM and Mapzen/Tilezen; see https://github.com/tilezen/joerd/blob/master/docs/attribution.md',
            vertical_datum='Confirm regional source datum; SRTM uses EGM96'),indent=2))
        print(f'Saved {name}: {size} x {size}', flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bbox',nargs=4,type=float,required=True,metavar=('WEST','SOUTH','EAST','NORTH'))
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'data/dem')
    args=parser.parse_args();download(args.bbox,args.output)
