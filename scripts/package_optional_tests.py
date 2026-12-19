"""Check the reference split and package the verified advanced-options fixtures."""
import json
import zipfile
from pathlib import Path
import rasterio

root=Path(__file__).resolve().parents[1]
pack=root/'examples/optional-tests'
checks=json.loads((pack/'verification.json').read_text())
assert len(checks)==13 and all(x['passed'] for x in checks)
for name in ['washington_urban','rock_creek_woodland']:
    points=json.loads((pack/'gcps'/f'{name}_lidar_NAVD88.json').read_text())
    with rasterio.open(pack/'references'/f'{name}_heldout_DSM_NAVD88.tif') as reference:
        mask=reference.read(1,masked=True).mask
        assert all(mask[p['row'],p['col']] for p in points), 'Anchor leaked into validation region'
        assert reference.units[0]=='m'
archive=root/'examples/ASTRADEPTH-optional-tests.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as out:
    out.write(root/'documentation.md','documentation.md')
    for path in sorted(pack.rglob('*')):
        if path.is_file():out.write(path,Path('optional-tests')/path.relative_to(pack))
with zipfile.ZipFile(archive) as out:
    assert out.testzip() is None
print(archive)
print(f'{archive.stat().st_size/1024/1024:.2f} MiB; {len(checks)} expected outcomes verified; no anchor pixels in held-out reference.')
