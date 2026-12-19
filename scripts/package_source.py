"""Build a curated GitHub source archive; never package local data or secrets."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json

ROOT = Path(__file__).resolve().parents[1]
TOP = ('.gitignore', '.dockerignore', '.gitattributes', 'README.md', 'documentation.md',
       'requirements.txt', 'requirements-windows-cuda.lock.txt', 'pytest.ini',
       'compose.yaml', 'settings.example.json', 'setup.ps1', 'start.ps1', 'setup.sh', 'start.sh')


def source_files(root):
    files = [root / name for name in TOP]
    for folder, pattern in [('backend', '*.py'), ('scripts', '*.py'), ('tests', '*.py')]:
        files.extend((root / folder).glob(pattern))
    files.append(root / 'backend/Dockerfile')
    files.extend(root / 'frontend' / name for name in
                 ('Dockerfile', 'nginx.conf', 'package.json', 'package-lock.json',
                  'vite.config.js', 'index.html', 'build-offline.mjs', 'validate-glb.mjs'))
    files.extend(p for p in (root / 'frontend/src').rglob('*') if p.suffix in ('.js', '.css'))
    files.extend(root / 'examples' / name for name in
                 ('GAMUS_DC_03_26.png', 'gcps.example.json',
                  'training-manifest.example.csv', 'evaluation-manifest.example.csv'))
    return sorted(set(files))


def package(root=ROOT):
    settings = json.loads((root / 'settings.example.json').read_text(encoding='utf-8'))
    if settings != dict(OPENTOPOGRAPHY_API_KEY='', ASTRA_DEM_PROVIDER='auto',
                        ASTRA_LLM_ENDPOINT='', ASTRA_LLM_API_KEY='', ASTRA_LLM_MODEL=''):
        raise ValueError('Restore the blank settings.example.json before packaging; use local settings for credentials.')
    paths = source_files(root)
    for path in paths:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'Missing or unsafe source file: {path.name}')
    destination = root / 'dist/ASTRADEPTH-source.zip'
    destination.parent.mkdir(exist_ok=True)
    with ZipFile(destination, 'w', ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, 'ASTRADEPTH/' + path.relative_to(root).as_posix())
    print(f'Packaged {len(paths)} source files: {destination}')
    return destination


if __name__ == '__main__':
    package()
