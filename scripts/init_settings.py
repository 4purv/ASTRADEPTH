"""Create local directories and blank settings without replacing credentials."""
from pathlib import Path


def initialize(root):
    for name in ('jobs', 'dem', 'models', 'gamus'):
        (root / 'data' / name).mkdir(parents=True, exist_ok=True)
    settings = root / 'data/settings.local.json'
    try:
        with settings.open('x', encoding='utf-8') as target:
            target.write((root / 'settings.example.json').read_text(encoding='utf-8'))
    except FileExistsError:
        pass


if __name__ == '__main__':
    initialize(Path(__file__).resolve().parents[1])
    print('Local directories ready; existing settings preserved.')
