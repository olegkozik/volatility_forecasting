"""One-time migration of the original repository's data directory layout.

Run from the repository root after extracting the history CSV update:
    python migrate_data_layout.py

Market CSVs are moved, never copied, so large files are not duplicated.
Existing ``import data`` users keep working via the package re-export.
"""

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
MARKET_DIR = DATA_DIR / 'market_data'


def replace_literal(path: Path, old: str, new: str) -> None:
    source = path.read_text(encoding='utf-8')
    if old in source:
        path.write_text(source.replace(old, new), encoding='utf-8')
    elif new not in source:
        raise ValueError(f'{path}: expected path expression not found')


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    MARKET_DIR.mkdir(exist_ok=True)
    (DATA_DIR / 'predictions').mkdir(exist_ok=True)

    original_module = ROOT / 'data.py'
    moved_module = DATA_DIR / 'data.py'
    if original_module.exists() and moved_module.exists():
        raise FileExistsError(f'Both {original_module} and {moved_module} exist; resolve manually')
    if original_module.exists():
        shutil.move(str(original_module), str(moved_module))
    elif not moved_module.exists():
        raise FileNotFoundError(f'Cannot locate original {original_module} or moved {moved_module}')

    # Move original market data files and symbol subdirectories. This is an
    # on-filesystem rename when source and destination share a filesystem.
    original_market = ROOT / 'market_data'
    if original_market.exists():
        for item in original_market.iterdir():
            destination = MARKET_DIR / item.name
            if destination.exists():
                raise FileExistsError(f'Refusing to overwrite {destination}')
            shutil.move(str(item), str(destination))
        original_market.rmdir()

    replace_literal(
        moved_module,
        "config.ROOT / 'market_data'",
        "config.ROOT / 'data' / 'market_data'",
    )
    replace_literal(
        ROOT / 'figures.py',
        "ROOT / 'market_data'",
        "ROOT / 'data' / 'market_data'",
    )

    # Re-export the original Data API so `import data; data.Data(...)` in
    # existing main.py remains valid automatically.
    init = DATA_DIR / '__init__.py'
    if not init.exists():
        init.write_text('from .data import Data, RestartException\n', encoding='utf-8')

    print(f'Migrated data module: {moved_module}')
    print(f'Market data: {MARKET_DIR}')
    print(f'Hourly CSV: {DATA_DIR / "predictions"}')


if __name__ == '__main__':
    main()
