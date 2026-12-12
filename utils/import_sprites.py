"""Index the optional Pokémon Showdown archive without extracting unrelated files."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from src.sprites import ROOT, catalog


def import_sprites(archive: Path) -> int:
    destination = ROOT / "dataset" / "gen5"
    destination.mkdir(exist_ok=True)
    count = 0
    with ZipFile(archive) as source:
        # Some names differ in hyphenation, e.g. tapu-koko and tapukoko.
        files = {
            (Path(path).parent.name, Path(path).stem.replace("-", "")): path
            for path in source.namelist()
            if path.startswith(("sprites/gen5/", "sprites/gen5-shiny/")) and path.endswith(".png")
        }
        for path in catalog().values():
            name = Path(path).stem
            folder = "gen5-shiny" if name.endswith("_shiny") else "gen5"
            key = name.removesuffix("_shiny").replace("-", "")
            if (folder, key) in files:
                data = source.read(files[folder, key])
                (destination / Path(path).name).write_bytes(data)
                count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local path to Showdown's sprites.zip")
    args = parser.parse_args()
    print(f"Imported {import_sprites(args.archive)} of {len(catalog())} sprites.")
