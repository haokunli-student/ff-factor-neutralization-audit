"""Data fetching and schema validation stubs for public factor series."""

from pathlib import Path


def fetch_public_factors(out_dir: Path) -> Path:
    """Fetch and cache public factor data locally (placeholder).

    Implement Ken French Data Library download + date/missingness checks here.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError("Implement public factor download & schema validation.")


if __name__ == "__main__":
    fetch_public_factors(Path("data"))
