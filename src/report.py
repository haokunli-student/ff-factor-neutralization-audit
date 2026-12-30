"""Audit report generator stub."""

import json
from pathlib import Path


def write_metrics_stub(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "scaffolded",
        "metrics": {
            "oos_sharpe": None,
            "max_drawdown": None,
            "annual_turnover": None,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    write_metrics_stub(Path("reports/metrics.json"))
