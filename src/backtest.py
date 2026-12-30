"""Rolling OOS backtest and transaction-cost sensitivity runner (stub)."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rolling OOS factor audit.")
    parser.add_argument("--cost-bps", nargs="+", type=float, default=[0.0, 5.0, 10.0, 20.0])
    parser.add_argument("--embargo-periods", type=int, default=1)
    args = parser.parse_args()
    raise NotImplementedError(
        f"Implement rolling OOS backtest (costs={args.cost_bps}, embargo={args.embargo_periods})."
    )


if __name__ == "__main__":
    main()
