"""Compare camera intrinsics and distortion coefficients stored in JSON files."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


K_KEYS = ("K", "camera_matrix", "intrinsic_matrix", "intrinsics")
DIST_KEYS = (
    "dist",
    "dist_coeff",
    "dist_coeffs",
    "distortion_coefficients",
    "distortion",
)


def find_value(data: Any, keys: tuple[str, ...]) -> tuple[str | None, Any]:
    """Find the first matching key in a nested JSON object."""
    if isinstance(data, dict):
        for key in keys:
            if key in data:
                return key, data[key]
        for value in data.values():
            found_key, found_value = find_value(value, keys)
            if found_key is not None:
                return found_key, found_value
    elif isinstance(data, list):
        for value in data:
            found_key, found_value = find_value(value, keys)
            if found_key is not None:
                return found_key, found_value
    return None, None


def flatten_numbers(value: Any) -> list[float]:
    if isinstance(value, bool):
        raise ValueError("boolean value is not a calibration number")
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite calibration number")
        return [number]
    if isinstance(value, list):
        numbers: list[float] = []
        for item in value:
            numbers.extend(flatten_numbers(item))
        return numbers
    raise ValueError(f"expected a number or list, got {type(value).__name__}")


def format_matrix(numbers: list[float]) -> str:
    if len(numbers) != 9:
        return "[" + ", ".join(f"{value:.12g}" for value in numbers) + "]"
    rows = [numbers[index:index + 3] for index in range(0, 9, 3)]
    return "\n".join(
        "    [" + ", ".join(f"{value:.12g}" for value in row) + "]"
        for row in rows
    )


def max_difference(first: list[float], second: list[float]) -> float | None:
    if len(first) != len(second):
        return None
    return max((abs(a - b) for a, b in zip(first, second)), default=0.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print and compare K and distortion values in calibration JSON files."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="JSON file or directory to scan recursively (default: current directory)",
    )
    parser.add_argument(
        "--reference",
        help="JSON file used as the comparison baseline (default: first calibration found)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-5,
        help="Maximum absolute difference considered a match (default: 1e-5)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scan_path = Path(args.path).expanduser().resolve()
    if not scan_path.exists():
        print(f"ERROR: path does not exist: {scan_path}")
        return 2

    json_files = [scan_path] if scan_path.is_file() else sorted(scan_path.rglob("*.json"))
    records: list[dict[str, Any]] = []
    skipped: list[tuple[Path, str]] = []

    for json_path in json_files:
        try:
            with json_path.open("r", encoding="utf-8-sig") as file:
                data = json.load(file)
            k_key, k_value = find_value(data, K_KEYS)
            dist_key, dist_value = find_value(data, DIST_KEYS)
            if k_key is None and dist_key is None:
                continue
            if k_key is None or dist_key is None:
                missing = "K" if k_key is None else "distortion coefficients"
                skipped.append((json_path, f"missing {missing}"))
                continue
            k_numbers = flatten_numbers(k_value)
            dist_numbers = flatten_numbers(dist_value)
            records.append(
                {
                    "path": json_path,
                    "k_key": k_key,
                    "dist_key": dist_key,
                    "K": k_numbers,
                    "dist": dist_numbers,
                }
            )
        except (OSError, json.JSONDecodeError, ValueError) as error:
            skipped.append((json_path, str(error)))

    if not records:
        print(f"No JSON files containing both K and distortion coefficients found in {scan_path}")
        return 1

    reference = records[0]
    if args.reference:
        reference_path = Path(args.reference).expanduser().resolve()
        match = next((record for record in records if record["path"].resolve() == reference_path), None)
        if match is None:
            print(f"ERROR: reference is not a valid calibration in the scanned files: {reference_path}")
            return 2
        reference = match

    print(f"Found {len(records)} calibration file(s).")
    print(f"Reference: {reference['path']}")
    print(f"Tolerance: {args.tolerance:g}\n")

    matching: list[Path] = []
    different: list[Path] = []
    for index, record in enumerate(records, start=1):
        k_diff = max_difference(reference["K"], record["K"])
        dist_diff = max_difference(reference["dist"], record["dist"])
        is_match = (
            k_diff is not None
            and dist_diff is not None
            and k_diff <= args.tolerance
            and dist_diff <= args.tolerance
        )
        (matching if is_match else different).append(record["path"])

        print(f"[{index}] FILE: {record['path']}")
        print(f"  K ({record['k_key']}):")
        print(format_matrix(record["K"]))
        print(f"  Distortion ({record['dist_key']}):")
        print("    [" + ", ".join(f"{value:.12g}" for value in record["dist"]) + "]")
        k_text = "shape differs" if k_diff is None else f"{k_diff:.12g}"
        dist_text = "shape differs" if dist_diff is None else f"{dist_diff:.12g}"
        print(f"  Compared with reference: {'MATCH' if is_match else 'DIFFERENT'}")
        print(f"  Max absolute difference: K={k_text}, dist={dist_text}\n")

    print("SUMMARY")
    print(f"  Matching reference within tolerance: {len(matching)}")
    print(f"  Different from reference: {len(different)}")
    if different:
        for path in different:
            print(f"    - {path}")
    if skipped:
        print(f"  Skipped or incomplete JSON files: {len(skipped)}")
        for path, reason in skipped:
            print(f"    - {path}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
