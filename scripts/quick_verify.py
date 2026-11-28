"""Quick sanity check verifying that all roomscan-recon subpackages import cleanly."""

from __future__ import annotations

import sys


def main() -> int:
    packages = [
        ("formats", "formats models and schemas"),
        ("spatial", "Part 3 spatial understanding pipeline"),
        ("recon", "Part 4 3D reconstruction pipeline"),
        ("router", "stage planning and budget routing"),
        ("qa", "quality assurance gates and reports"),
        ("export", "floor plan, CAD, and point cloud exporters"),
    ]

    print("Verifying roomscan-recon packages...")
    failed = False
    for pkg_name, desc in packages:
        try:
            __import__(pkg_name)
            print(f"  [OK] {pkg_name:10s} - {desc}")
        except Exception as e:
            print(f"  [FAIL] {pkg_name:10s} - Error: {e}")
            failed = True

    if failed:
        print("\nPackage import verification FAILED.")
        return 1

    print("\nAll packages verified successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
