"""Convenience entry point for camera-relative replay."""

import sys

from opensight.guard import main

if __name__ == "__main__":
    main(["guard", "--dashcam", *sys.argv[1:]])
