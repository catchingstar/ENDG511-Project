"""Print CUDA availability and device info."""

from __future__ import annotations

import sys

import torch


def _main() -> None:
    print("cuda available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        sys.exit(0)
    print("device name:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    props = torch.cuda.get_device_properties(0)
    print("total_memory_bytes:", props.total_memory)


if __name__ == "__main__":
    _main()
