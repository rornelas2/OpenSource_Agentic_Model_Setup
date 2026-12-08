import unittest
from unittest.mock import patch
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_memory import GPU, select_gpus, visible_gpus


def gpu(name, total, free=None, capability="8.0"):
    return GPU(name, total, total if free is None else free, capability)


class GpuMemoryTests(unittest.TestCase):
    def test_one_large_gpu_takes_priority_over_a_pair(self):
        small = gpu("small", 40960)
        large = gpu("large", 81920)
        self.assertEqual(select_gpus([small, gpu("other", 40960), large], "adaptive"),
                         [large])

    def test_two_compatible_gpus_or_one_small_gpu(self):
        first = gpu("first", 40536)
        second = gpu("second", 46068)
        self.assertEqual(select_gpus([first, second], "adaptive"), [second, first])
        self.assertEqual(select_gpus([first], "adaptive"), [first])

    def test_pair_requires_matching_architecture_and_enough_free_memory(self):
        first = gpu("first", 40960)
        busy = gpu("busy", 81920, 10000)
        incompatible = gpu("incompatible", 40960, capability="8.9")
        self.assertEqual(select_gpus([first, busy, incompatible], "adaptive"), [first])

    def test_bf16_needs_one_large_device(self):
        with self.assertRaises(ValueError):
            select_gpus([gpu("first", 40960), gpu("second", 40960)], "bf16")

    def test_inkling_needs_compatible_compute_capability(self):
        older = gpu("old", 81920, capability="7.0")
        current = gpu("current", 40536)
        self.assertEqual(select_gpus([older, current], "inkling"), [current])

    def test_inventory_includes_only_cuda_visible_devices(self):
        inventory = """GPU-unallocated, 81920, 81000, 8.0, NVIDIA A100 80GB PCIe
GPU-first, 40536, 40000, 8.0, NVIDIA A100-PCIE-40GB
GPU-second, 40536, 39200, 8.0, NVIDIA A100-PCIE-40GB
"""
        with patch("gpu_memory.visible_gpu_uuids", return_value=["GPU-first", "GPU-second"]), \
             patch("gpu_memory.subprocess.run") as smi:
            smi.return_value.stdout = inventory
            devices = visible_gpus()
        self.assertEqual([gpu.uuid for gpu in select_gpus(devices, "adaptive")],
                         ["GPU-first", "GPU-second"])

    def test_vllm_utilization_reservation_can_make_a_large_gpu_unusable(self):
        busy = gpu("busy", 81920, 73000)
        small = gpu("small", 40536)
        self.assertEqual(select_gpus([busy, small], "adaptive", 0.90), [small])

    def test_large_and_pair_requests_do_not_accept_only_one_small_card(self):
        small = gpu("small", 40536)
        for profile in ("large", "pair"):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                select_gpus([small], profile)

    def test_one_gpu_fallback_caps_long_profile_context_and_output(self):
        helper = Path(__file__).resolve().parents[1] / "gpu-memory.sh"
        result = subprocess.run(
            ["bash", "-c", """
set -euo pipefail
source "$1"
GEMMA_CONTEXT=131072 GEMMA_OUTPUT=16384
gpu_limit_short_context GEMMA_CONTEXT GEMMA_OUTPUT
printf '%s %s' "$GEMMA_CONTEXT" "$GEMMA_OUTPUT"
""", "fallback", str(helper)], text=True, capture_output=True, check=True, timeout=5,
        )
        self.assertEqual(result.stdout, "32768 8192")

    def test_inkling_prefers_one_large_card_then_a_pair_then_one_32gb_card(self):
        small = gpu("small", 32768)
        medium = [gpu("first", 40536), gpu("second", 40536)]
        large = gpu("large", 81920)
        self.assertEqual(select_gpus([small, *medium, large], "inkling"), [large])
        self.assertEqual(select_gpus([small, *medium], "inkling"), medium)
        self.assertEqual(select_gpus([small], "inkling"), [small])
