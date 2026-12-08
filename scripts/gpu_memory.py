"""Select CUDA-visible GPUs using per-device total and free memory in MiB."""
import csv
import ctypes
from dataclasses import dataclass
import subprocess
import sys
import uuid


@dataclass(frozen=True)
class GPU:
    uuid: str
    total: int
    free: int
    capability: str
    name: str = ""


class NoSuitableGPU(ValueError):
    pass


def visible_gpu_uuids():
    # Slurm may remap ordinal 0 inside a job cgroup. Resolve ordinals with
    # CUDA itself before joining with the physical devices reported by NVML.
    cuda = ctypes.CDLL("libcuda.so.1")

    def call(function, *args):
        status = getattr(cuda, function)(*args)
        if status:
            raise ValueError(f"{function} returned CUDA error {status}")

    count = ctypes.c_int()
    call("cuInit", 0)
    call("cuDeviceGetCount", ctypes.byref(count))
    for index in range(count.value):
        device = ctypes.c_int()
        identifier = (ctypes.c_ubyte * 16)()
        call("cuDeviceGet", ctypes.byref(device), index)
        call("cuDeviceGetUuid_v2", ctypes.byref(identifier), device)
        yield f"GPU-{uuid.UUID(bytes=bytes(identifier))}"


def visible_gpus():
    visible = set(visible_gpu_uuids())
    inventory = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.total,memory.free,compute_cap,name",
         "--format=csv,noheader,nounits"],
        check=True, text=True, capture_output=True, timeout=15,
    )
    return [
        GPU(identifier, int(total), int(free), capability, name)
        for identifier, total, free, capability, name in csv.reader(
            inventory.stdout.splitlines(), skipinitialspace=True)
        if identifier in visible
    ]


def select_gpus(gpus, profile, utilization=0.0):
    # Driver-reported totals on nominal 40/80 GB cards can be below
    # 40960/81920 MiB. Check capacity and startup headroom independently.
    eligible = sorted(
        (gpu for gpu in gpus if float(gpu.capability) >= 8.0 and gpu.free >= gpu.total * utilization),
        key=lambda gpu: (gpu.total, gpu.free),
        reverse=True,
    )
    large = [gpu for gpu in eligible if gpu.total >= 78000 and gpu.free >= 72000]
    small = [gpu for gpu in eligible if gpu.total >= 39000 and gpu.free >= 36000]
    if profile in {"adaptive", "bf16", "inkling", "large", "pair"} and large:
        return large[:1]
    if profile in {"adaptive", "inkling", "pair"}:
        for index, first in enumerate(small):
            for second in small[index + 1:]:
                if first.capability == second.capability and first.name == second.name:
                    return [first, second]
    if profile in {"adaptive", "single"} and small:
        return small[:1]
    if profile == "inkling":
        for gpu in eligible:
            if gpu.total >= 32000 and gpu.free >= 30000:
                return [gpu]
    raise NoSuitableGPU(f"No compatible GPU with enough free memory for the {profile} profile.")


def main():
    profile = sys.argv[1]
    try:
        gpus = visible_gpus()
        for gpu in gpus:
            print(f"{gpu.name}: {gpu.free}/{gpu.total} MiB free (SM {gpu.capability})",
                  file=sys.stderr)
        utilization = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
        if not 0.0 <= utilization <= 1.0:
            raise ValueError("GPU utilization must be between 0 and 1.")
        selected = select_gpus(gpus, profile, utilization)
    except NoSuitableGPU as exc:
        # The Slurm launcher can try the next allocation on a fit failure.
        print(f"GPU preflight: {exc}", file=sys.stderr)
        sys.exit(79)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"GPU preflight: {exc}")
    print(",".join(gpu.uuid for gpu in selected), len(selected), selected[0].total)


if __name__ == "__main__":
    main()
