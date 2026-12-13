"""Download and verify the pinned public competition inputs."""
import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import gzip

DATA = Path(__file__).resolve().parents[2] / "cache/cv-backlog/inputs"
BENCH = "https://raw.githubusercontent.com/VNN-COMP/vnncomp2026_benchmarks/303f2327a8e8411efc4457da03d2016ce42733cf/benchmarks/cifar100_2024/1.0/"
RESULTS = "https://raw.githubusercontent.com/VNN-COMP/vnncomp2026_results/eea564f5d0a8751d8321a409214db14d03f452b8/alpha_beta_crown/2026_cifar100_2024/"
CONTROL = "CIFAR100_resnet_medium_prop_idx_4855_sidx_8006_eps_0.0039"
INPUTS = {
    "medium.onnx": (BENCH + "onnx/CIFAR100_resnet_medium.onnx.gz", "ae3578dbf18bc8f5de5eaf0bfc9085b3a5044867f14eed41324c37d7c9dd3212"),
    "2267.vnnlib": (BENCH + "vnnlib/CIFAR100_resnet_medium_prop_idx_2267_sidx_8602_eps_0.0039.vnnlib.gz", "596fc98f48e8bf58fe93c61e817f15b53dd32e77418c9a97e8c2a89b5c426f32"),
    "7770.vnnlib": (BENCH + "vnnlib/CIFAR100_resnet_medium_prop_idx_7770_sidx_5081_eps_0.0039.vnnlib.gz", "d1ca398b9a1979a2e5a4719bc1dffd9af64d3b5d4bfa63e1d4af80d7917e5823"),
    "4259.vnnlib": (BENCH + "vnnlib/CIFAR100_resnet_medium_prop_idx_4259_sidx_275_eps_0.0039.vnnlib.gz", "fe1a57cb8e6e5806eee14805067cdc06a9c23904753346c5a36f7ffc222f1468"),
    "4576.vnnlib": (BENCH + "vnnlib/CIFAR100_resnet_medium_prop_idx_4576_sidx_8179_eps_0.0039.vnnlib.gz", "9b96d6da6b29663c06b7342013f99c3bfb12d7333f47e4b3b5ef539ab59a2a1b"),
    "9726.vnnlib": (BENCH + "vnnlib/CIFAR100_resnet_medium_prop_idx_9726_sidx_4400_eps_0.0039.vnnlib.gz", "573f816a0841d8916d82a4852d19a6920d2922b671ecd45663b7cf14486a74a8"),
    "control.vnnlib": (BENCH + "vnnlib/" + CONTROL + ".vnnlib.gz", "04c8c6d225f55560c25b918073a1070f2b8ae40a0fc5bc1f46703fc7127c5e2c"),
    "control.cex": (RESULTS + "CIFAR100_resnet_medium_" + CONTROL + ".counterexample.gz", "872286185cee5a43a48a712676c5a8f693176cdd7134ddd9962b195929bbafb1"),
}


def main(cases=None):
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in INPUTS.items():
        if cases is not None and name != "medium.onnx" and name.split(".")[0] not in cases:
            continue
        path = DATA / (name + ".gz")
        if path.exists():
            compressed = path.read_bytes()
        else:
            with urlopen(url, timeout=45) as response:
                compressed = response.read()
        if sha256(compressed).hexdigest() != digest:
            raise ValueError(f"Unexpected digest for {name}")
        if not path.exists():
            path.write_bytes(compressed)
        (DATA / name).write_bytes(gzip.decompress(compressed))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=[k.split(".")[0] for k in INPUTS if k.endswith(".vnnlib")])
    main(parser.parse_args().case)
