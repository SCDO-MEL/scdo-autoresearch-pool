# Self-contained 8 GB GPU benchmark

Offline CUDA/PyTorch RMSNorm + matmul evaluator for Nosana `nvidia-3060` and
`nvidia-4060` nodes (8 GB VRAM). No Hugging Face download, no
`~/.cache/autoresearch`, and no vendored KernelBench problem files.

```bash
python3 campaigns/gpu_bench/evaluator.py path/to/kernel.py
```

The candidate must define `rmsnorm(x, weight, eps=1e-6)`. CUDA is used when
`torch.cuda.is_available()`; otherwise the same check runs on CPU so unit
tests stay offline. The VERIFY metric is a deterministic correctness-gated
speedup (`1.0` when the candidate matches the reference). Wall-clock times
are recorded on the receipt and are not the coordinator comparison metric.

Nosana preset: `python3 -m nosana launch --local --preset gpu-bench`.
The preset pins the published `v1.0.1` GPU digest and a 1200s campaign
timeout. A live mainnet TRAIN/VERIFY pair on two RTX 3060 Ti nodes
completed `VERIFIED` (`docs/NOSANA.md`).
