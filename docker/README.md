# v5prod image and spot launch (the lead 30 Nov): PREPARE ONLY

Nothing here has been built, pulled, pushed or run on AWS. There were no AWS calls and nothing cost money. It is the 28 Nov X13 recipe (`$V5_NOTES/Exp/v5-growth/launch`: TIME_BUDGET.md, AMI_RECIPE.md, TEST_PLAN.md), re-based on v5prod.

| File | What |
|---|---|
| `Dockerfile` | CUDA 13.0 + cuDNN base (Ubuntu 24.04; CHECK the tag at build and pin its digest), venv with `requirements-pinned.txt`, v5prod at `/root/v5prod` (the path its gates use), Triton and Inductor cache slots, the self check at build and as the entrypoint |
| `requirements-pinned.txt` | The full freeze of the v5prod gate venv on jobhost (torch 2.14.1+cu130, triton 3.8.0, flash-linear-attention / fla-core 0.6.0, liger-kernel 0.8.5, numpy 2.5.5, pyarrow 26.0.1, safetensors 0.8.0), with the CUDA and NVIDIA wheels left to torch's own index. Install: `pip install -r requirements-pinned.txt --extra-index-url https://download.pytorch.org/whl/cu130` (Linux x86_64, Python 3.12 or newer). torch fixes the version of all of these except three: `cuda-bindings`, `cuda-pathfinder` and `nvidia-nvjitlink`. These three are not pinned yet |
| `entrypoint.sh` | `python -m v5.selfcheck --quick`, then the command |
| `../v5/selfcheck.py` | `--quick`: pins, 17 v5 modules import, toy production-stack forward + backward on CPU (ran on jobhost: ok, 7.9 s); `--gpu`: CUDA, capability, bf16, toy forward + backward on the GPU with the torch and the grouped MoE dispatch, one NCCL all_reduce under torchrun (NOT RUN yet: the GPU is busy with the queue) |
| `run_gates_in_container.sh` | All CPU gates inside the image (`tests/run_cpu_gates.sh`); mount the corpus-v1 shards read-only at `$V5_CORPUS_V1` for the real-data gate |
| `build_image.sh` | Build, CPU self check, then the warm step on ONE node of the target GPU type (`--gpu --warm`), `docker commit` to `:warm`. NOT RUN |
| `launch_spot.sh` | 8-GPU spot launcher: phase log `T+<s>`, image check (pull only as a fallback), checkpoint and shard prefetch in parallel, `selfcheck --gpu`, torchrun, the spot notice turned into SIGTERM (the trainer saves, the library uploads), `first step at T+N s`. NOT RUN |

## Open before a first test (none of these block the preparation)
1. **The v5prod entry script** (`V5_TRAIN_CMD`, for example `v5/run.py`) does not exist yet. The trainer is a library. The launcher's contract is: torchrun-launched; `v5.dist.setup.parallelize` (EP, ZeRO-1, the logical view); `v5.data.corpus_v1` loader; `Checkpointer.restore` (newest committed, any world size; the lab's `ckpt.py` refuses another world size when the loader saved per-rank positions); prints `FIRST_STEP_DONE` after step 1; SIGTERM saves and exits 75.
2. **Warm cache:** `selfcheck --warm` has to run the real Stage shapes once (the TODO marked in selfcheck.py), on the node type used. H100/H200 is sm_90, B200 is sm_100 and B300 is sm_103; a different type compiles cold (2 to 5 min, TIME_BUDGET.md).
3. **Base image tag:** `nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04` exists (checked on 3 Dec 2026). Pin it as `nvidia/cuda@sha256:8b2705ea7a8653ad3451b46ab835eced92d77b44e671b9cf3ad4f95fbb2efe5e`. The host driver must be >= 580 for CUDA 13.0.
4. **The AMI path** (AMI_RECIPE.md, now driver >= 580) is what reaches 2 to 3 minutes. With Docker only, the realistic time is 7 to 12 minutes (TIME_BUDGET.md).
5. The `--gpu` self check on the dev GPU (sm_86) in a queue cooldown, as a first smoke of the GPU path.
6. **Trainer variable:** this launcher reads `V5_TRAIN_CMD`. Team 7's job wrapper reads `V5_TRAIN_SCRIPT`, and starts the test trainer when it is not set (the lab's `mainrun.sbatch` holds the job instead). Set the one that the launch path uses.
