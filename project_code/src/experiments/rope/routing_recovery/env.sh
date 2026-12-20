# Source from a private project directory. Avoid user caches and unrelated environments.
export HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TORCH_HOME="$PWD/cache/torch"
export CUDA_CACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/deps" PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
mkdir -p home tmp cache inputs results
guard() {
  test "$(df -B1 --output=avail . | tail -1)" -ge "${1:-2500000000}" || { echo 'Insufficient free scratch space, stopping.' >&2; return 1; }
}
