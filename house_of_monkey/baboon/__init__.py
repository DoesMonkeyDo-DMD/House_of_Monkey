"""Baboon calculation modules."""

import os

# Each encounter worker uses one BLAS/OpenMP thread.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
