"""Fast native-C Monotonic Alignment Search (MAS) compiled on-the-fly via gcc + ctypes.

Zero Cython / Numba build issues on Kaggle/Colab; matches VITS monotonic_align.maximum_path bit-for-bit.
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

_C_SRC = r"""
#include <stdint.h>

void maximum_path_c(int32_t *paths, const float *values,
                    const int32_t *t_ys, const int32_t *t_xs,
                    int32_t B, int32_t max_y, int32_t max_x) {
    const float max_neg_val = -1e9f;
    for (int32_t b = 0; b < B; b++) {
        int32_t t_y = t_ys[b];
        int32_t t_x = t_xs[b];
        if (t_x <= 0 || t_y <= 0) continue;
        if (t_x > t_y) t_x = t_y;
        int32_t *path = paths + (int64_t)b * max_y * max_x;
        const float *val_in = values + (int64_t)b * max_y * max_x;
        /* Work in-place on a local copy passed via values_buf or copy? We modify values_buf! */
        float *val = (float *)val_in;

        for (int32_t y = 0; y < t_y; y++) {
            int32_t x_lo = t_x - t_y + y;
            if (x_lo < 0) x_lo = 0;
            int32_t x_hi = y + 1;
            if (x_hi > t_x) x_hi = t_x;
            for (int32_t x = x_lo; x < x_hi; x++) {
                float v_cur;
                if (x == y) {
                    v_cur = max_neg_val;
                } else {
                    v_cur = val[(int64_t)(y - 1) * max_x + x];
                }
                float v_prev;
                if (x == 0) {
                    v_prev = (y == 0) ? 0.0f : max_neg_val;
                } else {
                    v_prev = val[(int64_t)(y - 1) * max_x + (x - 1)];
                }
                val[(int64_t)y * max_x + x] += (v_prev > v_cur) ? v_prev : v_cur;
            }
        }

        int32_t index = t_x - 1;
        for (int32_t y = t_y - 1; y >= 0; y--) {
            path[(int64_t)y * max_x + index] = 1;
            if (index != 0 && (index == y || val[(int64_t)(y - 1) * max_x + index] < val[(int64_t)(y - 1) * max_x + (index - 1)])) {
                index -= 1;
            }
        }
    }
}
"""

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    tmp = Path(tempfile.gettempdir()) / "vtts_mas_lib.so"
    if not tmp.exists():
        src = Path(tempfile.gettempdir()) / "vtts_mas_lib.c"
        src.write_text(_C_SRC, encoding="utf-8")
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(src), "-o", str(tmp)], check=True)
    lib = ctypes.CDLL(str(tmp))
    lib.maximum_path_c.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.maximum_path_c.restype = None
    _LIB = lib
    return lib


def maximum_path(neg_cent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact VITS Monotonic Alignment Search.
    neg_cent: [B, t_y, t_x], mask: [B, t_y, t_x] -> path: [B, t_y, t_x]
    """
    device = neg_cent.device
    dtype = neg_cent.dtype
    val_np = np.ascontiguousarray(neg_cent.detach().cpu().numpy(), dtype=np.float32)
    mask_np = mask.detach().cpu().numpy()
    B, max_y, max_x = val_np.shape
    t_ys = np.ascontiguousarray(mask_np.sum(axis=1)[:, 0], dtype=np.int32)
    t_xs = np.ascontiguousarray(mask_np.sum(axis=2)[:, 0], dtype=np.int32)
    paths = np.zeros((B, max_y, max_x), dtype=np.int32)

    lib = _get_lib()
    lib.maximum_path_c(
        paths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        val_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        t_ys.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t_xs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        B, max_y, max_x,
    )
    return torch.from_numpy(paths).to(device=device, dtype=dtype)
