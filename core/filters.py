"""
One Euro Filter (Casiez, Roussel & Vogel, CHI 2012) — anahtar nokta titremesini azaltır.

Yavaş harekette güçlü yumuşatma (titreme yok), hızlı harekette az yumuşatma (gecikme yok).
Canlı modda iskeletin ve uyarıların "zıplamasını" engellemek için kullanılır.
"""
import math

import numpy as np


class OneEuroFilter:
    def __init__(self, min_cutoff=1.2, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x_prev = self.dx_prev = self.t_prev = None

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float32)
        if self.x_prev is None or self.t_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x.copy(), np.zeros_like(x), t
            return x
        dt = max(1e-3, t - self.t_prev)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class KeypointSmoother:
    """(17,3) anahtar noktalarının x,y koordinatlarına One Euro filtresi uygular."""

    def __init__(self, min_cutoff=1.2, beta=0.02, reset_after=0.6):
        self.f = OneEuroFilter(min_cutoff, beta)
        self.reset_after = reset_after
        self.last_seen = None

    def __call__(self, kpts, t):
        if kpts is None:
            if self.last_seen is not None and t - self.last_seen > self.reset_after:
                self.f.reset()
            return None
        if self.last_seen is not None and t - self.last_seen > self.reset_after:
            self.f.reset()
        self.last_seen = t
        out = kpts.copy()
        out[:, :2] = self.f(kpts[:, :2], t)
        return out
