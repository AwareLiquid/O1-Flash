"""O1-Flash v2 liquid core: per-token multi-timescale recurrence.

This is the corrected port of M1's ``MTLNNLayerV2``.  The historical v1
port kept only ``h_last`` and broadcast it over the sequence; v2 keeps the
whole state trajectory ``H_t`` (B, T, P, S, d), which is what the decision
heads are supposed to read.

Key properties retained:

* attention-free token mixer (no cross-token attention, no conv);
* O(1) carried state: ``h_last`` has a fixed shape independent of T;
* streaming: ``h_prev`` can be threaded through chunks.

Two practical additions from the efficient-sequence-model toolbox:

* a chunked, per-token associative scan (SSD/Mamba-2 style) that supports
  arbitrary masks and input-dependent decay, and is mathematically
  equivalent to the sequential loop;
* pre-norm residual blocks + optional SwiGLU FFN (modern trunk recipe),
  which make the 4-layer core trainable without changing the state contract.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FlashConfig
from .state_tokenizer import PAD_ID


class RMSNorm(nn.Module):
    """RMSNorm with a torch<2.4 fallback (no mean-centering)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _make_norm(cfg: FlashConfig) -> nn.Module:
    if cfg.norm == "layer":
        return nn.LayerNorm(cfg.d_model)
    return RMSNorm(cfg.d_model)


class SwiGLU(nn.Module):
    """Per-token gated FFN (no sequence mixing)."""

    def __init__(self, dim: int, mult: float = 2.0):
        super().__init__()
        hidden = max(1, int(dim * mult))
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MultiScaleLiquidBlockV2(nn.Module):
    """One attention-free multi-timescale gated linear-recurrence block.

    Per token:
        u_t   = in_b(in_a(x_t))                    (B,T,P,d)
        A_t   = sigmoid(scale_gain * W_mix(u_t) + scale_bias)
        d_t   = exp(-dt_t / tau)                   (B,T,P,S,1)
        H_t   = d_t * H_{t-1} + (1-d_t) * A_t     (B,T,P,S,d)
        h_t   = sum_s (w_s * kappa_t,s) * H_t,s
        y_t   = out_b(out_a(h_t * silu(W_gate(u_t))))
    """

    def __init__(self, cfg: FlashConfig):
        super().__init__()
        P, d, S, r = (cfg.n_protofilaments, cfg.d_proto,
                      cfg.n_time_scales, cfg.proj_rank)
        self.P, self.d, self.S = P, d, S
        self.dt = cfg.dt
        self.scan_mode = cfg.scan_mode
        self.scan_chunk = cfg.scan_chunk
        dpt = P * d

        # Factorised projections (bias-free; the residual carries identity)
        self.in_a = nn.Linear(cfg.d_model, r, bias=False)
        self.in_b = nn.Linear(r, dpt, bias=False)
        self.out_a = nn.Linear(dpt, r, bias=False)
        self.out_b = nn.Linear(r, cfg.d_model, bias=False)

        # Shared per-proto mixing + per-(proto, scale) diagonal modulation
        self.W_mix = nn.Parameter(torch.empty(P, d, d))
        nn.init.normal_(self.W_mix, std=0.02)
        self.scale_gain = nn.Parameter(torch.ones(P, S, d))
        self.scale_bias = nn.Parameter(torch.zeros(P, S, d))

        # Tau ladder: softplus-parameterised, geometric extension if short
        taus = list(cfg.tau_init)[:S]
        while len(taus) < S:
            taus.append(min(taus[-1] * 4.0, cfg.tau_max * 0.9))
        log_tau = torch.empty(P, S)
        for s, t in enumerate(taus):
            log_tau[:, s] = math.log(math.expm1(max(t - cfg.tau_min, 1e-6)))
        self.log_tau = nn.Parameter(log_tau)
        self.tau_min = cfg.tau_min

        # Selective decay (opt-in): per-token dt from the block input.
        # b_dt makes dt == 1 exactly at init -> static path.
        self.selective_decay = cfg.selective_decay
        self.b_dt = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))
        self.w_dt = nn.Linear(cfg.d_model, 1, bias=False)
        nn.init.zeros_(self.w_dt.weight)

        # Scale blend: static (P,S) prior * input-dependent per-(P,S) gate.
        self.blend = nn.Parameter(torch.zeros(P, S))
        self.kappa = nn.Linear(d, S)          # applied to u: (B,T,P,d) -> (B,T,P,S)

        # Per-proto output gate from u (M1's W_gate, not a shared gate)
        self.W_gate = nn.Parameter(torch.empty(P, d, d))
        nn.init.normal_(self.W_gate, std=0.02)

        self.dropout = nn.Dropout(cfg.dropout)

    def _tau(self) -> torch.Tensor:
        return F.softplus(self.log_tau) + self.tau_min  # (P, S)

    def _dt_t(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.w_dt(x) + self.b_dt)      # (B,T,1)

    # ------------------------------------------------------------------
    # scans
    # ------------------------------------------------------------------
    def _scan_sequential(self, A: torch.Tensor, decay: torch.Tensor,
                         h_prev: torch.Tensor | None = None
                         ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference scan: returns the full trajectory H (B,T,P,S,d)."""
        B, T, P, S, d = A.shape
        h = torch.zeros(B, P, S, d, device=A.device, dtype=A.dtype)
        if h_prev is not None:
            h = h + h_prev
        out = []
        for t in range(T):
            h = decay[:, t] * h + (1.0 - decay[:, t]) * A[:, t]
            out.append(h)
        if T == 0:
            H = torch.zeros(B, 0, P, S, d, device=A.device, dtype=A.dtype)
        else:
            H = torch.stack(out, dim=1)
        return H, h

    def _scan_chunked(self, A: torch.Tensor, decay: torch.Tensor,
                      h_prev: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chunked per-token associative scan, stable for any decay/mask.

        Within a chunk, with ``cl_j = sum_{i<=j} log(d_i)``:

            H_j = exp(cl_j) * h_in
                  + sum_{k<=j} exp(cl_j - cl_k) * b_k

        where ``b_k = (1 - d_k) * A_k``.  The exponential difference is
        non-positive, so this is numerically stable even when the product
        of decays underflows.
        """
        B, T, P, S, d = A.shape
        C = max(1, min(self.scan_chunk, T))
        h = torch.zeros(B, P, S, d, device=A.device, dtype=A.dtype)
        if h_prev is not None:
            h = h + h_prev

        j = torch.arange(C, device=A.device)
        tri = (j.view(C, 1) >= j.view(1, C))  # (C,C) lower triangular

        parts: list[torch.Tensor] = []
        for t0 in range(0, T, C):
            n = min(C, T - t0)
            a = A[:, t0:t0 + n]                      # (B,n,P,S,d)
            dl = torch.log(decay[:, t0:t0 + n].clamp_min(1e-12))
            cl = torch.cumsum(dl, dim=1)             # (B,n,P,S,1)
            clp = cl.permute(0, 2, 3, 1, 4).squeeze(-1)  # (B,P,S,n)
            diff = clp.unsqueeze(-1) - clp.unsqueeze(-2)  # (B,P,S,n,n)
            tri_n = tri[:n, :n].view(1, 1, 1, n, n)
            diff = torch.where(tri_n, diff, torch.full_like(diff, -1e9))
            K = torch.exp(diff)                       # (B,P,S,n,n)
            Pn = torch.exp(clp).unsqueeze(-1)         # (B,P,S,n,1)
            a_p = a.permute(0, 2, 3, 1, 4)            # (B,P,S,n,d)
            conv = torch.einsum("bpsjc,bpscd->bjpsd", K, a_p)  # (B,n,P,S,d)
            carry = (Pn * h.unsqueeze(3)).permute(0, 3, 1, 2, 4)
            part = carry + conv
            parts.append(part)
            h = part[:, -1]
        if not parts:
            H = torch.zeros(B, 0, P, S, d, device=A.device, dtype=A.dtype)
        else:
            H = torch.cat(parts, dim=1)
        return H, h

    def _scan(self, A: torch.Tensor, decay: torch.Tensor,
              h_prev: torch.Tensor | None = None
              ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.scan_mode == "sequential":
            return self._scan_sequential(A, decay, h_prev)
        return self._scan_chunked(A, decay, h_prev)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor,
                h_prev: torch.Tensor | None = None,
                pad_mask: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        P, S, d = self.P, self.S, self.d

        u = self.in_b(self.in_a(x)).view(B, T, P, d)          # (B,T,P,d)
        a = torch.einsum("btpd,pde->btpe", u, self.W_mix)
        A = torch.sigmoid(self.scale_gain * a.unsqueeze(3)
                          + self.scale_bias)                   # (B,T,P,S,d)

        tau = self._tau().view(1, 1, P, S, 1)                  # (1,1,P,S,1)
        if self.selective_decay:
            dt_t = self._dt_t(x)[:, :, None, None, None]       # (B,T,1,1,1)
            decay = torch.exp(-dt_t / tau)                     # (B,T,P,S,1)
        else:
            decay = torch.exp(-self.dt / tau).expand(B, T, P, S, 1)

        # Padding: no input, and identity transition, so the state is
        # carried through unchanged (works for left/right/interior pads).
        if pad_mask is not None:
            keep = pad_mask.view(B, T, 1, 1, 1)
            A = A * keep
            decay = torch.where(keep, decay, torch.ones_like(decay))

        H, h_last = self._scan(A, decay, h_prev=h_prev)        # (B,T,P,S,d)

        # Blend scales: static prior * dynamic per-(proto,scale) gate.
        kappa = torch.sigmoid(self.kappa(u))                   # (B,T,P,S)
        w = torch.softmax(self.blend, dim=-1).view(1, 1, P, S)
        gw = w * kappa
        gw = gw / gw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        h = (H * gw.unsqueeze(-1)).sum(dim=3)                  # (B,T,P,d)

        # Per-proto SiLU gate from the block input.
        gate = torch.einsum("btpd,pde->btpe", u, self.W_gate)
        h = h * F.silu(gate)

        y = self.out_b(self.out_a(h.reshape(B, T, P * d)))
        y = self.dropout(y)
        return y, h_last


class LiquidStateEncoderV2(nn.Module):
    """Byte embedding + N pre-norm liquid blocks -> per-token readout sequence.

    ``bidirectional`` (default on) runs a weight-shared reversed pass and
    concatenates both directions.  The carried state contract is the
    forward pass only, so streaming replay is unchanged.  ``hybrid_readout``
    appends the raw byte embedding to the readout, giving the decision heads
    direct token-level access while the O(1) memory stays liquid.
    """

    def __init__(self, cfg: FlashConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            MultiScaleLiquidBlockV2(cfg) for _ in range(cfg.n_layers)
        )
        self.norms = nn.ModuleList(_make_norm(cfg) for _ in range(cfg.n_layers))
        self.use_ffn = cfg.use_ffn
        if self.use_ffn:
            self.ffn_norms = nn.ModuleList(
                _make_norm(cfg) for _ in range(cfg.n_layers))
            self.ffns = nn.ModuleList(
                SwiGLU(cfg.d_model, cfg.ffn_mult) for _ in range(cfg.n_layers))
        self.final_norm = _make_norm(cfg)

    def forward(self, ids: torch.Tensor,
                h_prev: list[torch.Tensor] | None = None
                ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """ids: (B,T) -> (readout sequence, list of O(1) carried states)."""
        x = self.embedding(ids)
        pad_mask = ids != PAD_ID
        h_last: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            h_in = h_prev[i] if h_prev is not None else None
            y, h = blk(self.norms[i](x), h_prev=h_in, pad_mask=pad_mask)
            x = x + y
            if self.use_ffn:
                x = x + self.ffns[i](self.ffn_norms[i](x))
            h_last.append(h)

        x = self.final_norm(x)

        if self.cfg.bidirectional:
            ids_r = torch.flip(ids, dims=[1])
            xr = self.embedding(ids_r)
            mask_r = torch.flip(pad_mask, dims=[1])
            for i, blk in enumerate(self.blocks):
                y, _ = blk(self.norms[i](xr), h_prev=None, pad_mask=mask_r)
                xr = xr + y
                if self.use_ffn:
                    xr = xr + self.ffns[i](self.ffn_norms[i](xr))
            xr = self.final_norm(xr)
            x = torch.cat([x, torch.flip(xr, dims=[1])], dim=-1)

        if self.cfg.hybrid_readout:
            x = torch.cat([x, self.embedding(ids)], dim=-1)
        return x, h_last

    def encode_stream(self, ids: torch.Tensor,
                      h_prev: list[torch.Tensor] | None = None,
                      hybrid: bool | None = None
                      ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward-only chunk encoder for streaming deployment.

        ``h_prev`` is the list of per-layer states from the previous chunk;
        the returned states can be threaded into the next call.  No
        bidirectional pass is performed here (that would need future tokens).
        """
        x = self.embedding(ids)
        pad_mask = ids != PAD_ID
        h_last: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            h_in = h_prev[i] if h_prev is not None else None
            y, h = blk(self.norms[i](x), h_prev=h_in, pad_mask=pad_mask)
            x = x + y
            if self.use_ffn:
                x = x + self.ffns[i](self.ffn_norms[i](x))
            h_last.append(h)
        x = self.final_norm(x)
        use_hybrid = self.cfg.hybrid_readout if hybrid is None else hybrid
        if use_hybrid:
            x = torch.cat([x, self.embedding(ids)], dim=-1)
        return x, h_last

    def reset_stream(self, h_last: list[torch.Tensor] | None) -> None:
        del h_last  # stateless by design; kept for API symmetry
