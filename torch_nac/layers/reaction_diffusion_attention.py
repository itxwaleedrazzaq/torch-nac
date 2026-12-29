
import torch
import torch.nn as nn
import torch.nn.functional as F


# Helper: tf.gather with batch_dims semantics
def _tf_gather_nd(params: torch.Tensor, indices: torch.Tensor,
                  batch_dims: int, axis: int) -> torch.Tensor:
    """
    Equivalent to tf.gather(params, indices, batch_dims=batch_dims, axis=axis).

    The first `batch_dims` dimensions of params and indices are batch
    dimensions and are indexed jointly. Result shape:
      params.shape[:axis] + indices.shape[batch_dims:] + params.shape[axis+1:]
    """
    full_idx = []
    for d in range(params.ndim):
        if d < axis:
            if d < batch_dims:
                shape = [1] * indices.ndim
                shape[d] = params.shape[d]
                full_idx.append(
                    torch.arange(params.shape[d], device=indices.device,
                                 dtype=torch.long)
                    .reshape(shape).expand_as(indices)
                )
            else:
                full_idx.append(slice(None))
        elif d == axis:
            full_idx.append(indices)
        else:
            full_idx.append(slice(None))
    return params[tuple(full_idx)]


# Activation helper
def _pt_activation(activation):
    """Map a TF activation specification to a PyTorch callable."""
    if activation is None:
        return nn.Identity()
    if isinstance(activation, str):
        name = activation.lower()
        table = {
            "linear": nn.Identity(), "relu": F.relu, "sigmoid": torch.sigmoid,
            "tanh": torch.tanh, "softplus": F.softplus, "elu": F.elu,
            "selu": F.selu, "gelu": F.gelu, "swish": F.silu, "silu": F.silu,
        }
        if name in table:
            return table[name]
        raise ValueError(f"Unknown activation name: {activation}")
    if callable(activation):
        return activation
    return nn.Identity()


# RDA: Reaction-Diffusion Attention
class RDA(nn.Module):
    """
    Reaction-Diffusion Attention (RDA) — PyTorch port.

    A CT-Attention variant that uses a Reaction-Diffusion PDE, integrated
    with explicit Euler steps, to compute attention scores.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        topk: int = 8,
        euler_steps: int = 20,
        activation=None,
        delta_t: float = 1.0,
        mass_mode: str = "irregular",
        use_riemann_sum: bool = False,
        use_diffusion: bool = True,
        return_attention: bool = False,
        return_sequences: bool = False,
        use_pairwise: bool = False,
        dropout: float = 0.0,
        use_bias: bool = True,
        tau_epsilon: float = 1e-6,
        diffusion_strength: float = 1.0,
        temporal_decay: float = 1.0,
        step_epsilon: float = 1e-12,
        input_dim: int = None,
    ):
        """
        Args:
            d_model: model width; divisible by num_heads.
            num_heads: number of attention heads.
            topk: keys selected per query.
            euler_steps: number of Euler iterations.
            activation: activation after the output projection.
            delta_t: Euler step size.
            mass_mode: "regular" (unit masses) or "irregular" (from gaps).
            use_riemann_sum: scale the output by the effective step dt.
            use_diffusion: include the diffusion term.
            return_attention: also return the attention weights.
            return_sequences: return [B, T, d_model] instead of [B, d_model].
            use_pairwise: attend to all keys instead of top-k.
            dropout: dropout on the attention weights.
            use_bias: use biases in the projections and gates.
            tau_epsilon: stabiliser added to the reaction rate.
            diffusion_strength: multiplier on the conductances.
            temporal_decay: conductance decay scale; 0 disables decay.
            step_epsilon: stabiliser in the stability bound.
            input_dim: feature width of q/k/v inputs; Keras Dense builds
                lazily on the actual input width, PyTorch needs it fixed.
        """
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if mass_mode not in ("regular", "irregular"):
            raise ValueError("mass_mode must be 'regular' or 'irregular'")

        self.input_dim = int(input_dim) if input_dim is not None else d_model
        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads
        self.topk = int(topk)
        self.euler_steps = int(euler_steps)
        self.delta_t = float(delta_t)
        self.tau_epsilon = float(tau_epsilon)
        self.dropout = float(dropout)
        self.activation = _pt_activation(activation)
        self.use_bias = bool(use_bias)
        self.use_pairwise = bool(use_pairwise)
        self.return_attention = bool(return_attention)
        self.return_sequences = bool(return_sequences)
        self.use_diffusion = bool(use_diffusion)
        self.use_riemann_sum = bool(use_riemann_sum)
        self.diffusion_strength = float(diffusion_strength)
        self.mass_mode = mass_mode
        self.temporal_decay = float(temporal_decay)
        self.step_epsilon = float(step_epsilon)

        self.q_dense = nn.Linear(self.input_dim, d_model, bias=self.use_bias)
        self.k_dense = nn.Linear(self.input_dim, d_model, bias=self.use_bias)
        self.v_dense = nn.Linear(self.input_dim, d_model, bias=self.use_bias)
        self.out_dense = nn.Linear(d_model, d_model, bias=self.use_bias)

        self.gate_in = nn.Linear(2 * self.depth, d_model, bias=self.use_bias)
        self.gate_out = nn.Linear(d_model, 3, bias=self.use_bias)

        if self.use_diffusion:
            self.cond_scale = nn.Parameter(torch.ones(1))

        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize weights to match TF/Keras defaults."""
        for module in [self.q_dense, self.k_dense, self.v_dense,
                       self.out_dense, self.gate_in, self.gate_out]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    # Multi-head utilities
    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T, d_model] -> [B, H, T, depth]."""
        B, T, _ = x.shape
        x = x.reshape(B, T, self.num_heads, self.depth)
        return x.permute(0, 2, 1, 3)

    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, T, depth] -> [B, T, d_model]."""
        x = x.permute(0, 2, 1, 3)
        B, T, _, _ = x.shape
        return x.reshape(B, T, self.d_model)

    # Sparse top-k selection (hierarchical beam search)
    def sparse_topk_pairwise(self, q: torch.Tensor, k: torch.Tensor,
                             K: int = None, beam: int = None):
        """
        Subquadratic sparse top-k using hierarchical beam search down an
        average-pooled key pyramid.

        Args:
            q: [B, H, Tq, D]
            k: [B, H, Tk, D]
            K: number of keys selected per query
            beam: beam width (default: max(K, 8))

        Returns:
            keys: [B, H, Tq, K, D]
            idx:  [B, H, Tq, K]
        """
        if K is None:
            K = self.topk

        Tk = int(k.shape[2])
        K = min(int(K), Tk)
        if K < 1:
            raise ValueError("K must be >= 1.")

        beam = max(K, 8) if beam is None else max(K, beam)
        beam = min(beam, Tk)
        k_num = min(K, beam)

        if Tk <= 2 * beam:  # short sequences: exact top-K
            scores = torch.einsum("bhqd,bhkd->bhqk", q, k)
            idx = torch.topk(scores, k=k_num, dim=-1, sorted=True).indices
            keys = _tf_gather_nd(k, idx, batch_dims=2, axis=2)
            return keys, idx

        levels = [k]
        while levels[-1].shape[2] > 1:
            x = levels[-1]
            if x.shape[2] % 2:
                x = torch.cat([x, x[:, :, -1:, :]], dim=2)
            levels.append(0.5 * (x[:, :, 0::2, :] + x[:, :, 1::2, :]))

        B, H, Tq = q.shape[0], q.shape[1], q.shape[2]
        ids = torch.zeros(B, H, Tq, 1, dtype=torch.long, device=q.device)
        qe = q.unsqueeze(3)

        for level in range(len(levels) - 1, 0, -1):
            n = levels[level - 1].shape[2]
            children = torch.stack([2 * ids, 2 * ids + 1], dim=-1)
            children = children.reshape(B, H, Tq, -1)

            pooled = _tf_gather_nd(levels[level - 1], children.clamp_max(n - 1),
                                   batch_dims=2, axis=2)
            scores = torch.sum(qe * pooled, dim=-1)
            scores = torch.where(children < n, scores,
                                 torch.full_like(scores, -1e30))

            width = min(beam, children.shape[-1])
            _, pick = torch.topk(scores, k=width, dim=-1, sorted=True)
            ids = _tf_gather_nd(children, pick, batch_dims=3, axis=3).clamp_max(n - 1)

        idx = ids[..., :k_num]
        keys = _tf_gather_nd(k, idx, batch_dims=2, axis=2)
        return keys, idx

    # Gates
    def _compute_gates(self, q: torch.Tensor, k: torch.Tensor,
                       topk_idx: torch.Tensor = None):
        """Predict per-node (rate, source, diffusivity).

        gate_in and gate_out are linear, so they fold into one affine pair
        scorer raw(q, k) = q @ Wq2 + k @ Wk2 + b, evaluated per query and
        per key and gathered at the selected indices.

        Returns: lam, source, diffusion.
        """
        W1 = self.gate_in.weight.t().float()
        W2 = self.gate_out.weight.t().float()
        D = self.depth
        Wq2 = torch.matmul(W1[:D], W2)
        Wk2 = torch.matmul(W1[D:], W2)

        qa = torch.matmul(q.float(), Wq2)
        ka = torch.matmul(k.float(), Wk2)

        if topk_idx is not None:
            ka = _tf_gather_nd(ka, topk_idx, batch_dims=2, axis=2)
            raw = qa.unsqueeze(3) + ka               # [B, H, Tq, K, 3]
        else:
            raw = qa.unsqueeze(3) + ka.unsqueeze(2)  # [B, H, Tq, Tk, 3]

        bias = None
        if self.gate_in.bias is not None:
            bias = torch.matmul(self.gate_in.bias.float().unsqueeze(0), W2)
        if self.gate_out.bias is not None:
            b2 = self.gate_out.bias.float().unsqueeze(0)
            bias = b2 if bias is None else bias + b2
        if bias is not None:
            raw = raw + bias

        lam = F.softplus(raw[..., 0]) + self.tau_epsilon
        source = torch.tanh(raw[..., 1])
        diffusion = F.relu(raw[..., 2])
        return lam, source, diffusion

    # Timestamp features
    def _timestamp_features(self, timestamps: torch.Tensor,
                            topk_idx: torch.Tensor = None):
        """Nodal masses [B, H, Tq, K] and pairwise distances [B, H, Tq, K, K].

        Either may be None (regular mass mode / no temporal decay).
        """
        t = timestamps.float()
        if t.dim() == 3:
            t = t.squeeze(-1)

        mass, pair_delta_t = None, None
        if self.mass_mode == "irregular":
            # mu_j = 1 + log1p(relu(t_j - t_{j-1})); first gap is 1.
            gaps = torch.cat(
                [torch.ones_like(t[:, :1]), F.relu(t[:, 1:] - t[:, :-1])],
                dim=1)
            m = 1.0 + torch.log1p(gaps)
            if topk_idx is None:
                mass = m[:, None, None, :]
            else:
                mass = _tf_gather_nd(m, topk_idx, batch_dims=1, axis=1)
        if self.use_diffusion and self.temporal_decay > 0.0:
            if topk_idx is None:
                t_sel = t[:, None, None, :]
            else:
                t_sel = _tf_gather_nd(t, topk_idx, batch_dims=1, axis=1)
            pair_delta_t = (
                (t_sel.unsqueeze(-1) - t_sel.unsqueeze(-2)).abs()
                / self.temporal_decay)
        return mass, pair_delta_t

    # Field solver
    def _solve_field(self, mass, lam, source, diffusion=None,
                     node_valid=None, pair_delta_t=None):
        """Integrate the field with explicit Euler.

        With zero diagonal, C = s g g^T is rank one, so
        (L a)_i = s g_i (S a_i - g.a) with diag(L)_i = s g_i (S - g_i) and
        S = sum(g): each step is O(K) with no K x K tensor. The dense
        Laplacian path is only needed for temporal decay.
        Returns (a [B, H, Tq, K], dt scalar).
        """
        lam = lam.float()
        source = source.float()
        mass = 1.0 if mass is None else mass.float()
        dt_max = lam.new_tensor(self.delta_t)

        if not self.use_diffusion:
            # No diffusion: pure reaction ODE.
            dt = torch.minimum(
                dt_max, (mass / (mass * lam + self.step_epsilon)).min())
            a = torch.zeros_like(lam)
            for _ in range(self.euler_steps):
                a = a + dt * (source - lam * a)
            return a, dt

        g = diffusion.float()
        if node_valid is not None:
            # Zero conductances at masked nodes.
            g = g * node_valid.float()
        # NonNeg constraint, projected at use (matches the Keras constraint).
        s = self.diffusion_strength * self.cond_scale.float().clamp_min(0.0)

        if pair_delta_t is None:
            S = g.sum(dim=-1, keepdim=True)
            deg = s * g * (S - g)                    # diag(L)
            dt = torch.minimum(
                dt_max,
                (mass / (deg + mass * lam + self.step_epsilon)).min())

            a = torch.zeros_like(g)
            for _ in range(self.euler_steps):
                ga = (g * a).sum(dim=-1, keepdim=True)
                lap = s * g * (S * a - ga)           # L @ a
                a = a + dt * (source - lam * a) - dt * (lap / mass)
            return a, dt

        K = g.shape[-1]
        c = s * g.unsqueeze(-1) * g.unsqueeze(-2)
        c = c * torch.exp(-pair_delta_t.float())
        c = c * (1.0 - torch.eye(K, dtype=c.dtype, device=c.device))
        deg = c.sum(dim=-1)                          # diag(L)
        dt = torch.minimum(
            dt_max, (mass / (deg + mass * lam + self.step_epsilon)).min())

        a = torch.zeros_like(g)
        for _ in range(self.euler_steps):
            lap = deg * a - torch.matmul(c, a.unsqueeze(-1)).squeeze(-1)
            a = a + dt * (source - lam * a) - dt * (lap / mass)
        return a, dt

    # Forward pass
    def forward(self, inputs, mask=None, training=None, timestamps=None):
        """
        Args:
            inputs: [B, T, d_model], (query, key, value), or (query, memory).
            mask: key mask [Tk]/[B, Tk] or pair mask [B, Tq, Tk]; applied
                after selection, so masked nodes get zero attention.
            timestamps: [B, T] observation times of the keys.
            training: dropout flag (None resolves to module.training).

        Returns:
            The output, and the attention weights if return_attention=True.
        """
        if isinstance(mask, (list, tuple)):
            mask = mask[0] if len(mask) > 0 else None
            if mask is None or (isinstance(mask, torch.Tensor)
                                and mask.dim() == 0):
                mask = None

        if isinstance(inputs, (list, tuple)):
            if len(inputs) == 3:
                q_in, k_in, v_in = inputs
            elif len(inputs) == 2:
                # (query, memory): key = value = memory.
                q_in, v_in = inputs
                k_in = v_in
            else:
                raise ValueError(
                    "inputs must be a single tensor or a (query, key, value) "
                    "tuple, or a (query, memory) tuple")
        else:
            q_in = k_in = v_in = inputs

        qh = self.split_heads(self.q_dense(q_in))
        kh = self.split_heads(self.k_dense(k_in))
        vh = self.split_heads(self.v_dense(v_in))

        qf = qh.float()
        kf = kh.float()
        topk_idx = None
        if self.use_pairwise:
            v_sel = vh
        else:
            _, topk_idx = self.sparse_topk_pairwise(qf, kf, self.topk)
            v_sel = _tf_gather_nd(vh, topk_idx, batch_dims=2, axis=2)

        lam, source, diffusion = self._compute_gates(qf, kf, topk_idx)

        mass, pair_delta_t = None, None
        if timestamps is not None:
            mass, pair_delta_t = self._timestamp_features(timestamps, topk_idx)

        node_valid = None
        if mask is not None:
            key_mask = mask.to(torch.float32)
            rank = key_mask.dim()
            if rank not in (1, 2, 3):
                raise ValueError(f"Unsupported mask rank {rank}")
            if topk_idx is None:  # pairwise: broadcast, no [B, H, Tq, Tk] copy
                if rank == 1:
                    node_valid = key_mask[None, None, None, :]
                elif rank == 2:
                    node_valid = key_mask[:, None, None, :]
                else:
                    node_valid = key_mask[:, None, :, :]
            elif rank == 1:
                node_valid = _tf_gather_nd(key_mask, topk_idx,
                                           batch_dims=0, axis=0)
            elif rank == 2:
                node_valid = _tf_gather_nd(key_mask, topk_idx,
                                           batch_dims=1, axis=1)
            else:
                # Transpose indices so (B, Tq) form the gather batch.
                idx_t = topk_idx.permute(0, 2, 1, 3)      # [B, Tq, H, K]
                nv = _tf_gather_nd(key_mask, idx_t, batch_dims=2, axis=2)
                node_valid = nv.permute(0, 2, 1, 3)       # [B, H, Tq, K]

        a, dt = self._solve_field(mass, lam, source,
                                  diffusion=diffusion,
                                  node_valid=node_valid,
                                  pair_delta_t=pair_delta_t)

        if node_valid is not None:
            valid = node_valid > 0
            logits = torch.where(valid, a, torch.full_like(a, -1e9))
            attn_weights = F.softmax(logits, dim=-1)
            any_valid = valid.any(dim=-1, keepdim=True)
            attn_weights = torch.where(any_valid, attn_weights,
                                       torch.zeros_like(attn_weights))
        else:
            attn_weights = F.softmax(a, dim=-1)

        training = self.training if training is None else training
        attn_weights = F.dropout(attn_weights, p=self.dropout,
                                 training=training)

        aw = attn_weights.to(vh.dtype)
        if self.use_pairwise:
            output = torch.einsum("bhqk,bhkd->bhqd", aw, vh)
        else:
            output = torch.einsum("bhqk,bhqkd->bhqd", aw, v_sel)
        if self.use_riemann_sum:
            output = output * dt.to(vh.dtype)

        out = self.out_dense(self.combine_heads(output))
        out = self.activation(out)
        if not self.return_sequences:
            out = out[:, -1]
        if self.return_attention:
            return out, attn_weights
        return out

    # Configuration
    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, num_heads={self.num_heads}, "
                f"topk={self.topk}, euler_steps={self.euler_steps}, "
                f"delta_t={self.delta_t}, mass_mode={self.mass_mode!r}, "
                f"use_riemann_sum={self.use_riemann_sum}, "
                f"use_diffusion={self.use_diffusion}, "
                f"use_pairwise={self.use_pairwise}, dropout={self.dropout}, "
                f"use_bias={self.use_bias}, tau_epsilon={self.tau_epsilon}, "
                f"diffusion_strength={self.diffusion_strength}, "
                f"temporal_decay={self.temporal_decay}, "
                f"step_epsilon={self.step_epsilon}, "
                f"return_attention={self.return_attention}, "
                f"return_sequences={self.return_sequences}")
