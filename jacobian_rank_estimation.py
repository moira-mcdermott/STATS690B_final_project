import torch
import torch.nn as nn
from torch.func import jacfwd, functional_call, vmap, grad
from functools import partial
import numpy as np
import matplotlib.pyplot as plt


torch.set_default_dtype(torch.float64)

# def estimate_functional_dim(model, Z):
#     def func_Z(p):
#         return functional_call(model, p, (Z,)).squeeze(-1) 

#     params = {k: v.detach() for k, v in model.named_parameters()}
#     jacobian = jacfwd(func_Z)(params)
#     J = torch.cat([g.reshape(Z.shape[0], -1) for g in jacobian.values()], dim=1)
#     #return torch.linalg.matrix_rank(J)
#     s = torch.linalg.svdvals(J)
#     tol = s.max() * max(J.shape) * torch.finfo(J.dtype).eps     # as used by np.linalg.matrix_rank()
#     return int((s > tol).sum()), s


def estimate_functional_dim(model, Z):
    params = {k: v.detach() for k, v in model.named_parameters()}

    def f(p, z): 
        return functional_call(model, p, (z.unsqueeze(0),)).squeeze()

    per_sample = vmap(grad(f), in_dims=(None, 0))(params, Z)      
    J = torch.cat([g.reshape(Z.shape[0], -1) for g in per_sample.values()], dim=1)

    s = torch.linalg.svdvals(J)
    tol = s.max() * max(J.shape) * torch.finfo(J.dtype).eps # as used by np.linalg.matrix_rank()
    return int((s > tol).sum()), s


def functional_dim_max(n0, n, d):
    # only for nets with scalar output and no bias on output
    return (n0*n + (d-2)*n*n + n)


def _resolve_activation_func(activation_func: str = "relu"):
    activation_funcs = {
        "relu": nn.ReLU,
        #"leaky_relu": nn.LeakyReLU,
        "leaky_relu": partial(nn.LeakyReLU, negative_slope=0.1),
        "tanh": nn.Tanh,
        #"hard_sigmoid": nn.Hardsigmoid,
        #"hard_tanh": nn.Hardtanh(min_val=0.0, max_val=1.0)
        "hard_tanh": partial(nn.Hardtanh, min_val=0.0, max_val=1.0),
    }

    activation_func = activation_func.lower()

    if activation_func not in activation_funcs:
        raise ValueError(
            f"Unsupported activation function: {activation_func}. "
            f"Choose from {list(activation_funcs.keys())}."
        )

    return activation_funcs[activation_func]()


class Net(nn.Module):
    def __init__(
        self,
        input_dim: int, 
        depth: int, 
        hidden_layer_width: int, 
        output_dim: int = 1,
        activation_func: str = "relu",
    ):
        super().__init__()

        dim_in = input_dim

        layers = []
        for _ in range(depth - 1):
            layers += [
                nn.Linear(dim_in, hidden_layer_width),
                _resolve_activation_func(activation_func),
            ]
            dim_in = hidden_layer_width

        layers.append(nn.Linear(dim_in, output_dim, bias=False))    # No bias in output layer

        self.net = nn.Sequential(*layers)
        self.reset_params()

    def reset_params(self, generator=None, bias_std=0.1, init="he", gain_mult=1.0):
        """
        Weights ~ N(0, std^2), biases ~ N(0, bias_std^2).
          init="he":     std = sqrt(2 / fan_in)
          init="xavier": std = sqrt(2 / (fan_in + fan_out))
        gain_mult multiplies the weight std.
        """
        for m in self.net:
            if isinstance(m, nn.Linear):
                fan_in, fan_out = m.in_features, m.out_features
                if init == "he":
                    std = (2.0 / fan_in) ** 0.5
                elif init == "xavier":
                    std = (2.0 / (fan_in + fan_out)) ** 0.5
                else:
                    raise ValueError(f"Unsupported init: {init}. Choose from ['he', 'xavier'].")
                std *= gain_mult
                with torch.no_grad():
                    m.weight.normal_(0.0, std, generator=generator)
                    if m.bias is not None:
                        m.bias.normal_(0.0, bias_std, generator=generator)

    def forward(self, x):
        return self.net(x)


PAPER_COLORS = ["#0173B2", "#DE8F05", "#029E73", "#D55E00", "#CC78BC"]

def _as_numpy(x):
    return x.cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _histogram(ranks):
    """Fraction of networks at each integer functional dimension."""
    ranks = _as_numpy(ranks).astype(int)
    values, counts = np.unique(ranks, return_counts=True)
    return values, counts / len(ranks)


def plot_functional_dims(
    results,
    input_dim=None,
    insets=None,
    inset_span=6,
    title=None,
    figsize=(9, 9),
    save_path=None,
):
    """
    results   : dict {(depth, width): ranks}
    input_dim : None -> n0 = width (Fig. 6); int -> fixed n0 (Fig. 7)
    insets    : optional list of (depth, width) panels to zoom in on near the bound
    inset_span: zoom window = [bound - inset_span*width, bound]
    """
    depths = sorted({d for d, _ in results})
    widths = sorted({w for _, w in results})
    colors = {w: PAPER_COLORS[i % len(PAPER_COLORS)] for i, w in enumerate(widths)}
    insets = set(insets or [])

    fig, axes = plt.subplots(len(depths), 1, figsize=figsize, squeeze=False)
    axes = axes[:, 0]

    for ax, d in zip(axes, depths):
        inset_list = []
        spans = []   # (min, max) of each width's cluster, used to find empty gaps
        for w in widths:
            if (d, w) not in results:
                continue
            n0 = w if input_dim is None else input_dim
            bound = functional_dim_max(n0, w, d)
            vals, frac = _histogram(results[(d, w)])
            spans.append((min(vals.min(), bound), max(vals.max(), bound)))

            ax.bar(vals, frac, width=1.0, color=colors[w], label=str(w), align="center", linewidth=0)
            frac_at_bound = frac[vals == bound].sum()           # 0 if no network attains the bound
            ax.plot(bound, frac_at_bound, "ko", markersize=4, zorder=5)

            if vals.max() > bound:
                print(f"WARNING depth={d} width={w}: rank {vals.max()} exceeds bound {bound}")
            if (d, w) in insets:
                inset_list.append((w, bound, vals, frac))

        ax.set_title(f"Depth {d}", loc="left", fontsize=11)
        ax.set_ylabel("Fraction of networks")
        ax.set_xlabel("Approximate functional dimension")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)

        # optional zoomed insets near the upper bound, placed in the empty gaps between clusters
        spans.sort()
        gaps = [(spans[i][1], spans[i + 1][0]) for i in range(len(spans) - 1)]
        for k, (w, bound, vals, frac) in enumerate(inset_list):
            lo = bound - inset_span * w
            if k < len(gaps):
                g0, g1 = gaps[k]
                pad = 0.12 * (g1 - g0)
                # x in data coords, y in axes fraction
                iax = ax.inset_axes([g0 + pad, 0.40, (g1 - g0) - 2 * pad, 0.52],
                                    transform=ax.get_xaxis_transform())
            else:
                iax = ax.inset_axes([0.30 + 0.32 * k, 0.40, 0.25, 0.52])
            keep = vals >= lo
            iax.bar(vals[keep], frac[keep], width=1.0, color=colors[w], linewidth=0)
            iax.plot(bound, frac[vals == bound].sum(), "ko", markersize=3)
            iax.set_xlim(lo - 0.5, bound + 0.5)
            iax.tick_params(labelsize=7)
            iax.set_yticks([])
            iax.set_title(f"width {w}", fontsize=8)

    axes[0].legend(title="Width", loc="upper left", frameon=True)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig, axes

       