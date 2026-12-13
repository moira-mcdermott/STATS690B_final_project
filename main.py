import argparse
import os
import torch
from jacobian_rank_estimation import Net, functional_dim_max, estimate_functional_dim
import time

DEFAULT_DEPTHS = [4, 5, 6]
DEFAULT_WIDTHS = [5, 10, 15]
N_PARAM_SAMPLES = 1000#5000
OUTPUT_DIM = 1


def parse_int_list(values):
    # accept --x 4, --x 4 5 6, --x 4,5,6, or --x [4, 5, 6]
    out = []
    for v in values:
        for tok in v.replace("[", " ").replace("]", " ").replace(",", " ").split():
            out.append(int(tok))
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--depth", nargs="+", default=[str(d) for d in DEFAULT_DEPTHS],
                   help="Depth(s) to run")
    p.add_argument("--width", nargs="+", default=[str(w) for w in DEFAULT_WIDTHS],
                   help="Hidden layer width(s) to run")
    p.add_argument("--activation", default="relu",
                   choices=["relu", "leaky_relu", "tanh", "hard_tanh"],
                   help="Activation function for hidden layers")
    p.add_argument("--init", default="he", choices=["he", "xavier"],
                   help="Weight init: he = N(0, 2/fan_in), xavier = N(0, 2/(fan_in+fan_out))")
    p.add_argument("--gain-mult", type=float, default=1.0,
                   help="Multiplier on the weight std (e.g. 0.1 or 10 for poorly-scaled init)")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="Device to run on")
    args = p.parse_args()
    args.depth = parse_int_list(args.depth)
    args.width = parse_int_list(args.width)
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    print(f"device={device}, threads={torch.get_num_threads()}, depths={args.depth}, widths={args.width}, "
          f"activation={args.activation}, init={args.init}, gain_mult={args.gain_mult:g}")
    depth_tag = "-".join(str(d) for d in args.depth)
    width_tag = "-".join(str(w) for w in args.width)
    init_tag = "" if (args.init == "he" and args.gain_mult == 1.0) else f"{args.init}_x{args.gain_mult:g}_"
    results_fig6 = {}
    t = time.perf_counter()
    for depth in args.depth:
        for hidden_width in args.width:
            input_dim = hidden_width
            bound = functional_dim_max(input_dim, hidden_width, depth)
            m = 100 * bound
            gen = torch.Generator(device=device).manual_seed(0)
            model = Net(
                input_dim=input_dim, 
                depth=depth, 
                hidden_layer_width=hidden_width, 
                output_dim=OUTPUT_DIM,
                activation_func=args.activation,
            )
            model.to(device)
            ranks = []
            for s in range(N_PARAM_SAMPLES):
                model.reset_params(generator=gen, init=args.init, gain_mult=args.gain_mult)
                Z = torch.randn(m, input_dim, generator=gen, device=device)
                rank, svdvals = estimate_functional_dim(model, Z)
                ranks.append(rank)
            ranks = torch.tensor(ranks)
            results_fig6[(depth, hidden_width)] = ranks
            torch.save(results_fig6, f"fig6_ranks_{args.activation}_{init_tag}depth{depth_tag}_width{width_tag}_{N_PARAM_SAMPLES}param_samples.pt")
            print(f"d={depth} n={hidden_width}: frac at bound = {(ranks == bound).float().mean():.3f}")
    print(f"Total time: {time.perf_counter() - t:.2f} seconds")
if __name__ == "__main__":
    main()