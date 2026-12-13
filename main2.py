import argparse
import os
import torch
from jacobian_rank_estimation import Net, functional_dim_max, estimate_functional_dim
import time

DEFAULT_DEPTHS = [4, 5, 6]
DEFAULT_WIDTHS = [5, 10, 15]
N_PARAM_SAMPLES = 5000
INPUT_DIM = 5
OUTPUT_DIM = 1
SAVE_EVERY = 500 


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
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="Device to run on")
    p.add_argument("--resume", action="store_true",
                   help="Load the existing output file and run only the missing samples")
    args = p.parse_args()
    args.depth = parse_int_list(args.depth)
    args.width = parse_int_list(args.width)
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    print(f"device={device}, threads={torch.get_num_threads()}, depths={args.depth}, widths={args.width}")
    depth_tag = "-".join(str(d) for d in args.depth)
    width_tag = "-".join(str(w) for w in args.width)
    out_path = f"fig7_ranks_depth{depth_tag}_width{width_tag}_{N_PARAM_SAMPLES}param_samples.pt"
    results_fig7 = {}
    if args.resume:
        if not os.path.exists(out_path):
            raise FileNotFoundError(f"--resume given but {out_path} not found in {os.getcwd()}")
        results_fig7 = torch.load(out_path, weights_only=False)
        print("resuming from", out_path, {k: len(v) for k, v in results_fig7.items()})

    def save():
        # write to tmp file then rename, so kill mid-write can't corrupt last checkpoint
        tmp = out_path + ".tmp"
        torch.save(results_fig7, tmp)
        os.replace(tmp, out_path)

    t = time.perf_counter()
    for depth in args.depth:
        for hidden_width in args.width:
            bound = functional_dim_max(INPUT_DIM, hidden_width, depth)
            m = 100 * bound
            gen = torch.Generator(device=device).manual_seed(0)
            model = Net(
                input_dim=INPUT_DIM, 
                depth=depth, 
                hidden_layer_width=hidden_width, 
                output_dim=OUTPUT_DIM,
                activation_func="relu",
            )
            model.to(device)
            prev = results_fig7.get((depth, hidden_width))
            ranks = prev.tolist() if prev is not None else []
            if len(ranks) >= N_PARAM_SAMPLES:
                print(f"d={depth} n={hidden_width}: already complete, skipping")
                continue
            if ranks:
                # replay RNG of finished samples then recompute
                # last finished sample to confirm on same random stream
                for _ in range(len(ranks) - 1):
                    model.reset_params(generator=gen)
                    torch.randn(m, INPUT_DIM, generator=gen, device=device)
                model.reset_params(generator=gen)
                Z = torch.randn(m, INPUT_DIM, generator=gen, device=device)
                check, _ = estimate_functional_dim(model, Z)
                if check != ranks[-1]:
                    raise RuntimeError(f"resume check failed: sample {len(ranks) - 1} gave rank "
                                       f"{check}, saved {ranks[-1]}")
                print(f"d={depth} n={hidden_width}: resuming at sample {len(ranks)} (check passed)")
            for s in range(len(ranks), N_PARAM_SAMPLES):
                model.reset_params(generator=gen)
                Z = torch.randn(m, INPUT_DIM, generator=gen, device=device)
                rank, svdvals = estimate_functional_dim(model, Z)
                ranks.append(rank)
                if (s + 1) % SAVE_EVERY == 0 and (s + 1) < N_PARAM_SAMPLES:
                    results_fig7[(depth, hidden_width)] = torch.tensor(ranks)
                    save()
                    print(f"d={depth} n={hidden_width}: checkpoint {s + 1}/{N_PARAM_SAMPLES} "
                          f"({time.perf_counter() - t:.0f}s elapsed)")
            ranks = torch.tensor(ranks)
            results_fig7[(depth, hidden_width)] = ranks
            save()
            print(f"d={depth} n={hidden_width}: frac at bound = {(ranks == bound).float().mean():.3f}")
    print(f"Total time: {time.perf_counter() - t:.2f} seconds")
if __name__ == "__main__":
    main()