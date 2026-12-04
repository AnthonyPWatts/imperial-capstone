"""Train independent neural surfaces for each chronological cutoff and seed on the CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import math
import os
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from torch import nn

from study_data import FUNCTIONS, RUNTIME, challengers, official, write_json

KINDS = ("sine", "residual", "radial", "product")
EXTRA_KINDS = ("fourier_residual", "gated_experts", "deepset_free", "deepset_square", "single_index", "x1_only",
               "positive_raw", "positive_log")
SEEDS = (11, 42, 73)
MILESTONES = (64, 256, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)


class Surfaces(nn.Module):
    """Each batch slice owns its weights. Matching seeds start identically across cutoffs."""

    def __init__(self, kind, dimension, train_x, counts, seeds, width=24, offsets=None, signs=None):
        super().__init__()
        self.kind = kind
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.generators = [torch.Generator().manual_seed(seed) for seed in seeds]
        if kind in ("positive_raw","positive_log"):
            source_count=4
            centres=[]
            for i,g in enumerate(self.generators):
                idx=torch.randperm(counts[i],generator=g)[:source_count]
                centres.append(train_x[i,idx].clamp(-.999,.999).atanh())
            self.source_centres=nn.Parameter(torch.stack(centres))
            self.source_log_width=nn.Parameter(torch.stack([
                torch.empty(source_count,dimension).uniform_(-1.1,-.15,generator=g) for g in self.generators]))
            self.source_log_height=nn.Parameter(torch.zeros(len(seeds),source_count))
            self.register_buffer("target_offset",torch.as_tensor(offsets,dtype=torch.float32)[:,None])
            return
        if kind in ("single_index","x1_only"):
            if kind=="single_index":
                vector=torch.stack([torch.randn(dimension,generator=g) for g in self.generators])
                self.direction=nn.Parameter(vector)
            self.layer(1,width,1.)
            self.layer(width,width,math.sqrt(3/width))
            self.layer(width,1,1/math.sqrt(width))
            return
        if kind in ("deepset_free", "deepset_square"):
            self.layer(1, width, 1.)
            self.layer(width, width, math.sqrt(3 / width))
            if kind == "deepset_square":
                self.layer(width, 1, 1 / math.sqrt(width))
                self.register_buffer("target_offset", torch.as_tensor(offsets, dtype=torch.float32)[:,None])
                self.register_buffer("score_sign", torch.as_tensor(signs, dtype=torch.float32)[:,None])
            else:
                self.layer(width, width, math.sqrt(3 / width))
                self.layer(width, 1, 1 / math.sqrt(width))
            return
        if kind == "fourier_residual":
            bands = torch.logspace(-1, 1, width)
            projection = torch.stack([torch.randn((dimension, width), generator=g) * bands
                                      for g in self.generators])
            self.register_buffer("frequencies", projection)
            self.layer(dimension + 2*width, width, 1 / math.sqrt(width))
            for _ in range(6):
                self.layer(width, width, math.sqrt(3 / width))
            self.layer(width, 1, 1 / math.sqrt(width))
            return
        if kind == "gated_experts":
            self.layer(dimension, 3, 1 / math.sqrt(dimension))
            for _ in range(3):
                self.layer(dimension, width, 1 / math.sqrt(dimension))
                self.layer(width, 1, 1 / math.sqrt(width))
            return
        if kind == "radial":
            centres = []
            for i, gen in enumerate(self.generators):
                observed = train_x[i, :counts[i]]
                picked = observed[torch.randint(len(observed), (width // 2,), generator=gen)]
                uniform = torch.rand((width - len(picked), dimension), generator=gen) * 2 - 1
                centres.append(torch.cat([picked, uniform]))
            self.centres = nn.Parameter(torch.stack(centres))
            initial_widths = torch.log(torch.linspace(.07, .9, width))[None, :, None]
            self.log_width = nn.Parameter(initial_widths.expand(len(seeds), -1, dimension).clone())
            self.layer(width + dimension, 1, 1 / math.sqrt(width))
            return
        hidden = (dimension, width, width, width, 1)
        for i, (n_in, n_out) in enumerate(zip(hidden, hidden[1:])):
            if kind == "sine":
                bound = 1 / n_in if i == 0 else math.sqrt(6 / n_in) / 8
            else:
                bound = math.sqrt(6 / (n_in + n_out))
            self.layer(n_in, n_out, bound)

    def layer(self, n_in, n_out, bound):
        def sample(shape):
            return torch.stack([torch.empty(shape).uniform_(-bound, bound, generator=g)
                                for g in self.generators])
        self.weights.append(nn.Parameter(sample((n_in, n_out))))
        self.biases.append(nn.Parameter(sample((1, n_out))))

    def affine(self, x, layer):
        return torch.bmm(x, self.weights[layer]) + self.biases[layer]

    def log_source_sum(self,x):
        centres=1.25*self.source_centres.tanh()
        widths=self.source_log_width.clamp(-4.,1.4).exp()
        delta=(x[:,:,None]-centres[:,None])/widths[:,None]
        log_bumps=self.source_log_height[:,None]-.5*delta.square().sum(-1)
        return torch.logsumexp(log_bumps,dim=2)

    def forward(self, x):
        if self.kind in ("positive_raw","positive_log"):
            return self.log_source_sum(x).clamp(max=16.).exp()-self.target_offset
        if self.kind in ("single_index","x1_only"):
            if self.kind=="single_index":
                direction=nn.functional.normalize(self.direction,dim=1)
                z=torch.bmm(x,direction[:,:,None])
            else:
                z=x[:,:,:1]
            h=torch.sin(5*self.affine(z,0))
            return self.affine(h+.5*self.affine(h,1).tanh(),2).squeeze(-1)
        if self.kind in ("deepset_free", "deepset_square"):
            batch, rows, dimensions = x.shape
            scalar = x.reshape(batch,rows*dimensions,1)
            fields = self.affine(self.affine(scalar,0).tanh(),1).tanh()
            pooled = fields.reshape(batch,rows,dimensions,-1).sum(2)
            if self.kind == "deepset_square":
                root = self.affine(pooled,2).squeeze(-1)
                return self.score_sign*root.square()-self.target_offset
            return self.affine(self.affine(pooled,2).tanh(),3).squeeze(-1)
        if self.kind == "fourier_residual":
            phases = torch.bmm(x, self.frequencies) * math.pi
            h = self.affine(torch.cat([x, phases.sin(), phases.cos()], dim=-1), 0).tanh()
            for i in range(1, 7):
                h = h + .25 * self.affine(h, i).tanh()
            return self.affine(h, 7).squeeze(-1)
        if self.kind == "gated_experts":
            gate = self.affine(x, 0).softmax(dim=-1)
            experts = [self.affine(self.affine(x, i).tanh(), i+1) for i in (1, 3, 5)]
            return (gate * torch.cat(experts, dim=-1)).sum(-1)
        if self.kind == "radial":
            widths = self.log_width.clamp(-5, 2).exp()
            displacement = (x[:, :, None] - self.centres[:, None]) / widths[:, None]
            bumps = (-.5 * displacement.square().sum(-1)).exp()
            return self.affine(torch.cat([x, bumps], dim=-1), 0).squeeze(-1)
        h = self.affine(x, 0)
        if self.kind == "sine":
            h = torch.sin(12 * h)
            for i in (1, 2):
                h = torch.sin(8 * self.affine(h, i))
        elif self.kind == "residual":
            h = torch.tanh(h)
            for i in (1, 2):
                h = h + .5 * torch.tanh(self.affine(h, i))
        else:
            h = torch.tanh(h)
            h = torch.tanh(self.affine(h, 1)) * (1 + torch.tanh(self.affine(h, 2)))
        return self.affine(h, 3).squeeze(-1)


def prepare(x, y, rounds, cutoffs, seeds, shuffle_key=None):
    layout = [(c, s) for c in cutoffs for s in seeds]
    counts = [int(np.count_nonzero(rounds <= c)) for c, _ in layout]
    train_x = torch.zeros(len(layout), max(counts), x.shape[1])
    train_y = torch.zeros(len(layout), max(counts))
    mask = torch.zeros_like(train_y)
    centres, scales = [], []
    for i, n in enumerate(counts):
        centre, scale = y[:n].mean(), max(y[:n].std(), 1e-12)
        train_x[i, :n] = torch.tensor(2 * x[:n] - 1, dtype=torch.float32)
        target = y[:n]
        if shuffle_key is not None:
            target = np.random.default_rng(shuffle_key + layout[i][0]).permutation(target)
        train_y[i, :n] = torch.tensor((target - centre) / scale, dtype=torch.float32)
        mask[i, :n] = 1
        centres.append(centre)
        scales.append(scale)
    return layout, counts, train_x, train_y, mask, np.array(centres), np.array(scales)


SLICE_AXES = ((0,1),(0,1),(1,2),(1,2),(2,3),(0,4),(0,2),(1,4))


def record_slices(path, function, epoch, model, x, y, rounds, layout, centres, scales):
    axes = SLICE_AXES[function-1]
    grid = np.linspace(0, .999999, 41)
    a,b = np.meshgrid(grid,grid,indexing="xy")
    anchors = []
    for cutoff, _ in layout:
        train = rounds <= cutoff
        anchors.append(x[train][np.argmax(y[train])])
    points = np.repeat(np.array(anchors)[:,None], a.size, axis=1)
    points[:,:,axes[0]] = a.ravel()
    points[:,:,axes[1]] = b.ravel()
    result = []
    with torch.no_grad():
        for block in np.array_split(points, math.ceil(a.size/64), axis=1):
            z = torch.tensor(2*block-1, dtype=torch.float32)
            result.append(model(z).numpy()*scales[:,None]+centres[:,None])
    fields = np.concatenate(result,axis=1).reshape(len(layout),len(grid),len(grid))
    np.savez_compressed(path/f"slices-{epoch}.npz", axes=axes, grid=grid, layout=layout,
                        anchors=anchors, scores=fields)


def audit_archive(path, function, epoch, model, x, rounds, layout, centres, scales, archive):
    """Assess new archive coordinates without exposing their labels to the optimiser."""
    from scipy.spatial.distance import cdist
    ax, ay = archive
    raw = []
    with torch.no_grad():
        for block in np.array_split(ax, math.ceil(len(ax)/64)):
            z = torch.tensor(2*block-1, dtype=torch.float32).expand(len(layout),-1,-1)
            raw.append(model(z).numpy()*scales[:,None]+centres[:,None])
    predictions = np.concatenate(raw,axis=1)
    results = []
    for i,(cut,seed) in enumerate(layout):
        dist = cdist(ax,x[rounds<=cut]).min(1)
        remote = dist>=np.median(dist)
        err = abs(predictions[i]-ay)
        results.append(dict(cutoff=cut,seed=seed,mae=float(err.mean()),
                            near_mae=float(err[~remote].mean()),far_mae=float(err[remote].mean()),
                            median_abs=float(np.median(err)),p90=float(np.quantile(err,.9))))
    write_json(path/f"archive-{epoch}.json",dict(function=function,epoch=epoch,rows=len(ay),models=results))


def train(job):
    function, kind, cutoffs, seeds, stop, label, width, decay, shuffle, slices, audit, permutation = job
    torch.set_num_threads(1)
    start = perf_counter()
    x, y, rounds = official(function)
    layout, counts, tx, ty, mask, centres, scales = prepare(
        x, y, rounds, cutoffs, seeds, 7000 + 71 * function + 104729*permutation if shuffle else None)
    signs = [np.sign(y[:n].mean()) for n in counts]
    if kind in ("positive_log","positive_raw") and np.min(y[:max(counts)])<=0:
        raise ValueError("The positive source network requires positive training scores")
    if kind == "deepset_square" and any(np.min(sign*y[:n]) <= 0 for sign,n in zip(signs,counts)):
        raise ValueError("The squared network requires one target sign in each training fold")
    model = Surfaces(kind, x.shape[1], tx, counts, [s for _, s in layout], width, centres/scales, signs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=decay)
    path = RUNTIME / label / f"f{function}-{kind}"
    path.mkdir(parents=True, exist_ok=True)
    state_path = path / "latest.pt"
    spec = {"function": function, "kind": kind, "cutoffs": list(cutoffs), "seeds": list(seeds),
            "width": width, "learning_rate": .001, "weight_decay": decay}
    if shuffle:
        spec["shuffle_training_targets"] = True
        if permutation:
            spec["permutation"] = permutation
    if slices:
        spec["record_slices"] = True
    if audit:
        from transfer_check import external
        _, _, coordinates, cols = external(function)
        archive = coordinates[cols].to_numpy(), coordinates.y.to_numpy()
        spec["audit_archive"] = True
    history = []
    epoch = 0
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if saved["spec"] != spec:
            raise ValueError("Checkpoint configuration differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch, history = saved["epoch"], saved["history"]
    if epoch > stop:
        raise ValueError(f"Requested stop at {stop} precedes saved epoch {epoch}")
    if (epoch == stop and (path/"completion.json").exists() and (path/"trace.json").exists()
            and (10 not in cutoffs or (path/"surface.npz").exists())):
        from json import loads
        done=loads((path/"completion.json").read_bytes())
        if done["spec"] == spec and done["epoch"] == epoch:
            return function, kind, epoch, 0.
    start_epoch = epoch
    if kind=="positive_log":
        # Padded targets carry zero loss weight. The positive observed targets are y / training SD.
        log_target=(ty+model.target_offset).clamp_min(1e-12).log()
    marks = set(MILESTONES) | {stop}
    test = torch.tensor(2 * x[rounds > 0] - 1, dtype=torch.float32).expand(len(layout), -1, -1)
    while epoch < stop:
        optimizer.zero_grad(set_to_none=True)
        residual = model.log_source_sum(tx)-log_target if kind=="positive_log" else model(tx)-ty
        loss = (residual.square()*mask).sum(1)/mask.sum(1)
        loss.sum().backward()
        optimizer.step()
        epoch += 1
        if epoch not in marks:
            continue
        with torch.no_grad():
            train_mse = ((model(tx) - ty).square() * mask).sum(1) / mask.sum(1)
            raw = model(test).numpy() * scales[:, None] + centres[:, None]
        if not np.isfinite(raw).all() or not np.isfinite(train_mse.numpy()).all():
            raise ValueError(f"Non-finite checkpoint: F{function}/{kind}/{epoch}")
        if kind=="single_index":
            direction=nn.functional.normalize(model.direction.detach(),dim=1).square().numpy()
        for idx, (cutoff, seed) in enumerate(layout):
            history.append({"epoch": epoch, "cutoff": cutoff, "seed": seed,
                            "train_nrmse": float(train_mse[idx].sqrt()),
                            "future": raw[idx, cutoff:].tolist()})
            if kind=="single_index":
                history[-1]["direction_fraction"]=direction[idx].tolist()
        if audit:
            audit_archive(path,function,epoch,model,x,rounds,layout,centres,scales,archive)
        if slices:
            record_slices(path,function,epoch,model,x,y,rounds,layout,centres,scales)
        checkpoint = dict(spec=spec, epoch=epoch, model=model.state_dict(),
                          optimizer=optimizer.state_dict(), history=history)
        tmp = state_path.with_suffix(".tmp")
        torch.save(checkpoint, tmp)
        tmp.replace(state_path)
        write_json(path / "trace.json", {"spec": spec, "epoch": epoch, "history": history})
    if 10 in cutoffs:
        points = challengers(function, x, y)
        predictions = []
        with torch.no_grad():
            for block in np.array_split(points, math.ceil(len(points) / 64)):
                z = torch.tensor(2 * block - 1, dtype=torch.float32).expand(len(layout), -1, -1)
                predictions.append(model(z).numpy() * scales[:, None] + centres[:, None])
        full = np.concatenate(predictions, axis=1)[[c == 10 for c, _ in layout]]
        if not np.isfinite(full).all():
            raise ValueError("Non-finite full-fit surface")
        np.savez_compressed(path / "surface.npz", points=points, scores=full, seeds=seeds, epoch=epoch)
    details = {"spec": spec, "epoch": epoch, "start_epoch": start_epoch,
               "elapsed_seconds": perf_counter() - start, "completed_utc": datetime.now(timezone.utc).isoformat(),
               "torch": str(torch.__version__), "parameters_per_network": sum(p.numel() for p in model.parameters()) // len(layout)}
    write_json(path / "completion.json", details)
    return function, kind, epoch, round(details["elapsed_seconds"], 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--functions", nargs="+", type=int, default=FUNCTIONS, choices=range(1, 9))
    parser.add_argument("--kinds", nargs="+", choices=KINDS + EXTRA_KINDS, default=KINDS)
    parser.add_argument("--cutoffs", nargs="+", type=int, default=list(range(11)), choices=range(11))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--shuffle-targets", action="store_true")
    parser.add_argument("--permutation", type=int, default=0, help="Independent fold-local shuffle index")
    parser.add_argument("--record-slices", action="store_true")
    parser.add_argument("--audit-archive", action="store_true")
    parser.add_argument("--label", default="neural")
    args = parser.parse_args()
    if (min(args.epochs, args.workers, args.width) < 1 or args.weight_decay < 0
            or args.permutation < 0 or (args.permutation and not args.shuffle_targets)
            or Path(args.label).name != args.label):
        parser.error("Check the training dimensions, weight decay and output label.")
    jobs = [(f, k, tuple(args.cutoffs), tuple(args.seeds), args.epochs, args.label,
             args.width, args.weight_decay, args.shuffle_targets, args.record_slices, args.audit_archive, args.permutation)
            for f in args.functions for k in args.kinds]
    print(f"Starting {len(jobs)} training jobs at {datetime.now(timezone.utc).isoformat()}", flush=True)
    if args.workers == 1:
        for job in jobs:
            print("Completed", *train(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(train, job) for job in jobs]
            for future in as_completed(futures):
                print("Completed", *future.result(), flush=True)


if __name__ == "__main__":
    main()
