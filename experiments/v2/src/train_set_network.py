"""Candidate-set network: permutation equivariant, fitting/tuning entity disjoint.

The GPU path keeps normalized features on the GPU, padding using gather indices.
The bounded loader avoids the concatenate peak of the original feature loader.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train import scores


class SetMatcher(nn.Module):
    def __init__(self, features=192, width=96):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(features, 128), nn.GELU(), nn.Linear(128, width), nn.GELU())
        self.decode = nn.Sequential(nn.Linear(width * 3, 96), nn.GELU(), nn.Dropout(.05), nn.Linear(96, 1))
        nn.init.constant_(self.decode[-1].bias, -3.)

    def forward(self, x, valid):
        e = self.encode(x)
        mean = (e * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        maximum = e.masked_fill(~valid.unsqueeze(-1), -1e4).amax(1)
        maximum = torch.where(valid.any(1, keepdim=True), maximum, 0.)
        message = torch.cat([e, mean.unsqueeze(1).expand_as(e), maximum.unsqueeze(1).expand_as(e)], dim=-1)
        return self.decode(message).squeeze(-1)


def bounded_load(directory, out):
    files = sorted(p for p in Path(directory).glob('*.npz') if p.stem.isdigit())
    if not files:
        raise ValueError('No feature shards')
    meta, ys, groups, identifiers, sizes = [], [], [], [], []
    for path in files:
        with np.load(path) as z:
            ys.append(z['y']); groups.append(z['group'] + len(meta)); identifiers.append(z['ids'])
            meta.extend(json.loads(str(z['meta']))); sizes.append(len(ys[-1]))
    x = np.memmap(out / 'normalized_features.bin', dtype='float32', mode='w+', shape=(sum(sizes), 192))
    offset = 0
    for path, size in zip(files, sizes):
        with np.load(path) as z:
            values = z['X']
            if values.shape != (size, 192) or not np.isfinite(values).all():
                raise ValueError('Invalid feature shard')
            x[offset:offset+size] = values
            offset += size
    return x, np.concatenate(ys), np.concatenate(groups), np.concatenate(identifiers), meta


def padded(x, y, offsets, references):
    """Gather full candidate sets without dropping hard negatives or blocking misses."""
    counts = offsets[np.asarray(references) + 1] - offsets[references]
    size = max(1, int(counts.max(initial=0)))
    indices = offsets[references, None] + np.arange(size)[None, :]
    valid = np.arange(size)[None, :] < counts[:, None]
    indices = np.where(valid, indices, 0)
    if isinstance(x, torch.Tensor):
        index = torch.as_tensor(indices, device=x.device)
        mask = torch.as_tensor(valid, device=x.device)
        return x[index], y[index], mask
    return (torch.from_numpy(x[indices].copy()), torch.from_numpy(y[indices].astype('float32')), torch.from_numpy(valid))


def predict(model, x, y, offsets, references, batch):
    model.eval()
    probability = []
    with torch.inference_mode():
        for start in range(0, len(references), batch):
            features, _, valid = padded(x, y, offsets, references[start:start + batch])
            probability.append(torch.sigmoid(model(features, valid))[valid].cpu().numpy())
    return np.concatenate(probability)


def main(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device('cuda' if a.device == 'auto' and torch.cuda.is_available() else ('cpu' if a.device == 'auto' else a.device))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not visible; GPU device access requires the authorized outside-sandbox run')
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a fresh neural output directory')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    x, y, group, ids, meta = bounded_load(a.features, out)
    fold = np.asarray([r['fold'] for r in meta])
    assert not any(r.get('audit_only', False) for r in meta)
    assert len({r['entity_id'] for r in meta}) == len(meta)
    fitting = np.flatnonzero(fold < 6)
    tuning = np.flatnonzero((fold >= 6) & (fold < 8))
    offsets = np.r_[0, np.cumsum(np.bincount(group, minlength=len(meta)))]
    assert np.all(group[:-1] <= group[1:])
    total, square, count = np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0
    for start in range(0, len(x), 8192):
        view = x[start:start + 8192]
        view[:] = np.sign(view) * np.log1p(np.abs(view))
        fit = view[fold[group[start:start + len(view)]] < 6]
        total += fit.sum(axis=0, dtype=np.float64)
        square += np.square(fit, dtype=np.float64).sum(axis=0)
        count += len(fit)
    mean = (total / count).astype(np.float32)
    scale = np.sqrt(np.maximum(square / count - mean.astype(np.float64) ** 2, 1e-6)).astype(np.float32)
    for start in range(0, len(x), 8192):
        x[start:start + 8192] = np.clip((x[start:start + 8192] - mean) / scale, -10, 10)
    np.savez(out / 'normalization.npz', mean=mean, scale=scale)
    use = (fold[group] >= 6) & (fold[group] < 8)
    remap = np.full(len(meta), -1, dtype=np.int32); remap[tuning] = np.arange(len(tuning))
    tuning_y, tuning_g, tuning_ids = y[use], remap[group[use]], ids[use]
    tuning_meta = [meta[i] for i in tuning]
    x.flush()
    if device.type == 'cuda':
        gpu_x = torch.tensor(x, device=device)
        del x
        x = gpu_x
        y_device = torch.tensor(y, dtype=torch.float32, device=device)
    else:
        y_device = y
    model = SetMatcher(width=a.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.rate, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=a.rate / 20)
    best, best_report, stale = -1., None, 0
    history = []
    print(json.dumps({'status':'loaded', 'device':str(device), 'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None, 'pairs':len(y), 'fit_entities':len(fitting), 'tuning_entities':len(tuning), 'parameters':sum(p.numel() for p in model.parameters()),'seconds':time.time()-started}), flush=True)
    for epoch in range(a.epochs):
        model.train(); order = rng.permutation(fitting); loss_sum = 0.
        for start in range(0, len(order), a.batch):
            features, labels, valid = padded(x, y_device, offsets, order[start:start + a.batch])
            logits = model(features, valid)
            losses = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none')
            loss = ((losses * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            loss_sum += float(loss.detach())
        scheduler.step()
        probability = predict(model, x, y_device, offsets, tuning, a.batch)
        thresholds = np.arange(.1, .996, .01)
        curve = [scores(tuning_y, probability, tuning_g, tuning_meta, float(t))['macro_f05'] for t in thresholds]
        threshold = float(thresholds[int(np.argmax(curve))])
        metric = scores(tuning_y, probability, tuning_g, tuning_meta, threshold)
        current = {'epoch': epoch + 1, 'threshold': threshold, 'tuning': metric, 'loss_sum': loss_sum, 'seconds': time.time() - started}
        history.append(current); print(json.dumps(current), flush=True)
        if metric['macro_f05'] > best:
            best = metric['macro_f05']; best_report = current; stale = 0
            torch.save(model.state_dict(), out / 'model.pt')
            np.savez_compressed(out / 'tuning_predictions.npz', prob=probability, y=tuning_y, group=tuning_g, ids=tuning_ids)
        else:
            stale += 1
        (out / 'report.json').write_text(json.dumps({**best_report, 'architecture': 'shared pair encoder with mean/max candidate-set messages', 'config':vars(a), 'parameters':sum(p.numel() for p in model.parameters()), 'device':str(device), 'history':history}, indent=2))
        if stale >= a.patience:
            break
    (out / 'tuning_entities.json').write_text(json.dumps(tuning_meta))
    (out / 'provenance.json').write_text(json.dumps({'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'fitting_folds':[0,1,2,3,4,5], 'tuning_folds':[6,7], 'fit_entities':len(fitting),'tuning_entities':len(tuning),'private_score_measured':False},indent=2))
    if device.type == 'cpu':
        del x
    (out / 'normalized_features.bin').unlink()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', required=True); p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, default=4); p.add_argument('--batch', type=int, default=128)
    p.add_argument('--epochs', type=int, default=40); p.add_argument('--rate', type=float, default=.001)
    p.add_argument('--width',type=int,default=96); p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=417); p.add_argument('--patience',type=int,default=10)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    main(p.parse_args())
