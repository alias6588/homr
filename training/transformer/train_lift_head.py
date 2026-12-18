"""
Fine-tunes only the lift (accidental) head; a GPU helps but is not needed.

This is train.py's `fine_tune` mode (everything frozen except `lift_emb` and `to_logits_lift`),
made cheap enough for a CPU: the encoder is frozen anyway, so its output is computed once per
staff, with the released ONNX encoder that homr itself runs, and cached on disk. Every epoch then
only runs the decoder, on the GPU when there is one. train.py with fine_tune=True would do the
same job end to end, but it needs the encoder as a PyTorch checkpoint and homr releases only ONNX.

    # 1. encoder outputs of the training staves, with train.py's augmentations
    python -m training.transformer.train_lift_head cache <cache dir> datasets/persian/index.txt ...
    #    (split over processes with --shard 0/8 ... --shard 7/8)
    # 2. the lift head, starting from the decoder rebuilt by training/onnx/onnx_to_checkpoint.py
    python -m training.transformer.train_lift_head train <cache dir> decoder.pth lift.pth
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch

from homr.simple_logging import eprint
from homr.transformer.configs import Config
from training.transformer.expand_lift import expand_lift_state

LENGTH_BUCKET = 64
BRANCHES = ("rhythms", "pitchs", "lifts", "articulations", "slurs", "positions", "mask")


def build_cache(
    cache_dir: Path,
    index_files: list[str],
    variants: int,
    limit: int | None,
    shard: tuple[int, int],
) -> None:
    from homr.transformer.encoder_inference import Encoder  # noqa: PLC0415
    from training.transformer.data_loader import DataLoader  # noqa: PLC0415

    config = Config()
    config.use_gpu_inference = False
    encoder = Encoder(config)
    lines: list[str] = []
    for index_file in index_files:
        lines.extend(line for line in Path(index_file).read_text().splitlines() if line.strip())
    random.Random(0).shuffle(lines)
    if limit:
        lines = lines[:limit]
    loader = DataLoader(lines, config, is_validation=False)
    cache_dir.mkdir(parents=True, exist_ok=True)
    part, parts = shard
    for variant in range(variants):
        for idx in range(part, len(loader), parts):
            target = cache_dir / f"{idx}-{variant}.pt"
            if target.exists():
                continue
            try:
                sample = loader[idx]  # a fresh random augmentation each time
            except KeyError as error:  # a token outside the model vocabulary, e.g. 'unstress'
                eprint(f"skipping staff {idx}: unknown token {error}")
                continue
            context = encoder.generate(sample["inputs"].unsqueeze(0).numpy())
            record = {k: sample[k] for k in BRANCHES}
            record["context"] = torch.from_numpy(context.astype(np.float16))
            tmp = target.with_suffix(".tmp")
            torch.save(record, tmp)
            os.replace(tmp, target)
            if idx % (200 * parts) == part:
                eprint(f"variant {variant}: {idx}/{len(loader)}")


def _lift_parameters(net: torch.nn.Module) -> list[torch.nn.Parameter]:
    return [*net.lift_emb.parameters(), *net.to_logits_lift.parameters()]


def load_decoder(decoder_state: str) -> torch.nn.Module:
    from training.architecture.transformer.decoder import get_decoder  # noqa: PLC0415

    decoder = get_decoder(Config())
    state = torch.load(decoder_state, map_location="cpu", weights_only=True)
    if (
        state["decoder.net.to_logits_lift.bias"].shape[0]
        != decoder.net.to_logits_lift.bias.shape[0]
    ):
        state = expand_lift_state(state)
    missing, unexpected = decoder.load_state_dict(
        {k[len("decoder.") :]: v for k, v in state.items()}, strict=False
    )
    if [k for k in missing if k != "note_mask"] or unexpected:
        raise ValueError(f"missing {missing}, unexpected {unexpected}")
    for parameter in decoder.parameters():
        parameter.requires_grad = False
    for parameter in _lift_parameters(decoder.net):
        parameter.requires_grad = True
    return decoder


def _batches(files: list[Path], batch_size: int) -> list[list[Path]]:
    return [files[i : i + batch_size] for i in range(0, len(files), batch_size)]


def _collate(paths: list[Path], device: torch.device) -> dict[str, torch.Tensor]:
    records = [torch.load(p, weights_only=True) for p in paths]
    # Trim the padding shared by the whole batch, like collate_trimmed in data_loader.py
    # Round up to a few fixed lengths: many distinct shapes fragment the CPU allocator
    length = int(max(r["mask"].sum() for r in records)) + 1
    length = min(-(-length // LENGTH_BUCKET) * LENGTH_BUCKET, records[0]["mask"].shape[0])
    batch = {k: torch.stack([r[k][:length] for r in records]) for k in BRANCHES}
    batch["context"] = torch.cat([r["context"] for r in records]).float()
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train(  # noqa: PLR0913
    cache_dir: Path,
    decoder_state: str,
    destination: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    validation_share: float = 0.05,
) -> None:
    torch.set_num_threads(os.cpu_count() or 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decoder = load_decoder(decoder_state).to(device)
    eprint(f"training on {device}")
    files = sorted(cache_dir.glob("*.pt"))
    # Split by staff, so no variant of a validation staff is trained on
    staves = sorted({f.name.split("-")[0] for f in files})
    random.Random(0).shuffle(staves)
    held_out = set(staves[: max(1, int(len(staves) * validation_share))])
    train_files = [f for f in files if f.name.split("-")[0] not in held_out]
    val_files = [f for f in files if f.name.split("-")[0] in held_out]
    eprint(f"{len(train_files)} training and {len(val_files)} validation samples")
    optimizer = torch.optim.AdamW(_lift_parameters(decoder.net), lr=learning_rate)
    best = float("inf")
    for epoch in range(epochs):
        decoder.train()
        random.Random(epoch).shuffle(train_files)
        for step, paths in enumerate(_batches(train_files, batch_size)):
            batch = _collate(paths, device)
            result = decoder(**batch)
            optimizer.zero_grad()
            result["loss"].backward()
            optimizer.step()
            if step % 50 == 0:
                eprint(f"epoch {epoch} step {step}: lift loss {result['loss_lift'].item():.4f}")
        loss, accuracy = evaluate(decoder, val_files, batch_size, device)
        eprint(f"epoch {epoch}: validation lift loss {loss:.4f}, lift accuracy {accuracy}")
        if loss < best:
            best = loss
            state = {"decoder." + k: v.cpu() for k, v in decoder.state_dict().items()}
            torch.save(state, destination)
            eprint("saved", destination)


@torch.no_grad()
def evaluate(
    decoder: torch.nn.Module, files: list[Path], batch_size: int, device: torch.device
) -> tuple[float, dict[str, float]]:
    """Validation lift loss and accuracy per lift class (teacher forced, like training)."""
    decoder.eval()
    inverse = {v: k for k, v in Config().lift_vocab.items()}
    correct: dict[str, int] = {}
    total: dict[str, int] = {}
    losses = []
    for paths in _batches(files, batch_size):
        batch = _collate(paths, device)
        result = decoder(**batch)
        losses.append(result["loss_lift"].item())
        predicted = result["logits"][2].argmax(-1)
        expected = batch["lifts"][:, 1:]
        valid = (
            batch["mask"][:, 1:].bool()
            if batch["mask"].shape[1] == batch["lifts"].shape[1]
            else batch["mask"].bool()
        )
        for token_id, name in inverse.items():
            if name in (".", "_"):
                continue
            where = (expected == token_id) & valid
            total[name] = total.get(name, 0) + int(where.sum())
            correct[name] = correct.get(name, 0) + int((predicted[where] == token_id).sum())
    accuracy = {name: round(correct[name] / total[name], 3) for name in total if total[name]}
    return float(np.mean(losses)) if losses else float("inf"), accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("cache", help="encoder outputs of the training staves")
    cache.add_argument("cache_dir", type=Path)
    cache.add_argument("index_files", nargs="+")
    cache.add_argument("--variants", type=int, default=1, help="augmented copies per staff")
    cache.add_argument("--limit", type=int, help="only the first N staves (shuffled)")
    cache.add_argument(
        "--shard", default="0/1", help="K/N: this process caches every N-th staff from K"
    )
    fit = commands.add_parser("train", help="fine-tune the lift head on the cache")
    fit.add_argument("cache_dir", type=Path)
    fit.add_argument("decoder_state", help="decoder .pth, 7 or 9 lift classes")
    fit.add_argument("destination", help="where to write the fine-tuned decoder .pth")
    fit.add_argument("--epochs", type=int, default=5)
    fit.add_argument("--batch-size", type=int, default=16)
    fit.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    if args.command == "cache":
        part, parts = (int(x) for x in args.shard.split("/"))
        if not 0 <= part < parts:
            parser.error("--shard must be K/N with 0 <= K < N")
        build_cache(args.cache_dir, args.index_files, args.variants, args.limit, (part, parts))
    else:
        train(
            args.cache_dir,
            args.decoder_state,
            args.destination,
            args.epochs,
            args.batch_size,
            args.lr,
        )


if __name__ == "__main__":
    main()
