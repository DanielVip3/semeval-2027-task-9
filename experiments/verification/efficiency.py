"""Measure English Subtask 1 learning curves with matched article subsets."""

from contextlib import contextmanager
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup

from . import ablation as shared
import common


ARMS = ("nli", "multilabel")
LABELS = common.CLASSES
LABEL_COUNT = len(LABELS)
LEVELS = (25, 50, 100)
KINDS = {"nli": "NLI verifier", "multilabel": "Multilabel classifier"}
PROTOCOL = "SAMPLE-EN-ST1-001"


def article_subset(rows, article_ids):
    return rows.loc[rows["article_id"].isin(article_ids)].reset_index(drop=True)


def subsets_for_fit(fit, seed, pilot):
    ids = sorted(fit["article_id"].unique())
    random.Random(seed).shuffle(ids)
    if pilot:
        return {"pilot": sorted(ids[:8])}
    return {str(level): sorted(ids[:(len(ids) * level + 50) // 100]) for level in LEVELS}


def validation_for_mode(rows, pilot):
    if not pilot:
        return rows
    ids = sorted(rows["article_id"].unique())
    return article_subset(rows, random.Random(1).sample(ids, 5))


def definition_hypotheses():
    return [row["definitions"] for row in shared.make_hypotheses(seed=27)]


class ParagraphDataset(Dataset):
    """Keep 14 NLI pairs together so each batch represents the same paragraphs."""

    def __init__(self, rows, tokenizer, hypotheses, model_kind, max_length):
        self.labels = shared.targets(rows).astype(np.float32)
        self.nli = model_kind == "nli"
        hyp_ids = tokenizer(hypotheses, add_special_tokens=False)["input_ids"]
        premise_budget = max_length - max(map(len, hyp_ids)) - tokenizer.num_special_tokens_to_add(pair=True)
        if premise_budget < 1:
            raise ValueError("The longest hypothesis leaves no room for the premise.")
        original_ids = tokenizer(rows["premise"].tolist(), add_special_tokens=False,
                                 verbose=False)["input_ids"]
        self.truncated = sum(len(ids) > premise_budget for ids in original_ids)
        premise_ids = [ids[:premise_budget] for ids in original_ids]
        second_sequences = hyp_ids if self.nli else [None]
        include_types = "token_type_ids" in tokenizer.model_input_names

        self.examples = []
        for premise in premise_ids:
            group = []
            for second in second_sequences:
                tokens = tokenizer.build_inputs_with_special_tokens(premise, second)
                feature = {"input_ids": tokens}
                if include_types:
                    feature["token_type_ids"] = tokenizer.create_token_type_ids_from_sequences(
                        premise, second
                    )
                group.append(feature)
            self.examples.append(group)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.examples[index], self.labels[index]


def make_loader(rows, tokenizer, hypotheses, model_kind, settings, train=False):
    data = ParagraphDataset(rows, tokenizer, hypotheses, model_kind, settings["max_length"])

    def collate(examples):
        groups, targets = zip(*examples)
        labels = torch.from_numpy(np.stack(targets))
        return [feature for group in groups for feature in group], labels

    return DataLoader(data, batch_size=settings["paragraph_batch"], shuffle=train,
                      generator=torch.Generator().manual_seed(settings["model_seed"]),
                      collate_fn=collate)


def load_model(kind, device, checkpoint=None):
    if checkpoint is None:
        source = shared.MODEL_ID
        options = {"revision": shared.MODEL_REVISION}
    else:
        source = str(checkpoint)
        options = {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=False, **options)
    if checkpoint is None and kind == "multilabel":
        options.update(
            num_labels=LABEL_COUNT, ignore_mismatched_sizes=True,
            id2label=dict(enumerate(LABELS)),
            label2id={label: i for i, label in enumerate(LABELS)},
            problem_type="multi_label_classification",
        )
    model = AutoModelForSequenceClassification.from_pretrained(
        source, use_safetensors=True, dtype=torch.float32, **options
    ).to(device)
    return model, tokenizer


def logit_chunks(model, tokenizer, features, kind, device, max_pairs):
    width = max_pairs if kind == "nli" else len(features)
    for start in range(0, len(features), width):
        batch = tokenizer.pad(features[start:start + width], padding=True, return_tensors="pt")
        with shared.autocast(device):
            logits = (shared.entailment_logit(model, batch, device) if kind == "nli"
                      else model(**batch.to(device)).logits.float())
        yield start, logits


@torch.inference_mode()
def predict(model, tokenizer, loader, kind, device, max_pairs):
    model.eval()
    scores = [logits.cpu().numpy() for features, _ in loader
              for _, logits in logit_chunks(model, tokenizer, features, kind, device, max_pairs)]
    z = np.concatenate(scores, axis=0).reshape(-1, LABEL_COUNT)
    if not np.isfinite(z).all() or len(z) != len(loader.dataset):
        raise ValueError("Unexpected validation or test scores.")
    return z


def read_json(path):
    return json.loads(path.read_text())


def train_arm(fit, val, hypotheses, kind, settings, location, device):
    location.mkdir(parents=True, exist_ok=True)
    checkpoint = location / "best"
    complete = location / "complete.json"
    if complete.is_file():
        record = read_json(complete)
        if record["checkpoint"] != shared.checkpoint_signature(str(checkpoint)):
            raise ValueError(f"Recorded checkpoint changed for {location.name}.")
        print(f"Reusing {location.parent.name}/{location.name}")
        return record

    start_time = perf_counter()
    common.seed_everything(settings["model_seed"])
    model, tokenizer = load_model(kind, device)
    fit_loader = make_loader(fit, tokenizer, hypotheses, kind, settings, train=True)
    val_loader = make_loader(val, tokenizer, hypotheses, kind, settings)
    validation_targets = shared.targets(val)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=.01)
    total_steps = len(fit_loader) * settings["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096,
                                  enabled=shared.compute_dtype(device) == torch.float16)
    best_ap, best_epoch, best_logits = -1., 0, None
    history = []

    with TemporaryDirectory(prefix="sample-efficiency-best-") as temp:
        best_dir = Path(temp)
        for epoch in range(1, settings["epochs"] + 1):
            model.train()
            losses = []
            skipped = 0
            for features, labels in fit_loader:
                optimizer.zero_grad(set_to_none=True)
                targets = labels.to(device)
                if kind == "nli":
                    targets = targets.ravel()
                batch_loss = torch.zeros((), device=device)
                for start, logits in logit_chunks(model, tokenizer, features, kind, device,
                                                  settings["nli_micro_batch"]):
                    y = targets[start:start + len(logits)]
                    loss = binary_cross_entropy_with_logits(logits.float(), y, reduction="sum")
                    loss = loss / targets.numel()
                    scaler.scale(loss).backward()
                    batch_loss += loss.detach()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                else:
                    skipped += 1
                losses.append(batch_loss.cpu().item())

            logits = predict(model, tokenizer, val_loader, kind, device, settings["nli_micro_batch"])
            ap = float(average_precision_score(validation_targets, logits, average="micro"))
            if not np.isfinite(losses).all() or not np.isfinite(ap):
                raise ValueError(f"Non-finite training metrics for {kind}, epoch {epoch}.")
            if ap > best_ap:
                best_ap, best_epoch, best_logits = ap, epoch, logits
                model.save_pretrained(best_dir, safe_serialization=True)
                tokenizer.save_pretrained(best_dir)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                            "validation_micro_ap": ap, "steps": len(fit_loader),
                            "skipped_steps": skipped})
            pd.DataFrame(history).to_csv(location / "training_history.csv", index=False)
            print(f"{location.parent.name}/{kind} epoch {epoch}/{settings['epochs']}: "
                  f"validation Micro-AP {ap:.4f}, skipped steps {skipped}", flush=True)

        checkpoint.mkdir(exist_ok=True)
        shutil.copytree(best_dir, checkpoint, dirs_exist_ok=True)

    np.save(location / "validation_logits.npy", best_logits, allow_pickle=False)
    record = {
        "best_epoch": best_epoch,
        "threshold_logit": shared.calibrate(validation_targets, best_logits),
        "truncated_validation_paragraphs": val_loader.dataset.truncated,
        "truncated_fit_paragraphs": fit_loader.dataset.truncated,
        "checkpoint": shared.checkpoint_signature(str(checkpoint)),
        "planned_optimizer_steps": total_steps,
        "skipped_optimizer_steps": sum(row["skipped_steps"] for row in history),
        "elapsed_seconds": round(perf_counter() - start_time, 2),
    }
    write_record(location, record)
    return record


def write_record(location, record):
    logits_file = location / "validation_logits.npy"
    with logits_file.open("rb") as file:
        record["validation_logits_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    shared.write_json(location / "complete.json", record)


def read_validation_logits(location, record):
    logits_file = location / "validation_logits.npy"
    with logits_file.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != record["validation_logits_sha256"]:
            raise ValueError(f"Saved validation predictions changed in {location}.")
    return np.load(logits_file, allow_pickle=False)


def fit_summary(fit, subsets):
    result = {}
    for level, ids in subsets.items():
        subset = article_subset(fit, ids)
        positives = shared.targets(subset).sum(axis=0)
        result[level] = {"article_ids": ids, "articles": len(ids), "paragraphs": len(subset),
                         "positive_paragraphs_by_frame": dict(zip(LABELS, positives.tolist()))}
    return result


def release_memory(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def evaluate_test(rows, hypotheses, settings, kind, record, device):
    source = record["checkpoint"]["source"]
    if shared.checkpoint_signature(source) != record["checkpoint"]:
        raise ValueError(f"The locked checkpoint changed for {kind}.")
    model, tokenizer = load_model(kind, device, source)
    loader = make_loader(rows, tokenizer, hypotheses, kind, settings)
    logits = predict(model, tokenizer, loader, kind, device, settings["nli_micro_batch"])
    return logits, loader.dataset.truncated


def append_result(reports, predictions, *, level, kind, z, y, rows, fit_info,
                  split, record, truncated):
    if z.shape != y.shape or not np.isfinite(z).all():
        raise ValueError("Scores and target rows do not match.")
    pred = z >= record["threshold_logit"]
    reports.append({
        "training_percent": int(level) if level != "pilot" else 0,
        "model": kind, "split": split, "fit_articles": fit_info["articles"],
        "fit_paragraphs": fit_info["paragraphs"], "eval_articles": rows["article_id"].nunique(),
        "eval_paragraphs": len(rows), "best_epoch": record["best_epoch"],
        "threshold_logit": record["threshold_logit"],
        "planned_optimizer_steps": record["planned_optimizer_steps"],
        "skipped_optimizer_steps": record["skipped_optimizer_steps"],
        "truncated_eval_paragraphs": truncated,
        "training_seconds_including_validation": record["elapsed_seconds"],
        **common.score_multihot(y, pred),
        "micro_ap": average_precision_score(y, z, average="micro"),
    })
    keys = rows[["article_id", *common.PARAGRAPH_KEYS]]
    keys = keys.loc[keys.index.repeat(LABEL_COUNT)].reset_index(drop=True)
    predictions.append(keys.assign(
        training_percent=reports[-1]["training_percent"], model=kind,
        frame=LABELS * len(rows), logit=z.ravel(), gold=y.ravel().astype(int),
        prediction=pred.ravel().astype(int),
    ))


def write_outputs(folder, reports, predictions, pilot):
    metrics = pd.DataFrame(reports)
    metrics.to_csv(folder / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(folder / "predictions.csv", index=False)
    metrics_by_arm = metrics.set_index(["training_percent", "model"])
    measures = ("micro_f1", "macro_f1", "micro_ap")
    gaps = metrics_by_arm.xs("nli", level="model")[list(measures)] - metrics_by_arm.xs(
        "multilabel", level="model")[list(measures)]
    gaps.add_prefix("nli_minus_multilabel_").to_csv(folder / "gaps.csv")
    if pilot:
        return metrics

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    limit = min(1., max(.35, float(metrics[["micro_f1", "micro_ap"]].max().max()) + .07))
    for ax, measure, title in zip(axes, ("micro_f1", "micro_ap"), ("Micro-F1", "Micro-AP")):
        for kind in ARMS:
            arm = metrics[metrics["model"] == kind]
            ax.plot(arm["training_percent"], arm[measure], "o-", label=KINDS[kind])
        ax.set(title=title, xlabel="Training articles (%)",
               xticks=LEVELS, ylim=(0, limit))
        ax.grid(axis="y", alpha=.25)
    axes[0].legend()
    split_name = {"val": "validation", "test": "internal test"}[metrics.iloc[0]["split"]]
    fig.suptitle(f"English Subtask 1 learning curves ({split_name})")
    fig.savefig(folder / "learning_curves.png", dpi=180)
    plt.close(fig)
    return metrics


@contextmanager
def run_lock(folder):
    lock = folder / ".running"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"A run is active or was interrupted: {lock}. If the previous runtime "
                           "has stopped, remove that empty lock directory before retrying.") from error
    try:
        yield
    finally:
        lock.rmdir()


def run(data_root, output_root, *, mode, run_id, validation_run=None,
                   sample_seed=27, model_seed=1, epochs=5, paragraph_batch=4,
                   nli_micro_batch=16, max_length=256, allow_cpu=False):
    """Run a smoke test, a full validation curve, or the prelocked test curve."""
    if mode not in {"pilot", "validation", "test"}:
        raise ValueError("MODE must be pilot, validation or test.")
    for name in (run_id, validation_run):
        if name is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            raise ValueError("Run IDs must use letters, digits, underscores or hyphens.")
    if (mode == "test") != (validation_run is not None):
        raise ValueError("Set VALIDATION_RUN only in test mode, using a completed validation ID.")
    if min(epochs, paragraph_batch, nli_micro_batch, max_length) < 1:
        raise ValueError("Epochs, batch sizes and maximum length must be positive.")

    output_root = Path(output_root).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("Select a GPU runtime in Colab.")
    parts, manifest = shared.load_inputs(data_root)
    hypotheses = definition_hypotheses()
    pilot = mode == "pilot"
    settings = {
        "model_seed": model_seed, "sample_seed": sample_seed,
        "epochs": 1 if pilot else epochs, "lr": 2e-5,
        "paragraph_batch": paragraph_batch,
        "nli_micro_batch": nli_micro_batch, "max_length": max_length,
    }
    protocol = {
        "id": PROTOCOL, "data_sha256": manifest["parts_sha256"],
        "model": shared.MODEL_ID, "model_revision": shared.MODEL_REVISION,
        "hypotheses": hypotheses, "settings": settings,
    }
    frozen = None
    if mode == "test":
        parent = output_root / validation_run
        frozen = read_json(parent / "validation_lock.json")
        # Evaluation inherits training settings and thresholds from the lock.
        protocol["settings"] = settings = frozen["protocol"]["settings"]
        if protocol != frozen["protocol"]:
            raise ValueError("The checkpoint family, hypotheses or data changed after validation.")

    subsets = subsets_for_fit(parts["fit"], settings["sample_seed"], pilot)
    support = fit_summary(parts["fit"], subsets)
    if frozen is not None and support != frozen["fit_subsets"]:
        raise ValueError("Article membership changed after validation.")
    split = "test" if mode == "test" else ("val_smoke_subset" if pilot else "val")
    rows = parts["test"] if mode == "test" else validation_for_mode(parts["val"], pilot)
    y = shared.targets(rows)
    folder = output_root / run_id
    folder.mkdir(parents=True, exist_ok=True)
    config = {
        "mode": mode, "run_id": run_id, "protocol": protocol, "validation_run": validation_run,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "compute_dtype": str(shared.compute_dtype(device)),
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {p: version(p) for p in ("torch", "transformers", "numpy", "pandas", "scikit-learn")},
    }
    if frozen is not None:
        config["validation_lock_sha256"] = hashlib.sha256(
            (parent / "validation_lock.json").read_bytes()
        ).hexdigest()
    with run_lock(folder):
        run_file = folder / "run.json"
        if run_file.is_file() and read_json(run_file) != config:
            raise ValueError("This RUN_ID already has different settings or hardware. Choose a new ID.")
        shared.write_json(run_file, config)
        shared.write_json(folder / "fit_subsets.json", support)
        reports, predictions, records = [], [], {}
        for level, article_ids in subsets.items():
            fit = article_subset(parts["fit"], article_ids)
            print(f"{level}: {len(article_ids)} fit articles, {len(fit)} fit paragraphs", flush=True)
            records[level] = {}
            for kind in ARMS:
                if mode == "test":
                    record = frozen["models"][level][kind]
                    z, truncated = evaluate_test(rows, hypotheses, settings, kind, record, device)
                else:
                    location = folder / level / kind
                    record = train_arm(fit, rows, hypotheses, kind, settings, location, device)
                    z = read_validation_logits(location, record)
                    truncated = record["truncated_validation_paragraphs"]
                records[level][kind] = record
                append_result(reports, predictions, level=level, kind=kind, z=z, y=y, rows=rows,
                              fit_info=support[level], split=split, record=record, truncated=truncated)
                release_memory(device)

        result = write_outputs(folder, reports, predictions, pilot)
        if mode == "validation":
            shared.write_json(folder / "validation_lock.json",
                              {"protocol": protocol, "fit_subsets": support, "models": records})
    return folder, result
