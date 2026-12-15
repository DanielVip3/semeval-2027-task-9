"""Run the English Frame Verifier semantic ablation on the shared article split."""

import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup

import common


MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
VARIANTS = ("definitions", "names", "identifiers", "permuted")
RETRAIN_VARIANTS = ("definitions", "permuted")
LABELS = common.CLASSES
BENCHMARK_ID = "DEC-EN-SHARED-001"
EXPECTED_INPUT_SHA = "b04c676bb06caa64bb2fd584ed5657d935a6a3aaa2be5914daf4ef4548bd41b9"
EXPECTED_COUNTS = {"fit": (83, 710), "val": (33, 266), "test": (34, 312)}
FRAME_DEFINITIONS = {
    "Economic": "costs, benefits, or other financial implications",
    "Capacity_and_resources": "availability of physical, human, or financial resources, and capacity of current systems",
    "Morality": "religious or ethical implications",
    "Fairness_and_equality": "balance or distribution of rights, responsibilities, and resources",
    "Legality_Constitutionality_and_jurisprudence": "rights, freedoms, and authority of individuals, corporations, and government",
    "Policy_prescription_and_evaluation": "discussion of specific policies aimed at addressing problems",
    "Crime_and_punishment": "effectiveness and implications of laws and their enforcement",
    "Security_and_defense": "threats to welfare of the individual, community, or nation",
    "Health_and_safety": "health care, sanitation, public safety",
    "Quality_of_life": "threats and opportunities for the individual\u2019s wealth, happiness, and well-being",
    "Cultural_identity": "traditions, customs, or values of a social group in relation to a policy issue",
    "Public_opinion": "attitudes and opinions of the general public, including polling and demographics",
    "Political": "considerations related to politics and politicians, including lobbying, elections, and attempts to sway voters",
    "External_regulation_and_reputation": "international reputation or foreign policy of the U.S."
}


def load_inputs(data_root):
    """Reconstruct the archived benchmark with the repository's loader and splitter."""
    data_root = Path(data_root)
    fit_ids, val_ids, test_ids = common.stratified_article_split(data_root)
    ids = dict(zip(EXPECTED_COUNTS, (fit_ids, val_ids, test_ids), strict=True))
    paragraphs = common.load_dataset(data_root, split="train", subtask="1", language="EN")

    records = {}
    for split, article_ids in ids.items():
        subset = common.select_articles(paragraphs, article_ids)
        counts = (subset["file-name"].nunique(), len(subset))
        if counts != EXPECTED_COUNTS[split]:
            raise ValueError(f"{split} has {counts} articles and paragraphs, "
                             f"expected {EXPECTED_COUNTS[split]}. Check the training releases.")
        records[split] = [
            {
                "file-name": row["file-name"],
                "start": int(row["start"]),
                "end": int(row["end"]),
                "article_id": Path(row["file-name"]).stem,
                "premise": f'Title: {row["article"].splitlines()[0]}\nTarget paragraph: {row["paragraph"]}',
                "labels": row[common.GOLD_LABELS],
            }
            for row in subset.to_dict("records")
        ]

    canonical = json.dumps(records, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    if fingerprint != EXPECTED_INPUT_SHA:
        raise ValueError(
            f"{BENCHMARK_ID} fingerprint differs ({fingerprint}). "
            "Point DATA_ROOT to the original initial and revised October training releases."
        )
    manifest = {"id": BENCHMARK_ID, "parts_sha256": fingerprint,
                "article_ids": {split: sorted(items) for split, items in ids.items()}}
    return {split: pd.DataFrame(rows) for split, rows in records.items()}, manifest


def make_hypotheses(seed):
    definitions = FRAME_DEFINITIONS
    if set(definitions) != set(LABELS):
        raise ValueError("The definitions and the shared frame inventory differ.")
    rng = random.Random(seed)
    permuted = LABELS.copy()
    rng.shuffle(permuted)
    while any(a == b for a, b in zip(LABELS, permuted)):
        rng.shuffle(permuted)
    mapping = []
    for index, (frame, other) in enumerate(zip(LABELS, permuted), start=1):
        phrases = (definitions[frame], frame.replace("_", " "),
                   f"category K{index:02d}", definitions[other])
        mapping.append({
            "frame": frame, "permuted_definition_source": other,
            **{name: f"The target paragraph frames the issue in terms of {phrase}."
               for name, phrase in zip(VARIANTS, phrases)}
        })
    return mapping


def targets(rows):
    return common.encode_labels(rows["labels"]).astype(bool)


class FramePairs(Dataset):
    def __init__(self, rows, tokenizer, hypotheses, max_length, labelled=False):
        premises = [premise for premise in rows["premise"] for _ in LABELS]
        candidates = hypotheses * len(rows)
        premise_sizes = tokenizer(rows["premise"].tolist(), add_special_tokens=False,
                                  return_length=True)["length"]
        hypothesis_sizes = tokenizer(hypotheses, add_special_tokens=False,
                                     return_length=True)["length"]
        special = tokenizer.num_special_tokens_to_add(pair=True)
        self.truncated_pairs = sum(
            p + h + special > max_length for p in premise_sizes for h in hypothesis_sizes
        )
        self.examples = tokenizer(premises, candidates, truncation="only_first",
                                  max_length=max_length)
        self.labels = targets(rows).ravel().astype(np.float32) if labelled else None

    def __len__(self):
        return len(self.examples["input_ids"])

    def __getitem__(self, index):
        x = {name: values[index] for name, values in self.examples.items()}
        y = self.labels[index] if self.labels is not None else None
        return x, y


def make_loader(rows, tokenizer, hypotheses, config, train=False):
    data = FramePairs(rows, tokenizer, hypotheses, config["max_length"], labelled=train)

    def collate(examples):
        inputs, labels = zip(*examples)
        batch = tokenizer.pad(list(inputs), padding=True, return_tensors="pt")
        return batch, torch.tensor(labels) if train else None

    return DataLoader(data, batch_size=config["train_batch"] if train else config["eval_batch"],
                      shuffle=train, collate_fn=collate)


def compute_dtype(device):
    if device.type == "cpu":
        return torch.float32
    supports_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    return torch.bfloat16 if supports_bf16 else torch.float16


def autocast(device):
    return torch.autocast(device.type, dtype=compute_dtype(device), enabled=device.type == "cuda")


def entailment_logit(model, batch, device):
    output = model(**batch.to(device)).logits.float()
    indices = {str(label).lower(): int(index) for index, label in model.config.id2label.items()}
    if set(indices) != {"entailment", "neutral", "contradiction"}:
        raise ValueError(f"Expected a three-label NLI checkpoint, got {indices}.")
    return output[:, indices["entailment"]] - torch.logsumexp(
        output[:, [indices["neutral"], indices["contradiction"]]], dim=1
    )


def load_model(source, device):
    kwargs = {"revision": MODEL_REVISION} if source == MODEL_ID else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, use_safetensors=True, dtype=torch.float32, **kwargs
    )
    return model.to(device), tokenizer


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    scores = []
    for batch, _ in loader:
        with autocast(device):
            output = entailment_logit(model, batch, device)
        scores.append(output.cpu().numpy())
    logits = np.concatenate(scores).reshape(-1, len(LABELS))
    if not np.isfinite(logits).all():
        raise ValueError("Inference returned non-finite logits.")
    return logits


def calibrate(y, z):
    probabilities = np.arange(.01, 1, .01)
    grid = np.log(probabilities / (1 - probabilities))

    def rank(threshold):
        metrics = common.score_multihot(y, z >= threshold)
        return metrics["micro_f1"], metrics["macro_f1"], -abs(threshold)

    return float(max(grid, key=rank))


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def checkpoint_signature(source):
    if source == MODEL_ID:
        return {"source": MODEL_ID, "revision": MODEL_REVISION}
    folder = Path(source).resolve()
    files = sorted(path for path in folder.glob("*")
                   if path.is_file() and path.suffix in {".json", ".safetensors", ".model"})
    if not (folder / "config.json").is_file() or not any(p.suffix == ".safetensors" for p in files):
        raise ValueError(f"Expected a Hugging Face checkpoint with config and safetensors: {folder}")
    signatures = {}
    for path in files:
        with path.open("rb") as file:
            signatures[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    return {"source": str(folder), "files": signatures}


def train_variant(fit, validation, hypotheses, config, run_dir, device):
    run_dir.mkdir(exist_ok=True)
    checkpoint = run_dir / "best"
    complete = run_dir / "complete.json"
    if complete.is_file():
        record = json.loads(complete.read_text())
        if checkpoint_signature(str(checkpoint)) != record["checkpoint"]:
            raise ValueError(f"Saved checkpoint changed: {checkpoint}")
        print(f"Reusing completed variant {run_dir.name}")
        return str(checkpoint)

    common.seed_everything(config["seed"])
    model, tokenizer = load_model(MODEL_ID, device)
    train = make_loader(fit, tokenizer, hypotheses, config, train=True)
    val = make_loader(validation, tokenizer, hypotheses, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=.01)
    steps = len(train) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.1 * steps), steps)
    fp16 = compute_dtype(device) == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    criterion = torch.nn.BCEWithLogitsLoss()
    best_ap, best_epoch = -1., 0
    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        losses = []
        for batch, y in train:
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                loss = criterion(entailment_logit(model, batch, device), y.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            losses.append(loss.item())
        ap = float(average_precision_score(targets(validation), predict(model, val, device),
                                           average="micro"))
        if not np.isfinite(losses).all() or not np.isfinite(ap):
            raise ValueError(f"Non-finite training metrics in {run_dir.name}, epoch {epoch}.")
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_micro_ap": ap})
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
        print(f"{run_dir.name} epoch {epoch}/{config['epochs']}: val Micro-AP {ap:.4f}")
    write_json(complete, {"best_epoch": best_epoch, "validation_micro_ap": best_ap,
                          "checkpoint": checkpoint_signature(str(checkpoint))})
    return str(checkpoint)


def collect_scores(variants, rows, mapping, config, device, sources):
    scores, truncation = {}, {}
    for source in dict.fromkeys(sources.values()):
        model, tokenizer = load_model(source, device)
        for variant in (key for key in variants if sources[key] == source):
            hypotheses = [frame[variant] for frame in mapping]
            loader = make_loader(rows, tokenizer, hypotheses, config)
            scores[variant] = predict(model, loader, device)
            truncation[variant] = loader.dataset.truncated_pairs
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return scores, truncation


def write_report(folder, rows, split, scores, thresholds, truncation):
    y = targets(rows)
    summary, frames, deltas = [], [], []
    tables = []
    reference = scores["definitions"] >= thresholds["definitions"]
    for variant, z in scores.items():
        threshold = thresholds[variant]
        pred = z >= threshold
        summary.append({"variant": variant, "split": split, "articles": rows["article_id"].nunique(),
                        "paragraphs": len(rows), "threshold_logit": threshold,
                        "truncated_pairs": truncation[variant], "pairs": z.size,
                        "micro_ap": average_precision_score(y, z, average="micro"),
                        **common.score_multihot(y, pred)})
        yy, pp = common.add_none_column(y), common.add_none_column(pred)
        pr, rc, f1, support = precision_recall_fscore_support(yy, pp, average=None, zero_division=0)
        frames.append(pd.DataFrame({"variant": variant, "frame": LABELS + ["None"],
                                    "support": support, "precision": pr, "recall": rc, "f1": f1}))
        if variant != "definitions":
            comparison = common.score_multihot(y, pred)
            baseline = common.score_multihot(y, reference)
            deltas.append({"variant": variant, "delta_micro_f1": comparison["micro_f1"] - baseline["micro_f1"],
                           "delta_macro_f1": comparison["macro_f1"] - baseline["macro_f1"],
                           "delta_micro_ap": summary[-1]["micro_ap"] - summary[0]["micro_ap"],
                           "paragraphs_with_label_changes": int(np.any(pred != reference, axis=1).sum())})
        columns = ["article_id", *common.PARAGRAPH_KEYS]
        keys = rows[columns].loc[rows.index.repeat(len(LABELS))].reset_index(drop=True)
        tables.append(keys.assign(variant=variant, frame=LABELS * len(rows),
                                  entailment_logit=z.ravel(),
                                  entailment_probability=1 / (1 + np.exp(-np.clip(z.ravel(), -80, 80))),
                                  gold=y.ravel().astype(int), prediction=pred.ravel().astype(int)))
    result = pd.DataFrame(summary)
    for name, table in (("metrics", result), ("per_frame", pd.concat(frames, ignore_index=True)),
                        ("predictions", pd.concat(tables, ignore_index=True)),
                        ("contrasts", pd.DataFrame(deltas))):
        pending = folder / f"{name}.csv.tmp"
        table.to_csv(pending, index=False)
        pending.replace(folder / f"{name}.csv")
    return result


def run(data_root, out, *, mode="pilot", run_id, frozen_checkpoint=None, validation_run=None,
        seed=1, permutation_seed=27, pilot_articles=5, epochs=5, train_batch=16,
        eval_batch=32, max_length=256, allow_cpu=False):
    """Run a local evaluation stage and return its artifact directory and metric table."""
    if mode not in {"pilot", "frozen_validation", "retrain_validation", "test"}:
        raise ValueError(f"Unknown mode: {mode}")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        raise ValueError("RUN_ID must use letters, digits, underscores or hyphens.")
    if min(pilot_articles, epochs, train_batch, eval_batch, max_length) < 1:
        raise ValueError("Article count, epochs, batch sizes and max length must be positive.")
    if mode != "test" and validation_run is not None:
        raise ValueError("VALIDATION_RUN is only needed in test mode.")
    if mode in {"retrain_validation", "test"} and frozen_checkpoint is not None:
        raise ValueError("FROZEN_CHECKPOINT is only used for pilot or frozen_validation.")

    out = Path(out).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not allow_cpu:
        raise RuntimeError("Select a GPU in Colab or pass allow_cpu=True for a slow CPU smoke test.")
    parts, manifest = load_inputs(data_root)
    mapping = make_hypotheses(permutation_seed)
    common.seed_everything(seed)
    model_source = str(Path(frozen_checkpoint).resolve()) if frozen_checkpoint else MODEL_ID
    config = {
        "mode": mode, "run_id": run_id, "benchmark": manifest["id"],
        "parts_sha256": manifest["parts_sha256"], "seed": seed,
        "permutation_seed": permutation_seed, "pilot_articles": pilot_articles,
        "epochs": epochs, "lr": 2e-5, "train_batch": train_batch,
        "eval_batch": eval_batch, "max_length": max_length,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "compute_dtype": str(compute_dtype(device)),
        "versions": {p: version(p) for p in ("torch", "transformers", "numpy", "pandas", "scikit-learn")},
    }
    folder = out / run_id
    folder.mkdir(parents=True, exist_ok=True)
    run_config = folder / "run.json"
    split = "val"
    variants = VARIANTS
    lock = None
    if mode == "test":
        if not validation_run:
            raise ValueError("Provide the completed validation run ID in VALIDATION_RUN.")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", validation_run):
            raise ValueError("VALIDATION_RUN must be a run ID.")
        lock = json.loads((out / validation_run / "validation_lock.json").read_text())
        for field in ("parts_sha256", "permutation_seed", "max_length"):
            if lock[field] != config[field]:
                raise ValueError(f"The validation lock uses a different {field}.")
        if lock["hypotheses"] != mapping:
            raise ValueError("Hypotheses changed since validation.")
        config["validation_run"] = validation_run
        config["validation_lock_sha256"] = hashlib.sha256(
            (out / validation_run / "validation_lock.json").read_bytes()
        ).hexdigest()
        variants = tuple(lock["variants"])
        sources = {key: lock["sources"][key]["source"] for key in variants}
        for key in variants:
            if checkpoint_signature(sources[key]) != lock["sources"][key]:
                raise ValueError(f"The locked model changed for {key}.")
        split = "test"
    elif mode == "retrain_validation":
        variants = RETRAIN_VARIANTS
    else:
        config["frozen_source"] = checkpoint_signature(model_source)
        sources = dict.fromkeys(variants, model_source)

    if run_config.is_file() and json.loads(run_config.read_text()) != config:
        raise ValueError("RUN_ID already uses different settings or hardware. Choose a new ID.")
    hypothesis_file = folder / "hypotheses.json"
    if hypothesis_file.is_file() and json.loads(hypothesis_file.read_text()) != mapping:
        raise ValueError("The hypotheses changed for this RUN_ID.")
    write_json(run_config, config)
    write_json(hypothesis_file, mapping)
    if mode == "retrain_validation":
        sources = {key: train_variant(parts["fit"], parts["val"], [frame[key] for frame in mapping],
                                      config, folder / key, device) for key in variants}
    rows = parts[split]
    if mode == "pilot":
        ids = sorted(rows["article_id"].unique())
        selected = random.Random(seed).sample(ids, min(len(ids), pilot_articles))
        rows = rows.loc[rows["article_id"].isin(selected)].reset_index(drop=True)
        split = "val_smoke_subset"

    scores, truncation = collect_scores(variants, rows, mapping, config, device, sources)
    y = targets(rows)
    if lock is not None:
        thresholds = lock["thresholds"]
    elif mode == "retrain_validation":
        thresholds = {key: calibrate(y, scores[key]) for key in variants}
    else:
        thresholds = dict.fromkeys(variants, calibrate(y, scores["definitions"]))
    result = write_report(folder, rows, split, scores, thresholds, truncation)
    if mode in {"frozen_validation", "retrain_validation"}:
        write_json(folder / "validation_lock.json", {
            **{field: config[field] for field in ("parts_sha256", "permutation_seed", "max_length")},
            "variants": list(variants), "hypotheses": mapping, "thresholds": thresholds,
            "sources": {key: checkpoint_signature(sources[key]) for key in variants},
        })
    print(f"Results: {folder}")
    return folder, result
