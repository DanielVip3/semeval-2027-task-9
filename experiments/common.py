from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from functools import lru_cache

from PIL import Image

try:
  import torch
except ModuleNotFoundError as error:
  if error.name != "torch":
    raise
  torch = None

try:
  from google.colab import drive
except ImportError:
  drive = None


# === CONSTANTS ===

IN_COLAB = drive is not None
COLAB_PROJECT_ROOT = Path("/content/drive/MyDrive/SemEval Task 9")
LOCAL_PROJECT_ROOT = Path(__file__).resolve().parent

@lru_cache(maxsize=1)
def _project_root():
  if IN_COLAB:
    drive.mount("/content/drive")
    return COLAB_PROJECT_ROOT
  return LOCAL_PROJECT_ROOT


SEED = 1

CLASSES = [
  "Economic",
  "Capacity_and_resources",
  "Morality",
  "Fairness_and_equality",
  "Legality_Constitutionality_and_jurisprudence",
  "Policy_prescription_and_evaluation",
  "Crime_and_punishment",
  "Security_and_defense",
  "Health_and_safety",
  "Quality_of_life",
  "Cultural_identity",
  "Public_opinion",
  "Political",
  "External_regulation_and_reputation",
]

DATASET_FILES = {
  ("train", "1"): "subtask-1-annotations.txt",
  ("dev", "1"): "subtask-1-participant.txt",
  ("train", "2b"): "subtask-2-annotations.txt",
  ("dev", "2b"): "subtask-2b-participant.txt",
}

PARAGRAPH_KEYS = ["file-name", "start", "end"]

IMAGE_KEYS = ["file-name"]

GOLD_LABELS = "framing-dimension"

# Longest side of image after resizing (pixels)
IMAGE_MAX_SIDE = 768

BENCHMARK_SPLIT_RATIOS = (0.60, 0.20, 0.20) # 60% train 20% val 20% test

def seed_everything(seed: int = 1):
  random.seed(seed)
  np.random.seed(seed)
  
  if torch is None:
    return

  torch.manual_seed(seed)
  
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)



# === PATHS ===

def get_data_root():
  return _project_root() / "data"


def get_output_dir(subdir):
  subdir = Path(subdir)
  if subdir.is_absolute() or ".." in subdir.parts:
    raise ValueError("Pass a subdirectory relative to outputs/.")

  path = _project_root() / "outputs" / subdir
  path.mkdir(parents=True, exist_ok=True)
  return path



# === FUNCTIONS FOR DATA ===

def read_paragraphs(path, *, labelled):
  """
  Read dataset (paragraph offsets and filename) and, if present and labelled is True,
  one list of gold frames per row.
  """
  
  rows = []
  for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
    if line.strip():
      filename, start, end, *labels = line.split("\t")
      
      key = (filename, int(start), int(end))
      rows.append((*key, [label.strip() for label in labels if label.strip()]) if labelled else key)
  
  columns = [*PARAGRAPH_KEYS, GOLD_LABELS] if labelled else PARAGRAPH_KEYS

  return pd.DataFrame(rows, columns=columns)


def read_article(path):
  """Read an article's content."""
  return Path(path).read_bytes().decode("utf-8")


def load_images(directory, *, labelled):
  """Read image keys, paths and raw articles for training or for a dev track."""
  
  directory = Path(directory)
  filename = "subtask-2-annotations.txt" if labelled else f"subtask-2b-participant.txt"
  
  articles = {}
  rows = []
  for line in (directory / filename).read_text(encoding="utf-8-sig").splitlines():
    if not line.strip():
      continue
    
    name, *labels = line.strip().split("\t")
    
    image_path = directory / "raw-documents" / name
    article_path = image_path.with_suffix(".txt")
    
    if article_path not in articles:
      articles[article_path] = read_article(article_path)
    
    row = {
      "file-name": name,
      "image-path": image_path,
      "article": articles[article_path]
    }
    
    if labelled:
      frames = [label.strip() for label in labels if label.strip()]
      if set(frames) - set(CLASSES):
        raise ValueError(f"Unknown image frame in {name}: {frames}")
      
      row[GOLD_LABELS] = frames
    
    rows.append(row)
    
  columns = ["file-name", "image-path", "article"]
  return pd.DataFrame(rows, columns=[*columns, GOLD_LABELS] if labelled else columns)


def load_text_frames(directory, *, labelled):
    """Read the text frames that are available to Subtask 2b."""
    filename = (
      "subtask-1-annotations.txt" if labelled
      else "subtask-1-annotations-for-subtask-2b-participant.txt"
    )
    
    return read_paragraphs(Path(directory) / filename, labelled=True)


def article_with_frames(article, spans, marker, article_name):
    """
    Given an article and its paragraph spans (list of triples (start, end, labels)),
    returns the paragraphs text and a list of paragraph frames, using "marker"
    as a prefix before listing the frames.
    """

    encoded = article.encode("utf-16-le")
    article_length = len(encoded) // 2

    chunks = []
    cursor = 0
    
    for start, end, labels in sorted(spans):
      if not cursor <= start < end <= article_length:
        raise ValueError(f"Invalid offsets in {article_name}: {(start, end)}")
    
      stop = end + 1
      chunks.append(encoded[2 * cursor:2 * stop].decode("utf-16-le"))
  
      frames = ", ".join(labels) if labels else "[]"
      chunks.append(f"\n[{marker}: {frames}]\n")
      cursor = stop
    
    chunks.append(encoded[2 * cursor:].decode("utf-16-le"))
    return "".join(chunks)


def _dataset_dirs(data_root, *, split, subtask, language="EN"):
  """
  FUNCTION FOR INTERNAL USE.
  Return directories (from root path) according to split, subtask and language.
  
  For training, at the moment, this function loads batches 1 and 2 EN for subtask 1,
  and batch 2 for subtask 2b.
  """
  
  # Each subtask uses different filenames for train and dev.
  filename = DATASET_FILES.get((split, subtask))
  if filename is None:
    raise ValueError(f"Unknown split or subtask: {split!r}, {subtask!r}")

  # Search for the exact filename under the dataset root.
  # Keep only files in the requested language folder.
  # Sorting puts batch 1 before batch 2 with the current folder names.
  directories = sorted(
    path.parent
    for path in Path(data_root).rglob(filename)
    if path.is_file() and path.parent.name == language
  )
  
  if not directories:
    raise FileNotFoundError(f"No {language}/{filename} found under {data_root}")
  
  return directories


def _slice_paragraph(article, start, end, offsets="utf16_inclusive"):
  """FUNCTION FOR INTERNAL USE."""

  if offsets == "python":
    return article[start:end]

  if offsets == "utf16_inclusive":
    encoded = article.encode("utf-16-le")
    if not 0 <= start <= end < len(encoded) // 2:
      raise ValueError(f"Invalid UTF-16 span: {(start, end)}")
    return encoded[2 * start:2 * (end + 1)].decode("utf-16-le")

  raise ValueError(f"Unknown paragraph offset convention: {offsets!r}")


def _load_subtask1(directory, *, labelled, sort=True):
  """
  FUNCTION FOR INTERNAL USE.
  Load dataset for Subtask 1.
  Attach the full article and paragraph text to each paragraph span, retrieving
  it from documents directory. Each paragraph is assigned a zero-based ID within its article.
  The returned enriched DataFrame can be sort by filename and start offset.
  """
  
  filename = "subtask-1-annotations.txt" if labelled else "subtask-1-participant.txt"
  rows = read_paragraphs(Path(directory) / filename, labelled=labelled)
  
  documents_dir = Path(directory) / "raw-documents"
  articles = {
    name: read_article(documents_dir / name)
    for name in rows["file-name"].unique()
  }
  
  data = rows.assign(article=rows["file-name"].map(articles))
  data["paragraph"] = [
    _slice_paragraph(article, start, end)
    for article, start, end in zip(data["article"], data["start"], data["end"])
  ]
  
  if sort:
    data = data.sort_values(["file-name", "start"]).reset_index(drop=True)
      
  return data.assign(paragraph_id=data.groupby("file-name").cumcount())


def _load_subtask2b(directory, *, labelled, marker="Gold text frames"):
  """
  FUNCTION FOR INTERNAL USE.
  Load images and articles for Subtask 2b, with gold text frames if available.
  If marker is not None, also add the article context with annotated frames.
  Return DataFrame with one row per image in source-file order.
  """
  
  data = load_images(directory, labelled=labelled)
  
  # Create text spans (with labels if available and labelled=True) 
  spans = defaultdict(list)
  for name, start, end, labels in load_text_frames(directory, labelled=labelled).itertuples(index=False, name=None):
    spans[name].append((start, end, labels))
  
  # Add gold text frames (if available)
  data = data.assign(
    text_frame_labels=data["image-path"].map(
      lambda path: [labels for _, _, labels in spans.get(path.with_suffix(".txt").name, [])]
    )
  )
  
  if marker is None:
    return data

  contexts = []
  for path, article in data[["image-path", "article"]].itertuples(index=False, name=None):
    if not path.is_file():
      raise FileNotFoundError(path)
    
    name = path.with_suffix(".txt").name
    
    if name not in spans:
      raise ValueError(f"Missing text annotations for {name}")
    
    contexts.append(article_with_frames(article, spans[name], marker, name))
    
  return data.assign(article_context=contexts)


def load_dataset(data_root, *, split, subtask, language="EN", marker="Gold text frames", sort=True, train_batch=None):
  """
  Load a train or dev (enriched) dataset from its root directory.
  
  train_batch can be "1", "2" or None, and allows to specify a specific batch if split = "train".
  """
  
  directories = _dataset_dirs(data_root, split=split, subtask=subtask, language=language,)
  labelled = split == "train"
  
  if train_batch is not None:
    if split != "train":
      raise ValueError("train_batch applies only to the training split.")
    
    directories = [
      directory for directory in directories
      if directory.relative_to(Path(data_root)).parts[0].startswith(f"{train_batch}_")
    ]
    
    if not directories:
      raise FileNotFoundError(f"Training batch {train_batch} not found for Subtask {subtask}")

  if subtask == "1":
    parts = [
      _load_subtask1(directory, labelled=labelled, sort=False)
      for directory in directories
    ]
    
    keys = PARAGRAPH_KEYS
  else:
    parts = [
      _load_subtask2b(directory, labelled=labelled, marker=marker)
      for directory in directories
    ]
    
    keys = IMAGE_KEYS

  rows = pd.concat(parts, ignore_index=True)
  
  if labelled:
    rows = rows.drop_duplicates(keys, keep="last", ignore_index=True)

  if subtask == "1":
    if sort:
      rows = rows.sort_values(["file-name", "start"], ignore_index=True)
    rows["paragraph_id"] = rows.groupby("file-name").cumcount()
  
  return rows


def select_articles(rows, article_ids):
  """Select all samples belonging to the supplied articles."""
  ids = rows["file-name"].map(lambda name: Path(name).stem)

  return rows.loc[ids.isin(article_ids)].reset_index(drop=True)


def stratified_article_split(data_root):
  """Return fit, validation, and test article IDs, stratified by frames."""

  from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

  data_root = Path(data_root)

  paragraphs = load_dataset(data_root, split="train", subtask="1")
  images = load_dataset(data_root, split="train", subtask="2b", marker=None)
  if images["text_frame_labels"].map(len).eq(0).any():
    raise ValueError("A benchmark image is missing its paragraph annotations.")

  # These two articles share the same image, so assign them together
  same_image = {"EN_M_TRAIN_72": "EN_M_TRAIN_37"}
  
  article_ids = set()
  labels_by_task = []
  for rows in (paragraphs, images):
    ids = rows["file-name"].map(lambda name: Path(name).stem)
    article_ids.update(ids)
  
    labels = pd.DataFrame(add_none_column(encode_labels(rows[GOLD_LABELS])))
    labels["has_examples"] = True
    labels_by_task.append(labels.groupby(ids.replace(same_image)).any())

  # Use one row per article. Keep paragraph and image frames in separate columns
  ids = pd.Series(sorted(article_ids))
  split_ids = ids.replace(same_image)
  index = np.array(sorted(split_ids.unique()))
  targets = pd.concat(
    [labels.reindex(index, fill_value=False) for labels in labels_by_task],
    axis=1,
  ).to_numpy(dtype=bool)

  # Hold out test first, then split the rest into fit and validation
  fit_ratio, val_ratio, test_ratio = BENCHMARK_SPLIT_RATIOS
  test_split = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=test_ratio,
    random_state=SEED,
  )
  train_idx, test_idx = next(test_split.split(targets, targets))

  val_split = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=val_ratio / (fit_ratio + val_ratio),
    random_state=SEED,
  )
  fit_idx, val_idx = next(val_split.split(targets[train_idx], targets[train_idx]))

  fit_ids = set(ids[split_ids.isin(index[train_idx[fit_idx]])])
  val_ids = set(ids[split_ids.isin(index[train_idx[val_idx]])])
  test_ids = set(ids[split_ids.isin(index[test_idx])])

  return fit_ids, val_ids, test_ids



# === FUNCTIONS FOR EVALUATION ===

def encode_labels(labels, classes=CLASSES): # encode to multihot
  """Convert lists of frames to binary indicators in the class order."""
  return MultiLabelBinarizer(classes=classes).fit_transform(labels)


def decode_labels(indicators, classes=CLASSES):
  """Convert binary indicator rows to lists of frames."""
  return [[label for label, active in zip(classes, row) if active] for row in indicators]


def add_none_column(labels):
  """
  Append a None indicator column to a labels vector, which is 1 when all other
  entries are 0.

  This is necessary by the Micro-F1 scoring system described by the task, where
  "no class" is counted as a class.
  """
  return np.column_stack((labels, ~labels.any(axis=1)))


def score_multihot(gold, predictions):
  """Return Micro-F1 and Macro-F1 as described by the task."""
  
  y_true = add_none_column(np.asarray(gold) > 0.5)
  y_pred = add_none_column(np.asarray(predictions) > 0.5)
  
  return {
    "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
    "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
  }


def align_predictions(rows, predictions, keys):
  """
  Takes in input a DataFrame of samples, a DataFrame of predictions, and a list of
  keys. Returns the two DataFrames merged into one, by key, preserving order and
  preserving samples without predictions.
  """
  return rows.merge(
    predictions[[*keys, "predictions"]],
    on=keys,
    how="left",
    sort=False,
    validate="one_to_one",
  )


def score_predictions(gold, predictions, keys):
  """
  Takes in input a DataFrame of gold annotations, a DataFrame of predictions, and
  a list of keys to merge them.
  Returns a dictionary with micro-F1, macro-F1, and the missing prediction ratio.
  """
  
  aligned = align_predictions(gold[[*keys, GOLD_LABELS]], predictions, keys)
  labels = aligned["predictions"]
  valid = labels.map(lambda value: isinstance(value, list))
  
  return {
    **score_multihot(
      encode_labels(aligned[GOLD_LABELS]),
      encode_labels(value if isinstance(value, list) else [] for value in labels),
    ),
    "invalid_rate": (~valid).mean(),
  }


def write_submission(path, examples, predictions, keys):
  """
  Write a tab-separated submission txt in the original samples order.
  Return the output path on success. If any prediction is missing or is not
  a list, print the count and return None without writing the file.
  """
  
  path = Path(path)
  submission = align_predictions(examples[keys], predictions, keys)
  
  invalid = (~submission["predictions"].map(lambda labels: isinstance(labels, list))).sum()
  
  if invalid:
    print(f"{path.name}: {invalid} missing or invalid predictions")
    return None

  with path.open("w", encoding="utf-8", newline="\n") as file:
    for *key, labels in submission.itertuples(index=False, name=None):
      frames = labels if labels else [""]
      file.write("\t".join([*map(str, key), *frames]) + "\n")
  
  print(f"{path.name}: {len(submission)} predictions")
  return path


def load_rgb_image(img_path: str, fallback_size=(224, 224)) -> tuple:
  """Load images into RGB PIL Image. Returns (image, ok_flag)."""
  try:
    with Image.open(img_path) as im:
      if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg, True
      
      return im.convert("RGB"), True

  except Exception as exc:
    print(f"[WARN] Could not decode image {Path(img_path).name}: {exc}. Using gray fallback.")
    
    return Image.new("RGB", fallback_size, (128, 128, 128)), False