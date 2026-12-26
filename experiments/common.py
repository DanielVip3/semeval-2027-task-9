from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.metrics import (
  f1_score,
  average_precision_score,
  precision_recall_fscore_support,
)
from sklearn.preprocessing import MultiLabelBinarizer

from functools import lru_cache
import gc

from PIL import Image, ImageOps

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

K = len(CLASSES) # 14

ALL_CLASSES = CLASSES + ["None"]

DEFINITIONS = {
  "Economic": "costs, benefits, or other financial implications",
  "Capacity_and_resources": "availability of physical, human, or financial resources, and capacity of current systems",
  "Morality": "religious or ethical implications",
  "Fairness_and_equality": "balance or distribution of rights, responsibilities, and resources",
  "Legality_Constitutionality_and_jurisprudence": "rights, freedoms, and authority of individuals, corporations, and government",
  "Policy_prescription_and_evaluation": "discussion of specific policies aimed at addressing problems",
  "Crime_and_punishment": "effectiveness and implications of laws and their enforcement",
  "Security_and_defense": "threats to welfare of the individual, community, or nation",
  "Health_and_safety": "health care, sanitation, public safety",
  "Quality_of_life": "threats and opportunities for the individual’s wealth, happiness, and well-being",
  "Cultural_identity": "traditions, customs, or values of a social group in relation to a policy issue",
  "Public_opinion": "attitudes and opinions of the general public, including polling and demographics",
  "Political": "considerations related to politics and politicians, including lobbying, elections, and attempts to sway voters",
  "External_regulation_and_reputation": "international reputation or foreign policy of the U.S.",
}
assert set(DEFINITIONS) == set(CLASSES)

SINGLE = {
  "1": [[f"The target paragraph frames the issue in terms of {DEFINITIONS[k]}."] for k in CLASSES],
  "2b": [[f"The image frames the issue in terms of {DEFINITIONS[k]}."] for k in CLASSES],
}

# Three aspects of each frame
ASPECTS = {
  "Economic": [
    "the financial costs or burdens associated with the issue",
    "the economic benefits or opportunities associated with the issue",
    "the consequences of the issue for economic activity or finances"
  ],
  "Capacity_and_resources": [
    "the availability or shortage of physical infrastructure and material resources",
    "the availability or shortage of human or financial resources",
    "the ability of existing systems or institutions to meet demand"
  ],
  "Morality": [
    "the ethical principles or moral obligations involved",
    "whether actions or practices are morally right or wrong",
    "religious beliefs or moral values relevant to the issue"
  ],
  "Fairness_and_equality": [
    "equal or unequal treatment of individuals or groups",
    "the fair or unfair distribution of rights or responsibilities",
    "the fair or unequal allocation of resources and opportunities"
  ],
  "Legality_Constitutionality_and_jurisprudence": [
    "the legal or constitutional rights and freedoms at stake",
    "the legal powers or jurisdiction of governments and institutions",
    "the legal standing, interpretation, or judicial resolution of the issue"
  ],
  "Policy_prescription_and_evaluation": [
    "specific policy proposals or possible interventions",
    "how particular policies are implemented to address the problem",
    "the effectiveness, consequences, or suitability of existing policies"
  ],
  "Crime_and_punishment": [
    "criminal conduct or violations of the law",
    "the enforcement of laws and the policing of criminal activity",
    "punishment, prosecution, or the effectiveness of the criminal justice response"
  ],
  "Security_and_defense": [
    "threats to the security of individuals or communities",
    "threats to national security, borders, or defense",
    "measures intended to protect people or the nation from security threats"
  ],
  "Health_and_safety": [
    "physical or mental health and access to health care",
    "sanitation, disease, or other public health risks",
    "the prevention of injuries or dangers to public safety"
  ],
  "Quality_of_life": [
    "the consequences for everyday living conditions and material well-being",
    "the consequences for personal happiness or satisfaction",
    "opportunities or threats to an individual’s overall quality of life"
  ],
  "Cultural_identity": [
    "the traditions or customs of a social group",
    "the cultural values, beliefs, or practices of a community",
    "the preservation or expression of a group’s cultural identity"
  ],
  "Public_opinion": [
    "the views, attitudes, or reactions of the general public",
    "polling or other measurements of public sentiment",
    "differences in public attitudes across demographic or social groups"
  ],
  "Political": [
    "the interests, strategies, or actions of politicians and political parties",
    "elections, electoral competition, or attempts to influence voters",
    "political negotiations, lobbying, or struggles for political power"
  ],
  "External_regulation_and_reputation": [
    "the international standing or reputation of the United States",
    "the foreign policy or diplomatic relations of the United States",
    "international institutions, rules, or external pressures affecting the United States"
  ],
}
assert set(ASPECTS) == set(CLASSES) and all(len(v) == 3 for v in ASPECTS.values())

MULTIPLE = [
  [
    f"The target paragraph frames the issue in terms of {aspect}."
    for aspect in ASPECTS[k]
  ] for k in CLASSES
]



# === START OF LLM PROMPTS ===

MODEL_TEMPERATURE = 0.2
MODEL_MAX_TOKENS = 1024

SYS_PROMPT = f"""
You are an intelligent and logical journalism scholar conducting analysis of news articles.
Your task is to identify the generic media frames expressed in specific news paragraphs.
Only output valid JSON and no other text.\n
"""

FRAMES = "\n" + ",\n".join(
  f"{frame} - {DEFINITIONS[frame]}"
  for frame in CLASSES
) + "\n"

GENERIC_FRAMING_PROMPT = f"""
Framing is a way of classifying and categorizing information that allows audiences to make sense of and give meaning to the world around them (Goffman, 1974).
Entman (1993) has defined framing as "making some aspects of reality more salient in a text in order to promote a particular problem definition, causal interpretation, moral evaluation, and/or treatment recommendation for the item described".
Frames serve as metacommunicative structures that use reasoning devices such as metaphors, lexical choices, images, symbols, and actors to evoke a latent message for media users (Gamson, 1995).
The generic media frames and their definitions are:
{ FRAMES }
"""

CLASSIFICATION_PROMPT = """
Identify the generic media frames expressed in a paragraph using the definitions provided above.

Distinguish the subject matter of a paragraph from the perspective through which it presents that subject.

A paragraph may express zero, one, or multiple frames. If none of the listed frames apply, return an empty list.

When article context is provided, use it to interpret the target paragraph rather than to classify the article as a whole.

Use only the exact frame names provided in the list.
"""

SINGLE_OUTPUT_PROMPT = """
Classify the following target paragraph.
Return the applicable frame names in "frames-list" and a brief explanation in "reason", as a JSON object.
If no frame is clearly supported, return an empty list. An empty list is a valid and complete classification.
"""

JOINT_OUTPUT_PROMPT = """
Classify each following target paragraph separately.
For each paragraph ID, return the applicable frame names in "frames-list" and a brief explanation in "reason", as a JSON object.
If no frame is clearly supported, return an empty list. An empty list is a valid and complete classification.
"""

POST_PROMPT = """
Output only the valid JSON and no other text.
Keep each "reason" to at most one short sentence.
"""


IMAGE_SYS_PROMPT = """
You are an intelligent and logical journalism scholar conducting analysis of images associated with news articles.
Only output valid JSON and no other text.
"""

IMAGE_FRAMES = """
Economic - Financial costs, benefits, or activity. Look for visible money, taxes, funding, or clear financial signage. Formal attire alone is insufficient.
Capacity_and_resources - Availability or scarcity of staff, infrastructure, materials, or funds. Look for visible labor, facilities, shortages, or surpluses.
Morality - Ethical, religious, or moral implications. Look for meaningful religious symbols, ceremonies, or explicit moral appeals.
Fairness_and_equality - Equal or unequal rights, treatment, or access. Look for civil-rights signs, anti-discrimination appeals, or visual evidence of unequal treatment.
Legality_Constitutionality_and_jurisprudence - Legal rights, authority, and procedures. Look for courts, judges, or legal documents. Sports officiating is outside this category.
Policy_prescription_and_evaluation - Concrete policy proposals, implementation, or evaluation. Look for visible policy documents, evidence, or policy deliberation. Formal meetings alone are insufficient.
Crime_and_punishment - Crime, arrests, investigations, criminal trials, or punishment. Look for cues such as an arrest or an active crime-scene investigation.
Security_and_defense - Threats and protection at community or national level. Look for military personnel, weapons, border control, or surveillance used for defense.
Health_and_safety - Health care, injury, disease, sanitation, or public safety. Look for medical treatment, protective equipment, or visible warnings. Ordinary food, cars, and sports require additional evidence.
Quality_of_life - Living conditions and everyday well-being. Look for material hardship, homelessness, or visible indications of living standards.
Cultural_identity - Traditions, customs, or collective identity. Look for cultural performances, traditional dress, art, or group-specific symbols.
Public_opinion - Public attitudes and collective action. Look for demonstrations, strikes, petitions, or people expressing a collective position.
Political - Elections, campaigns, political power, or political actors. Look for ballots, campaign material, or identifiable political actors in a relevant setting.
External_regulation_and_reputation - Foreign policy, international standing, or external oversight. Look for cross-country delegations, international summits, or clearly identifiable international institutions.
"""

IMAGE_GENERIC_FRAMING_PROMPT = f"""
A media frame is the perspective through which a news item presents a subject.
Framing makes certain aspects of an event or issue more salient and can shape how audiences understand the problem, its causes, its moral implications, or possible responses.

In a news image, framing can be conveyed by the choice of scene, who or what is foregrounded, visual composition, symbols, gestures, and visible text.
The subject is what the image depicts. The frame is the perspective those visual choices emphasize.

The generic media frames and their definitions are:
{IMAGE_FRAMES}
"""

IMAGE_CLASSIFICATION_PROMPT = """
Identify the generic media frames expressed by the target image.
Consider its main subject, visible details, and how the scene is presented.
Distinguish what the image depicts from the perspective it emphasizes.

Assign a frame to the image only when the image supports that interpretation.
For each selected frame, identify a visible cue and consider what it emphasizes in this particular scene.
An object, person, or setting can support different frames depending on how it is shown.

If article context is provided, use it to identify people, places, or events and interpret the image.

The provided gold text frames describe how the article's paragraphs present the issue.
Do not copy them into the image prediction or treat their presence in the article as evidence for a visual frame.
The image may reinforce, complement, or contradict the article's gold text frames.
It may emphasize an entirely different aspect of the issue or create a misleading impression through the choice of scene, cropping, or composition.
If the image and article suggest different perspectives, classify the perspective conveyed by the image.
The image frames may have no overlap with the gold text frames.
Select each frame based on what the image communicates.
If the article supports a frame but the image does not, leave that frame out.

An image may express zero, one, or multiple frames. Use only the exact frame names listed above.
"""

OUTPUT_INSTRUCTION = {
  "Reason": "Return a JSON object with \"frames-list\" and \"reason\". If no frame is supported, return an empty list.\nKeep \"reason\" to one short sentence.\n",
  "EOS": "Return a JSON object with \"frames-list\". If no frame is supported, return an empty list.\n",
}

# === END OF LLM PROMPTS ===


BASE_MODEL_VERIFIER = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

ST1_MAX_LEN = 256
ST2_MAX_LEN = 384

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


# Run garbage collection and release unused cached GPU memory
def clear_gpu():
  gc.collect()

  if torch is not None and torch.cuda.is_available():
    torch.cuda.empty_cache()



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


def load_image_llm(path):
  """Load an image and cap its longest side, preserving the aspect ratio."""

  with Image.open(path) as source:
    image = ImageOps.exif_transpose(source).convert("RGB")

  image.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE), Image.Resampling.LANCZOS)
  return image


def load_images(directory, *, labelled, initial=False):
  """
  Load images, their associated articles and visual frame annotations.
  
  initial=True handles the different directory structure and file naming
  convention of the initial training release.
  """
  
  directory = Path(directory)
  filename = "subtask-2-annotations.txt" if labelled else f"subtask-2b-participant.txt"
  
  articles = {}
  rows = []
  for line in (directory / filename).read_text(encoding="utf-8-sig").splitlines():
    if not line.strip():
      continue
    
    name, *labels = line.strip().split("\t")
    
    if initial:
      image_path = directory / "images" / name
      doc = image_path.stem.removeprefix("EN_").removesuffix("_image")
      article_path = image_path.parent / f"EN_M_TRAIN_{doc}.txt"
    else:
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


def load_initial_images(data_root):
  """
  Load the 400 English article-image pairs from the initial training
  release. Visual frame annotations are available, but gold text
  frame annotations are not.
  """

  directory = Path(data_root) / "1_initial-training-data" / "subtask2"

  return load_images(directory, labelled=True, initial=True)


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
  Return dataset directories for the requested split, subtask and language.

  Subtask 1 uses the initial and final training releases.
  Subtask 2b uses the final training release, which provides both visual
  and textual frame annotations.
  """
  
  # Each subtask uses different filenames for train and dev.
  filename = DATASET_FILES.get((split, subtask))
  if filename is None:
    raise ValueError(f"Unknown split or subtask: {split!r}, {subtask!r}")

  # Search for the exact filename under the dataset root.
  # Keep only files in the requested language folder.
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
  
  train_batch selects a specific training release (e.g. "1" or "6").
  If None, all compatible releases are loaded.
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


def load_datasets_standard(data_root, *, marker=None):
  """
  Load the English training and official development sets for
  Subtasks 1 and 2b, preserving the original order of dev examples.
  """
  
  train1 = load_dataset(data_root, split="train", subtask="1")
  dev1 = load_dataset(data_root, split="dev", subtask="1", sort=False)

  train2 = load_dataset(data_root, split="train", subtask="2b", marker=marker)
  dev2 = load_dataset(data_root, split="dev", subtask="2b", marker=marker, sort=False)

  return train1, dev1, train2, dev2


def split_dataset(ds, splits):
  """
  Split a dataset into training, validation and test sets using
  precomputed article IDs, keeping examples from the same article together.
  """
  
  parts = {
    name: select_articles(ds, ids)
    for name, ids in splits.items()
  }

  assert sum(map(len, parts.values())) == len(ds)
  return parts


def load_saved_captions(df, path):
  """
  Load previously generated captions and match them to images by file name,
  preserving the dataset order.
  """

  captions = pd.read_csv(path)

  assert captions["file-name"].is_unique

  values = df["file-name"].map(
    captions.set_index("file-name")["caption"]
  )

  assert values.notna().all(), f"Missing captions in {path}"
  assert values.str.strip().ne("").all(), f"Empty captions in {path}"

  return values


# === FUNCTIONS FOR EVALUATION ===

def encode_labels(labels, classes=CLASSES): # encode to multihot
  """Convert lists of frames to binary indicators in the class order."""
  return MultiLabelBinarizer(classes=classes).fit_transform(labels)


def targets(ds):
  """Convert gold frame annotations into binary vectors of length K."""
  return encode_labels(ds[GOLD_LABELS]).astype(np.float32)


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


def score_multihot_extended(y_true, z_logits, pred_bin):
  """Return Micro-F1, Macro-F1, Micro AP, Micro Precision and Recall, and other metrics."""
  
  yy = add_none_column(y_true.astype(bool))
  pp = add_none_column(pred_bin.astype(bool))

  micro_p, micro_r, _, _ = precision_recall_fscore_support(yy, pp, average="micro", zero_division=0)

  pr, re, f1, sup = precision_recall_fscore_support(yy, pp, average=None, zero_division=0)

  return {
    **score_multihot(y_true, pred_bin),
    "micro_ap": float(average_precision_score(y_true, z_logits, average="micro")),
    "precision": float(micro_p),
    "recall": float(micro_r),
    "mean_pred_frames": float(pred_bin.sum(axis=1).mean()),
    "mean_gold_frames": float(y_true.sum(axis=1).mean()),
    "none_support": int(sup[-1]),
    "none_predicted": int(pp[:, -1].sum()),
    "none_precision": float(pr[-1]),
    "none_recall": float(re[-1]),
    "none_f1": float(f1[-1]),
  }


def per_frame_metrics(y, pred):
  """
  Compute precision, recall, F1, gold support and prediction count
  separately for each frame, including the None class.
  """
  
  yy = add_none_column(y.astype(bool))
  pp = add_none_column(pred.astype(bool))
  
  pr, re, f1, support = precision_recall_fscore_support(yy, pp, average=None, zero_division=0)
  
  return pd.DataFrame({
    "frame": ALL_CLASSES,
    "support": support,
    "predicted": pp.sum(axis=0),
    "precision": pr,
    "recall": re,
    "f1": f1
  })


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



# === FRAME VERIFICATION ===

def paragraph_text(row, include_title=True):
  """
  Build the textual input (premise) for Subtask 1 frame verification using the target
  paragraph and, optionally, the article title.
  """

  if include_title:
    title = row["article"].splitlines()[0] if row["article"] else ""
    return f"Title: {title}\nTarget paragraph: {row['paragraph']}"

  return f"Target paragraph: {row['paragraph']}"


def build_st2b_premise(row, k, context=False, caption_override=None, definitions=DEFINITIONS):
  """
  Build the premise for Subtask 2b starting from the image caption.
  - context=False: use the caption alone.
  - context=True: add the number of article paragraphs containing
    the candidate frame k and the total number of annotated paragraphs.
  - context="semantic": add the definitions of all gold article frames.

  caption_override allows replacing the original caption for error analysis.
  """
  
  cap_text = row["caption"] if caption_override is None else caption_override
  caption = "Visual description: " + str(cap_text)

  if not context:
    return caption

  labels = row["text_frame_labels"]

  if context == "semantic":
    frames = [
      definitions[frame]
      for frame in CLASSES
      if any(frame in item for item in labels)
    ]

    if not frames:
      return caption

    return (
      f"{caption}\nThe accompanying article frames the issue "
      f"in terms of: {'; '.join(frames)}."
    )

  count = sum(CLASSES[k] in item for item in labels)

  return (
    f"{caption}\nArticle context: the candidate frame occurs "
    f"in {count} of {len(labels)} annotated text paragraphs.\n"
  )


def premise(row, k, task, context=False, include_title=True, definitions=DEFINITIONS):
  """
  Build the premise for the selected subtask using either the article
  paragraph or the image caption, with optional contextual information.
  """
  
  if task == "1":
    return paragraph_text(row, include_title)

  return build_st2b_premise(row, k, context, definitions=definitions)


class FrameDataset:
  """
  Dataset shared by the multilabel classifier and the NLI frame verifier.
  The multilabel classifier processes one input per example, while the
  verifier processes one group of H premise-hypothesis pairs per candidate
  frame. All hypotheses in a group share the same binary target.
  """
  
  def __init__(
    self, df, tokenize, task, hypotheses, context=False,
    labelled=True, max_length=None, include_title=True,
    definitions=DEFINITIONS
  ):
    """
    Prepare and tokenize all model inputs.
    hypotheses=None selects the multilabel classifier.
    Otherwise, hypotheses contains one or more hypotheses per frame.
    
    H is the number of hypotheses per frame.    
    """
    
    
    self.multilabel = hypotheses is None

    max_len = max_length
    if max_len is None:
      max_len = ST1_MAX_LEN if task == "1" else ST2_MAX_LEN

    if self.multilabel:
      self.H = 1

      self.enc = tokenize([
          paragraph_text(r, include_title)
          for _, r in df.iterrows()
        ],
        truncation=True,
        max_length=max_len
      )

      self.y = targets(df) if labelled else None

    else:
        self.H = len(hypotheses[0])

        premises, hyps = [], []

        for _, r in df.iterrows():
          for k, group in enumerate(hypotheses):
            text = premise(r, k, task, context, include_title, definitions)

            premises.extend([text] * self.H)
            hyps.extend(group)

        self.enc = tokenize(
            premises, hyps,
            truncation="only_first",
            max_length=max_len
        )

        self.y = targets(df).ravel() if labelled else None

    self.n = len(df) if self.multilabel else len(df) * K

  def __len__(self):
    """
    Return the number of samples for multilabel classification,
    or the number of sample-frame pairs for NLI verification.
    """
    
    return self.n

  def __getitem__(self, i):
    start = i * self.H

    group = [
      {k: v[j] for k, v in self.enc.items()}
      for j in range(start, start + self.H)
    ]

    return group, None if self.y is None else self.y[i]


def make_loader(ds, tokenize, batch_size, train=False):
  """
  Create a DataLoader with dynamic padding and optional training shuffling.
  Divide the batch size by H to keep the number of model inputs per batch
  approximately constant when using multiple hypotheses.
  """
  
  from torch.utils.data import DataLoader

  def collate(items):
    """
    Flatten the groups of hypotheses, pad inputs to the longest sequence
    in the batch and convert targets to a floating-point tensor.
    """
    
    groups, y = zip(*items)

    x = tokenize.pad(
      [item for group in groups for item in group],
      padding=True,
      return_tensors="pt"
    )

    labels = (
      None if y[0] is None
      else torch.from_numpy(np.asarray(y, dtype=np.float32))
    )

    return x, labels

  return DataLoader(
    ds,
    batch_size=max(1, batch_size // ds.H),
    shuffle=train,
    collate_fn=collate
  )


def load_verifier_model(source, multilabel=False, *, device):
  """
  Load a pretrained model or a fine-tuned checkpoint and its tokenizer.
  
  When multilabel=True, configure the classification head to predict K
  independent frame logits instead of the three NLI logits.
  
  Load parameters in FP32 to support mixed-precision training.
  """
  
  from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
  )

  source = str(source)
  
  # Use pretrained NLI model
  tokenizer = AutoTokenizer.from_pretrained(source)

  kwargs = {
    "dtype": torch.float32
  }

  if multilabel:
    # Swap head with 14-labels classification head
    kwargs.update(
      num_labels=K,
      id2label=dict(enumerate(CLASSES)),
      label2id={k: i for i, k in enumerate(CLASSES)},
      ignore_mismatched_sizes=True
    )

  model = AutoModelForSequenceClassification.from_pretrained(source, **kwargs)

  return model.to(device), tokenizer


def logit(p, eps=None):
  """
  Convert a probability p into its logit, log(p / (1 - p)).
  Optional clipping with eps prevents infinite values at probabilities 0 and 1.
  """
  
  if eps is not None:
    p = np.clip(p, eps, 1 - eps)

  return np.log(p / (1 - p))


def nli_entailment_logit(z, id2label):
  """
  Convert the three NLI logits into a single binary logit for entailment,
  treating neutrality and contradiction as non-entailment.

  id2label identifies the position of each NLI class in the model output.
  """
  
  ids = {str(v).lower(): int(k) for k, v in id2label.items()}

  assert set(ids) == {"entailment", "neutral", "contradiction"}, ids

  return z[:, ids["entailment"]] - torch.logsumexp(
    z[:, [ids["neutral"], ids["contradiction"]]], dim=1
  )


def frame_logits(model, inputs, H=1, aggregation="max", multilabel=False, return_aspects=False):
  """
  Compute one binary logit per candidate frame.
  For the multilabel classifier, return the model outputs directly.
  For NLI, convert each hypothesis score into a binary entailment logit.
  
  If H > 1, aggregate the entailment probabilities by maximum or mean.
  return_aspects=True returns the individual hypothesis logits instead,
  allowing separate analysis of each semantic aspect.
  """
  
  z = model(**inputs.to(model.device)).logits.float()

  if multilabel:
    return z

  z = nli_entailment_logit(z, model.config.id2label)
  z = z.reshape(-1, H)

  if return_aspects:
    return z

  # Equivalent to torch.logit(z.sigmoid().max(dim=1)) as sigmoid is
  # monotonic strictly increasing
  if aggregation == "max":
    return z.max(dim=1).values

  if aggregation == "mean":
    return torch.logit(z.sigmoid().mean(dim=1), eps=1e-6)

  raise ValueError(f"Unknown aggregation: {aggregation}")


@torch.inference_mode()
def predict_verifier(model, loader, aggregation="max", *, dtype, return_aspects=False):
  """
  Run inference without gradient computation and collect logits across batches.
  Use mixed precision on CUDA according to dtype.
  
  Return an array of shape (N, K), or (N, K, H) when return_aspects=True,
  where N is the number of examples and H the number of hypotheses per frame.
  """

  model.eval()
  ds = loader.dataset

  scores = []

  for x, _ in loader:
    with torch.autocast(model.device.type, dtype=dtype, enabled=model.device.type == "cuda"):
      z = frame_logits(model, x, ds.H, aggregation, ds.multilabel, return_aspects)

    scores.append(z.cpu().numpy())

  z = np.concatenate(scores)

  if return_aspects and not ds.multilabel:
    z = z.reshape(-1, K, ds.H)
  else:
    z = z.reshape(-1, K)

  assert np.isfinite(z).all()

  return z


def paired_bootstrap(y, predictions, cluster_ids, contrasts, *, draws=10_000):
  """
  Estimate 95% confidence intervals for differences in Micro-F1
  using paired cluster-level bootstrap resampling.

  A contrast is a linear combination of model scores, described as a dictionary:
  {
    "name": {(level, "name"): coefficient, ...}
  }
  """

  y = add_none_column(np.asarray(y, dtype=bool))

  clusters, inverse = np.unique(cluster_ids, return_inverse=True)
  n = len(clusters)

  rng = np.random.default_rng(SEED)
  weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)

  point, replicas = {}, {}

  def micro_f1(counts):
    tp, fp, fn = counts.T
    denom = 2 * tp + fp + fn
    return np.divide(
      2 * tp, denom,
      where=denom > 0,
      out=np.zeros_like(denom, dtype=float)
    )

  for name, pred in predictions.items():
    p = add_none_column(np.asarray(pred, dtype=bool))
    assert p.shape == y.shape

    counts = np.column_stack([
      (y & p).sum(axis=1),
      (~y & p).sum(axis=1),
      (y & ~p).sum(axis=1)
    ])

    pooled = np.zeros((n, 3), dtype=np.int64)
    np.add.at(pooled, inverse, counts)

    point[name] = float(micro_f1(pooled.sum(axis=0)))
    replicas[name] = micro_f1(weights @ pooled)

  results = []

  for name, coefficients in contrasts.items():
    delta = sum(w * point[arm] for arm, w in coefficients.items())
    rep = sum(w * replicas[arm] for arm, w in coefficients.items())

    lo, hi = np.quantile(rep, [.025, .975])

    results.append({
      "contrast": name,
      "delta_micro_f1": delta,
      "ci95_low": lo,
      "ci95_high": hi
    })

  return pd.DataFrame(results)



# === LLM experiments ===

try:
  from typing import Literal
  from pydantic import BaseModel, ConfigDict, Field, ValidationError

  Frame = Literal[*CLASSES]

  # Structures used for structured JSON output

  class ParagraphClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames_list: list[Frame] = Field(alias="frames-list")

  class ParagraphClassificationWithReason(ParagraphClassification):
    reason: str
  

  def parse_answer(answer, protocol="Reason"):
    """
    Validate a JSON LLM answer and return its frames and optional reason.
    Return None for a missing or invalid answer.
    """

    schema = (
      ParagraphClassificationWithReason
      if protocol == "Reason"
      else ParagraphClassification
    )

    if answer is None:
      return None, None

    try:
      result = schema.model_validate_json(answer)
      return list(dict.fromkeys(result.frames_list)), getattr(result, "reason", None)
    except ValidationError:
      return None, None

except ImportError:
  pass

def build_image_messages(row, protocol="Reason", use_context=False):
  """
  Build a message containing the image and its classification prompt.
  Include the article and gold text frames if use_context is true.
  """
  
  parts = [
    IMAGE_GENERIC_FRAMING_PROMPT,
    IMAGE_CLASSIFICATION_PROMPT + OUTPUT_INSTRUCTION[protocol],
  ]

  if use_context:
    parts.append(
      f"ARTICLE CONTEXT WITH GOLD TEXT FRAMES:\n{row['article_context']}"
    )

  return [
    {"role": "system", "content": IMAGE_SYS_PROMPT},
    {"role": "user", "content": [
      {"type": "image"},
      {"type": "text", "text": "\n\n".join(parts)},
    ]},
  ]