# Archeology Artifact Classifier

Train a lightweight ResNet-18 image classifier on the [ArtifactClfDurham/BritishMuseum-white](https://huggingface.co/datasets/ArtifactClfDurham/BritishMuseum-white) dataset from Hugging Face. The project provides:

- Data ingestion via the `datasets` library with automatic validation split creation when necessary.
- TorchVision transforms tailored for artifact photography.
- A configurable ResNet-18 training loop with checkpointing and metric logging.

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
python -m src.train \
  --dataset-name ArtifactClfDurham/BritishMuseum-white \
  --label-column Culture \
  --epochs 10 \
  --batch-size 32 \
  --image-size 224 \
  --cache-dir .cache/hf \
  --output-dir artifacts
```

Key flags:

- `--pretrained`: warm-starts the ResNet backbone with ImageNet weights (downloads from TorchVision if not cached).
- `--freeze-backbone`: freezes pretrained convolutional layers so only the classifier head trains.
- `--max-train-samples` / `--max-val-samples`: limit samples for smoke tests.
- `--cache-dir`: point the Hugging Face `datasets` cache somewhere specific (using a writable location such as `.cache/hf` avoids permission issues).
- `--label-column`: chooses which column to predict; by default we treat the `Culture` column as the label and consume the `image` column as model input.

Training artifacts:

- `artifacts/metrics.json`: history of loss/accuracy per epoch plus the best validation accuracy.
- `artifacts/checkpoints/best.pt`: checkpoint with the best validation accuracy (model + optimizer state).

## Project layout

```
.
├── README.md
├── requirements.txt
└── src
    ├── __init__.py
    ├── data.py          # Dataset loading and PyTorch dataloaders
    ├── explore.py       # CLI helper for quick label distribution summaries
    ├── model.py         # ResNet-18 factory
    └── train.py         # Training script entry-point
```

## Notes

- The script automatically creates a validation split from the training data (stratified by label) if the dataset does not provide one.
- The default transforms normalize using ImageNet statistics, which work well for ResNet backbones.
- To evaluate the saved checkpoint later, load it via Torch and reuse the label names stored in the checkpoint dictionary.
- Data ingestion expects the `image` column to contain the PIL-loadable pixel data; the `Culture` column is normalized (blank entries become `Unknown`) and class-encoded into numeric labels before training.
- Run `python -m src.explore --cache-dir .cache/hf --top-k 25` to see the label distribution without spinning up a training job.
