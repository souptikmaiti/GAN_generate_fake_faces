# GAN Image Generation

This directory contains modular Python implementations of the GAN workflows in
the following notebooks:

| Python script | Source notebook | Purpose |
| --- | --- | --- |
| `cifar10_gan.py` | `GenAI_005_Build_GAN.ipynb` | Train an unconditional GAN on 32×32 CIFAR-10 images. |
| `face_gan.py` | `GenAI_006_Generating_fake_faces_using_GAN.ipynb` | Train an unconditional GAN on 128×128 face images. |

The scripts retain the datasets, normalization, latent-space size, model
architectures, optimizers, and adversarial objectives of their respective
notebooks. They reorganize the notebook cells into reusable configuration,
data-loading, model-building, training, sampling, and command-line components.

## GAN training flow

Both implementations alternate between two updates:

1. The discriminator receives real images with target `1` and generator images
   with target `0`.
2. The generator receives random Gaussian vectors and is optimized so that the
   discriminator assigns its generated images target `1`.

Real images and generator outputs use the same `[-1, 1]` pixel range. The
generator's final `tanh` activation produces values in that range; saved sample
grids convert them back to `[0, 1]` for display.

## Project structure

```text
GAN_generate_fake_faces/
├── README.md
├── cifar10_gan.py
└── face_gan.py
```

Each script can be imported as a module or run directly. The main components
are:

- An immutable configuration dataclass
- Dataset preparation functions
- Generator and discriminator builders
- Separate generator and discriminator loss functions
- A trainer class with a compiled TensorFlow training step
- Sample-grid and model-saving functions
- A command-line entry point

## Requirements

- Python 3.10 or later
- TensorFlow
- NumPy
- Matplotlib
- `kagglehub` when the face dataset should be downloaded automatically

Install the Python packages in a TensorFlow-compatible environment:

```bash
python -m pip install tensorflow numpy matplotlib kagglehub
```

`kagglehub` is optional when `face_gan.py` is given an already extracted dataset
through `--data-dir`.

## CIFAR-10 GAN

`cifar10_gan.py` downloads CIFAR-10 through TensorFlow, ignores the class labels,
and trains on all 50,000 training images.

Architecture summary:

```text
Generator:     100-D noise → 4×4×256 → 8×8 → 16×16 → 32×32×3
Discriminator: 32×32×3 → 16×16 → 8×8 → 4×4 → real/fake logit
```

Run with notebook-aligned defaults:

```bash
python cifar10_gan.py \
  --epochs 200 \
  --batch-size 128 \
  --output-dir artifacts/cifar10_gan
```

A short pipeline check can be run without completing full training:

```bash
python cifar10_gan.py \
  --epochs 1 \
  --steps-per-epoch 2 \
  --output-dir artifacts/cifar10_smoke_test
```

## Face GAN

`face_gan.py` uses images from the Face Mask Lite dataset's `without_mask`
directory. Images are naturally sorted, limited to 9,090 by default, resized to
128×128, and loaded through a parallel `tf.data` pipeline.

Architecture summary:

```text
Generator:     100-D noise → 128×128 projection → 16×16 bottleneck → 128×128×3
Discriminator: 128×128×3 → 64×64 → 32×32 → 16×16 → 8×8 → 4×4 → logit
```

To use an extracted dataset, pass either its root directory or the
`without_mask` image directory:

```bash
python face_gan.py \
  --data-dir /path/to/face-mask-lite-dataset \
  --max-images 9090 \
  --epochs 12 \
  --batch-size 32 \
  --output-dir artifacts/face_gan
```

When `--data-dir` is omitted, `kagglehub` downloads
`prasoonkottarathil/face-mask-lite-dataset` before training:

```bash
python face_gan.py --output-dir artifacts/face_gan
```

The dataset is large, and the face generator has approximately 25 million
parameters. A CUDA-capable GPU, Apple Silicon acceleration, or another
TensorFlow-supported accelerator is recommended for full training.

A short data/model pipeline check can be run with:

```bash
python face_gan.py \
  --data-dir /path/to/face-mask-lite-dataset \
  --max-images 64 \
  --epochs 1 \
  --steps-per-epoch 2 \
  --output-dir artifacts/face_smoke_test
```

## Generated artifacts

Each output directory contains:

```text
<output-directory>/
├── samples/
│   ├── epoch_001.png
│   └── ...
├── <dataset>_generator.keras
└── <dataset>_discriminator.keras
```

The sample grids use the same fixed noise vectors at each checkpoint. Changes
between grids therefore reflect model training instead of different random
inputs.

## Implementation corrections

The modular versions preserve the intended notebook logic while correcting two
issues in the recorded notebook implementations:

- CIFAR-10 training uses explicit gradient updates instead of freezing the
  discriminator object globally in a combined Keras model. This keeps the
  discriminator trainable during its own update and fixed during the generator
  optimizer update.
- Both discriminators return logits without a sigmoid. This matches
  `BinaryCrossentropy(from_logits=True)` and removes the probability/logit
  mismatch present in the face notebook.

Additional operational changes include lazy face-image loading, shuffled fixed
batches, deterministic progress noise, modern `.keras` model files, and CLI
overrides for short or full training runs.
