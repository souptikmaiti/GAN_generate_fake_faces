"""Train an unconditional GAN to generate 128x128 RGB face images."""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, Sequential, layers


DATASET_HANDLE = "prasoonkottarathil/face-mask-lite-dataset"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


@dataclass(frozen=True)
class FaceGANConfig:
    """Hyperparameters and runtime settings for face GAN training."""

    image_size: int = 128
    channels: int = 3
    latent_dim: int = 100
    batch_size: int = 32
    epochs: int = 12
    learning_rate: float = 1e-4
    gradient_clip_value: float = 1.0
    max_images: int | None = 9_090
    sample_count: int = 25
    sample_every: int = 1
    seed: int = 42
    steps_per_epoch: int | None = None


def configure_reproducibility(seed: int) -> None:
    """Seed NumPy and TensorFlow without forcing deterministic GPU kernels."""

    np.random.seed(seed)
    tf.random.set_seed(seed)


def natural_sort_key(path: Path) -> list[int | str]:
    """Return a key that orders names such as seed2.png before seed10.png."""

    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def resolve_image_directory(data_directory: Path | None) -> Path:
    """Resolve a supplied dataset path or download the Kaggle dataset on demand."""

    if data_directory is None:
        try:
            import kagglehub
        except ImportError as error:
            raise RuntimeError(
                "Install kagglehub or provide --data-dir with the extracted dataset."
            ) from error
        dataset_root = Path(kagglehub.dataset_download(DATASET_HANDLE))
    else:
        dataset_root = data_directory.expanduser().resolve()

    # Both the extracted dataset root and the direct image folder are accepted.
    candidates = (dataset_root / "without_mask", dataset_root)
    for candidate in candidates:
        if candidate.is_dir() and any(
            item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            for item in candidate.iterdir()
        ):
            return candidate

    raise FileNotFoundError(
        f"No supported images found in {dataset_root} or its without_mask folder."
    )


def list_image_files(
    image_directory: Path,
    max_images: int | None,
) -> list[Path]:
    """Return naturally sorted image paths, optionally capped to a fixed count."""

    image_files = sorted(
        (
            path
            for path in image_directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=natural_sort_key,
    )
    if max_images is not None:
        image_files = image_files[:max_images]
    if not image_files:
        raise ValueError(f"No images available in {image_directory}")
    return image_files


def decode_and_normalize_image(
    image_path: tf.Tensor,
    image_size: int,
) -> tf.Tensor:
    """Decode one image, resize it, and normalize RGB pixels to ``[-1, 1]``."""

    encoded_image = tf.io.read_file(image_path)
    image = tf.io.decode_image(
        encoded_image,
        channels=3,
        expand_animations=False,
    )
    image = tf.image.resize(image, (image_size, image_size), antialias=True)
    image = (tf.cast(image, tf.float32) - 127.5) / 127.5
    image.set_shape((image_size, image_size, 3))
    return image


def build_face_dataset(
    image_files: list[Path],
    config: FaceGANConfig,
) -> tf.data.Dataset:
    """Create a shuffled, parallel, fixed-batch TensorFlow input pipeline."""

    path_strings = [str(path) for path in image_files]
    dataset = tf.data.Dataset.from_tensor_slices(path_strings)
    dataset = dataset.shuffle(
        buffer_size=len(path_strings),
        seed=config.seed,
        reshuffle_each_iteration=True,
    )
    dataset = dataset.map(
        lambda path: decode_and_normalize_image(path, config.image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    # Dropping the short final batch keeps real and generated batch sizes equal.
    dataset = dataset.batch(config.batch_size, drop_remainder=True)
    return dataset.prefetch(tf.data.AUTOTUNE)


def build_generator(config: FaceGANConfig) -> Model:
    """Create the notebook's downsample/upsample 128x128 face generator."""

    model = Sequential(name="face_generator")
    model.add(layers.Input(shape=(config.latent_dim,), name="latent_vector"))

    # This full-resolution projection preserves the notebook architecture and is
    # the generator's largest single dense allocation.
    model.add(
        layers.Dense(
            config.image_size * config.image_size * config.channels,
            use_bias=False,
        )
    )
    model.add(
        layers.Reshape((config.image_size, config.image_size, config.channels))
    )

    # Encoder-shaped section: 128 -> 64 -> 32 -> 16 pixels.
    model.add(
        layers.Conv2D(
            128, 4, strides=1, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(
        layers.Conv2D(
            128, 4, strides=2, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(negative_slope=0.2))

    model.add(
        layers.Conv2D(
            256, 4, strides=1, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(
        layers.Conv2D(
            256, 4, strides=2, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(negative_slope=0.2))

    model.add(
        layers.Conv2DTranspose(
            512, 4, strides=1, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(
        layers.Conv2D(
            512, 4, strides=2, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(layers.LeakyReLU(negative_slope=0.2))

    # Decoder-shaped section: 16 -> 32 -> 64 -> 128 pixels.
    model.add(
        layers.Conv2DTranspose(
            512, 4, strides=1, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(
        layers.Conv2DTranspose(
            512, 4, strides=2, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(negative_slope=0.2))

    model.add(
        layers.Conv2DTranspose(
            256, 4, strides=1, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(
        layers.Conv2DTranspose(
            256, 4, strides=2, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(layers.BatchNormalization())

    model.add(
        layers.Conv2DTranspose(
            128, 4, strides=2, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(
        layers.Conv2DTranspose(
            128, 4, strides=1, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(layers.BatchNormalization())
    model.add(
        layers.Conv2DTranspose(
            config.channels,
            4,
            strides=1,
            padding="same",
            activation="tanh",
        )
    )
    return model


def build_discriminator(config: FaceGANConfig) -> Model:
    """Create a strided-convolution discriminator that returns one logit."""

    model = Sequential(name="face_discriminator")
    model.add(
        layers.Input(
            shape=(config.image_size, config.image_size, config.channels),
            name="image",
        )
    )
    for filters in (128, 128, 256, 256):
        model.add(
            layers.Conv2D(
                filters,
                4,
                strides=2,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
            )
        )
        model.add(layers.BatchNormalization())
        model.add(layers.LeakyReLU(negative_slope=0.2))

    model.add(
        layers.Conv2D(
            512,
            4,
            strides=2,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )
    )
    model.add(layers.LeakyReLU(negative_slope=0.2))
    model.add(layers.Flatten())
    # No sigmoid: the configured binary cross-entropy operates on logits.
    model.add(layers.Dense(1))
    return model


def discriminator_loss(
    loss_function: tf.keras.losses.Loss,
    real_logits: tf.Tensor,
    fake_logits: tf.Tensor,
) -> tf.Tensor:
    """Return the discriminator's real-image and fake-image classification loss."""

    real_loss = loss_function(tf.ones_like(real_logits), real_logits)
    fake_loss = loss_function(tf.zeros_like(fake_logits), fake_logits)
    return real_loss + fake_loss


def generator_loss(
    loss_function: tf.keras.losses.Loss,
    fake_logits: tf.Tensor,
) -> tf.Tensor:
    """Penalize generated faces that the discriminator does not classify as real."""

    return loss_function(tf.ones_like(fake_logits), fake_logits)


class FaceGANTrainer:
    """Own the face models, RMSprop optimizers, and alternating update operations."""

    def __init__(
        self,
        generator: Model,
        discriminator: Model,
        config: FaceGANConfig,
    ) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self.loss_function = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        self.generator_optimizer = tf.keras.optimizers.RMSprop(
            learning_rate=config.learning_rate,
            clipvalue=config.gradient_clip_value,
        )
        self.discriminator_optimizer = tf.keras.optimizers.RMSprop(
            learning_rate=config.learning_rate,
            clipvalue=config.gradient_clip_value,
        )
        self.sample_noise = tf.random.stateless_normal(
            shape=(config.sample_count, config.latent_dim),
            seed=(config.seed, 0),
        )

    @tf.function(reduce_retracing=True)
    def train_step(self, real_images: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Update the discriminator once, then update the generator once."""

        current_batch_size = tf.shape(real_images)[0]
        discriminator_noise = tf.random.normal(
            (current_batch_size, self.config.latent_dim)
        )

        with tf.GradientTape() as discriminator_tape:
            generated_images = self.generator(discriminator_noise, training=True)
            real_logits = self.discriminator(real_images, training=True)
            fake_logits = self.discriminator(
                tf.stop_gradient(generated_images), training=True
            )
            discriminator_batch_loss = discriminator_loss(
                self.loss_function, real_logits, fake_logits
            )

        discriminator_gradients = discriminator_tape.gradient(
            discriminator_batch_loss,
            self.discriminator.trainable_variables,
        )
        self.discriminator_optimizer.apply_gradients(
            zip(discriminator_gradients, self.discriminator.trainable_variables)
        )

        generator_noise = tf.random.normal(
            (current_batch_size, self.config.latent_dim)
        )
        with tf.GradientTape() as generator_tape:
            generated_images = self.generator(generator_noise, training=True)
            # Inference mode prevents discriminator BatchNorm state updates while
            # still allowing gradients to flow through it into the generator.
            fake_logits = self.discriminator(generated_images, training=False)
            generator_batch_loss = generator_loss(
                self.loss_function, fake_logits
            )

        generator_gradients = generator_tape.gradient(
            generator_batch_loss,
            self.generator.trainable_variables,
        )
        self.generator_optimizer.apply_gradients(
            zip(generator_gradients, self.generator.trainable_variables)
        )
        return discriminator_batch_loss, generator_batch_loss

    def train_epoch(
        self,
        dataset: Iterable[tf.Tensor],
    ) -> dict[str, float]:
        """Train over one dataset pass and return mean batch losses."""

        discriminator_metric = tf.keras.metrics.Mean()
        generator_metric = tf.keras.metrics.Mean()

        for step, real_images in enumerate(dataset, start=1):
            discriminator_value, generator_value = self.train_step(real_images)
            discriminator_metric.update_state(discriminator_value)
            generator_metric.update_state(generator_value)

            if self.config.steps_per_epoch and step >= self.config.steps_per_epoch:
                break

        return {
            "discriminator_loss": float(discriminator_metric.result()),
            "generator_loss": float(generator_metric.result()),
        }


def save_image_grid(
    generator: Model,
    noise: tf.Tensor,
    destination: Path,
) -> None:
    """Render generated RGB faces to a square PNG grid."""

    images = generator(noise, training=False).numpy()
    images = np.clip((images + 1.0) / 2.0, 0.0, 1.0)
    columns = math.ceil(math.sqrt(len(images)))
    rows = math.ceil(len(images) / columns)

    figure, axes = plt.subplots(rows, columns, figsize=(columns * 2, rows * 2))
    for axis in np.atleast_1d(axes).ravel():
        axis.axis("off")
    for image, axis in zip(images, np.atleast_1d(axes).ravel()):
        axis.imshow(image)

    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(pad=0.05)
    figure.savefig(destination, dpi=140, bbox_inches="tight")
    plt.close(figure)


def train(
    trainer: FaceGANTrainer,
    dataset: tf.data.Dataset,
    output_directory: Path,
) -> None:
    """Run all epochs, save progress grids, and persist both final models."""

    output_directory.mkdir(parents=True, exist_ok=True)
    sample_directory = output_directory / "samples"

    for epoch in range(1, trainer.config.epochs + 1):
        metrics = trainer.train_epoch(dataset)
        print(
            f"epoch={epoch:03d}/{trainer.config.epochs:03d} "
            f"d_loss={metrics['discriminator_loss']:.4f} "
            f"g_loss={metrics['generator_loss']:.4f}"
        )

        if epoch == 1 or epoch % trainer.config.sample_every == 0:
            save_image_grid(
                trainer.generator,
                trainer.sample_noise,
                sample_directory / f"epoch_{epoch:03d}.png",
            )

    trainer.generator.save(output_directory / "face_generator.keras")
    trainer.discriminator.save(output_directory / "face_discriminator.keras")


def parse_arguments() -> argparse.Namespace:
    """Parse dataset, training, and artifact command-line settings."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Extracted dataset root or the directory containing face images.",
    )
    parser.add_argument("--max-images", type=int, default=9_090)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/face_gan"),
    )
    return parser.parse_args()


def main() -> None:
    """Resolve the face dataset, build the GAN, and start training."""

    arguments = parse_arguments()
    if arguments.max_images < 1:
        raise ValueError("--max-images must be at least 1")
    if arguments.sample_every < 1:
        raise ValueError("--sample-every must be at least 1")
    if arguments.steps_per_epoch is not None and arguments.steps_per_epoch < 1:
        raise ValueError("--steps-per-epoch must be at least 1")

    config = FaceGANConfig(
        latent_dim=arguments.latent_dim,
        batch_size=arguments.batch_size,
        epochs=arguments.epochs,
        learning_rate=arguments.learning_rate,
        max_images=arguments.max_images,
        sample_every=arguments.sample_every,
        seed=arguments.seed,
        steps_per_epoch=arguments.steps_per_epoch,
    )
    configure_reproducibility(config.seed)

    image_directory = resolve_image_directory(arguments.data_dir)
    image_files = list_image_files(image_directory, config.max_images)
    print(f"Loaded {len(image_files):,} image paths from {image_directory}.")
    dataset = build_face_dataset(image_files, config)

    generator = build_generator(config)
    discriminator = build_discriminator(config)
    generator.summary()
    discriminator.summary()

    trainer = FaceGANTrainer(generator, discriminator, config)
    train(trainer, dataset, arguments.output_dir.expanduser().resolve())


if __name__ == "__main__":
    main()
