"""Train an unconditional GAN on CIFAR-10 images."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, Sequential, layers


@dataclass(frozen=True)
class CifarGANConfig:
    """Hyperparameters and runtime settings for CIFAR-10 GAN training."""

    latent_dim: int = 100
    batch_size: int = 128
    epochs: int = 200
    learning_rate: float = 2e-4
    beta_1: float = 0.5
    sample_count: int = 49
    sample_every: int = 1
    seed: int = 42
    steps_per_epoch: int | None = None


def configure_reproducibility(seed: int) -> None:
    """Seed NumPy and TensorFlow without forcing deterministic GPU kernels."""

    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_cifar10_dataset(config: CifarGANConfig) -> tuple[tf.data.Dataset, int]:
    """Load CIFAR-10 and normalize RGB pixels from ``[0, 255]`` to ``[-1, 1]``."""

    (train_images, _), (_, _) = tf.keras.datasets.cifar10.load_data()
    train_images = train_images.astype(np.float32)
    train_images = (train_images - 127.5) / 127.5

    dataset = tf.data.Dataset.from_tensor_slices(train_images)
    dataset = dataset.shuffle(
        buffer_size=len(train_images),
        seed=config.seed,
        reshuffle_each_iteration=True,
    )
    # A fixed batch shape avoids retracing the compiled training step.
    dataset = dataset.batch(config.batch_size, drop_remainder=True)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset, len(train_images)


def build_generator(latent_dim: int = 100) -> Model:
    """Create the 100-D noise to 32x32 RGB generator from the notebook."""

    return Sequential(
        [
            layers.Input(shape=(latent_dim,), name="latent_vector"),
            # Project one noise vector into a small spatial feature map.
            layers.Dense(4 * 4 * 256),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Reshape((4, 4, 256)),
            layers.Conv2DTranspose(128, 4, strides=2, padding="same"),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Conv2DTranspose(128, 4, strides=2, padding="same"),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Conv2DTranspose(128, 4, strides=2, padding="same"),
            layers.LeakyReLU(negative_slope=0.2),
            # Tanh matches the [-1, 1] normalization applied to real images.
            layers.Conv2D(3, 3, activation="tanh", padding="same"),
        ],
        name="cifar10_generator",
    )


def build_discriminator() -> Model:
    """Create a discriminator that maps a 32x32 RGB image to one logit."""

    return Sequential(
        [
            layers.Input(shape=(32, 32, 3), name="image"),
            layers.Conv2D(64, 3, padding="same"),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Conv2D(128, 3, strides=2, padding="same"),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Conv2D(128, 3, strides=2, padding="same"),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Conv2D(256, 3, strides=2, padding="same"),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Flatten(),
            layers.Dropout(0.4),
            # No sigmoid: BinaryCrossentropy consumes numerically stable logits.
            layers.Dense(1),
        ],
        name="cifar10_discriminator",
    )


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
    """Penalize generated images that the discriminator does not classify as real."""

    return loss_function(tf.ones_like(fake_logits), fake_logits)


class CifarGANTrainer:
    """Own the models, optimizers, and alternating GAN update operations."""

    def __init__(
        self,
        generator: Model,
        discriminator: Model,
        config: CifarGANConfig,
    ) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self.loss_function = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        self.generator_optimizer = tf.keras.optimizers.Adam(
            learning_rate=config.learning_rate,
            beta_1=config.beta_1,
        )
        self.discriminator_optimizer = tf.keras.optimizers.Adam(
            learning_rate=config.learning_rate,
            beta_1=config.beta_1,
        )
        # Stateless noise keeps progress samples comparable between epochs.
        self.sample_noise = tf.random.stateless_normal(
            shape=(config.sample_count, config.latent_dim),
            seed=(config.seed, 0),
        )

    @tf.function(reduce_retracing=True)
    def train_step(
        self,
        real_images: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        """Update the discriminator once, then update the generator once."""

        current_batch_size = tf.shape(real_images)[0]

        # The discriminator sees real images and detached generator output.
        discriminator_noise = tf.random.normal(
            (current_batch_size, self.config.latent_dim)
        )
        with tf.GradientTape() as discriminator_tape:
            fake_images = self.generator(discriminator_noise, training=True)
            real_logits = self.discriminator(real_images, training=True)
            fake_logits = self.discriminator(
                tf.stop_gradient(fake_images), training=True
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

        # The discriminator participates in backpropagation but its weights are
        # absent from the optimizer call, so only generator parameters change.
        generator_noise = tf.random.normal(
            (current_batch_size, self.config.latent_dim)
        )
        with tf.GradientTape() as generator_tape:
            generated_images = self.generator(generator_noise, training=True)
            generated_logits = self.discriminator(generated_images, training=False)
            generator_batch_loss = generator_loss(
                self.loss_function, generated_logits
            )

        generator_gradients = generator_tape.gradient(
            generator_batch_loss,
            self.generator.trainable_variables,
        )
        self.generator_optimizer.apply_gradients(
            zip(generator_gradients, self.generator.trainable_variables)
        )

        real_accuracy = tf.reduce_mean(
            tf.cast(tf.math.sigmoid(real_logits) >= 0.5, tf.float32)
        )
        fake_accuracy = tf.reduce_mean(
            tf.cast(tf.math.sigmoid(fake_logits) < 0.5, tf.float32)
        )
        return (
            discriminator_batch_loss,
            generator_batch_loss,
            real_accuracy,
            fake_accuracy,
        )

    def train_epoch(
        self,
        dataset: Iterable[tf.Tensor],
    ) -> dict[str, float]:
        """Train over one dataset pass and return mean batch metrics."""

        metrics = {
            "discriminator_loss": tf.keras.metrics.Mean(),
            "generator_loss": tf.keras.metrics.Mean(),
            "real_accuracy": tf.keras.metrics.Mean(),
            "fake_accuracy": tf.keras.metrics.Mean(),
        }

        for step, real_images in enumerate(dataset, start=1):
            discriminator_value, generator_value, real_value, fake_value = (
                self.train_step(real_images)
            )
            metrics["discriminator_loss"].update_state(discriminator_value)
            metrics["generator_loss"].update_state(generator_value)
            metrics["real_accuracy"].update_state(real_value)
            metrics["fake_accuracy"].update_state(fake_value)

            if self.config.steps_per_epoch and step >= self.config.steps_per_epoch:
                break

        return {name: float(metric.result()) for name, metric in metrics.items()}


def save_image_grid(
    generator: Model,
    noise: tf.Tensor,
    destination: Path,
) -> None:
    """Render generated RGB images to a square PNG grid."""

    images = generator(noise, training=False).numpy()
    images = np.clip((images + 1.0) / 2.0, 0.0, 1.0)
    columns = math.ceil(math.sqrt(len(images)))
    rows = math.ceil(len(images) / columns)

    figure, axes = plt.subplots(rows, columns, figsize=(columns, rows))
    for axis in np.atleast_1d(axes).ravel():
        axis.axis("off")
    for image, axis in zip(images, np.atleast_1d(axes).ravel()):
        axis.imshow(image)

    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(pad=0.05)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)


def train(
    trainer: CifarGANTrainer,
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
            f"g_loss={metrics['generator_loss']:.4f} "
            f"real_acc={metrics['real_accuracy']:.2%} "
            f"fake_acc={metrics['fake_accuracy']:.2%}"
        )

        if epoch == 1 or epoch % trainer.config.sample_every == 0:
            save_image_grid(
                trainer.generator,
                trainer.sample_noise,
                sample_directory / f"epoch_{epoch:03d}.png",
            )

    trainer.generator.save(output_directory / "cifar10_generator.keras")
    trainer.discriminator.save(output_directory / "cifar10_discriminator.keras")


def parse_arguments() -> argparse.Namespace:
    """Parse command-line overrides for training and artifact paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/cifar10_gan"),
    )
    return parser.parse_args()


def main() -> None:
    """Build the CIFAR-10 GAN and start training from CLI settings."""

    arguments = parse_arguments()
    if arguments.sample_every < 1:
        raise ValueError("--sample-every must be at least 1")
    if arguments.steps_per_epoch is not None and arguments.steps_per_epoch < 1:
        raise ValueError("--steps-per-epoch must be at least 1")

    config = CifarGANConfig(
        latent_dim=arguments.latent_dim,
        batch_size=arguments.batch_size,
        epochs=arguments.epochs,
        learning_rate=arguments.learning_rate,
        sample_every=arguments.sample_every,
        seed=arguments.seed,
        steps_per_epoch=arguments.steps_per_epoch,
    )
    configure_reproducibility(config.seed)
    dataset, image_count = load_cifar10_dataset(config)
    print(f"Loaded {image_count:,} CIFAR-10 training images.")

    generator = build_generator(config.latent_dim)
    discriminator = build_discriminator()
    generator.summary()
    discriminator.summary()

    trainer = CifarGANTrainer(generator, discriminator, config)
    train(trainer, dataset, arguments.output_dir.expanduser().resolve())


if __name__ == "__main__":
    main()
