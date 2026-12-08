"""Step 2. Train the perfume VAE (Lecture 5) and precompute latent distributions.

Loss = binary cross-entropy reconstruction (Lecture 2) + beta * KL(q(z|x) || N(0, I)) (Lectures 2, 5)
beta is annealed linearly 0 -> beta_max over the first ANNEAL_EPOCHS epochs to avoid posterior collapse.

Usage:
  python ml/train_vae.py                 # main model, latent_dim = 16
  python ml/train_vae.py --dims 2 3 8 16 32 --epochs 30   # latent dimension study
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
import keras
from keras import layers, ops

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
SEED = 42


class Sampling(layers.Layer):
    """Reparameterization trick: z = mu + sigma * eps."""

    def call(self, inputs):
        mu, logvar = inputs
        eps = keras.random.normal(ops.shape(mu), seed=None)
        return mu + ops.exp(0.5 * logvar) * eps


def build_encoder(input_dim, latent_dim):
    x_in = keras.Input((input_dim,), name="notes_multi_hot")
    h = layers.Dense(512, activation="relu")(x_in)
    h = layers.Dropout(0.2)(h)
    h = layers.Dense(128, activation="relu")(h)
    mu = layers.Dense(latent_dim, name="mu")(h)
    logvar = layers.Dense(latent_dim, name="logvar")(h)
    return keras.Model(x_in, [mu, logvar], name="encoder")


def build_decoder(input_dim, latent_dim):
    z_in = keras.Input((latent_dim,), name="z")
    h = layers.Dense(128, activation="relu")(z_in)
    h = layers.Dense(512, activation="relu")(h)
    out = layers.Dense(input_dim, activation="sigmoid")(h)
    return keras.Model(z_in, out, name="decoder")


class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kw):
        super().__init__(**kw)
        self.encoder = encoder
        self.decoder = decoder
        self.sampler = Sampling()
        self.beta = tf.Variable(0.0, trainable=False, dtype="float32")
        self.loss_t = keras.metrics.Mean(name="loss")
        self.rec_t = keras.metrics.Mean(name="rec")
        self.kl_t = keras.metrics.Mean(name="kl")

    @property
    def metrics(self):
        return [self.loss_t, self.rec_t, self.kl_t]

    def vae_terms(self, x, training):
        mu, logvar = self.encoder(x, training=training)
        z = self.sampler([mu, logvar])
        x_hat = self.decoder(z, training=training)
        eps = 1e-7
        bce = -(x * ops.log(x_hat + eps) + (1 - x) * ops.log(1 - x_hat + eps))
        rec = ops.mean(ops.sum(bce, axis=1))
        kl = ops.mean(ops.sum(-0.5 * (1 + logvar - ops.square(mu) - ops.exp(logvar)), axis=1))
        return rec, kl

    def train_step(self, x):
        with tf.GradientTape() as tape:
            rec, kl = self.vae_terms(x, True)
            loss = rec + self.beta * kl
        grads = tape.gradient(loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.loss_t.update_state(rec + kl)
        self.rec_t.update_state(rec)
        self.kl_t.update_state(kl)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, x):
        rec, kl = self.vae_terms(x, False)
        self.loss_t.update_state(rec + kl)
        self.rec_t.update_state(rec)
        self.kl_t.update_state(kl)
        return {m.name: m.result() for m in self.metrics}


class BetaAnneal(keras.callbacks.Callback):
    def __init__(self, anneal_epochs, beta_max=1.0):
        super().__init__()
        self.n = anneal_epochs
        self.beta_max = beta_max

    def on_epoch_begin(self, epoch, logs=None):
        self.model.beta.assign(self.beta_max * min(1.0, epoch / max(1, self.n)))


def train(latent_dim, epochs, anneal_epochs, save_main, beta_max=1.0, tag=""):
    keras.utils.set_random_seed(SEED)
    X = np.load(PROC / "X.npy")
    n = len(X)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    n_val = int(0.1 * n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    enc = build_encoder(X.shape[1], latent_dim)
    dec = build_decoder(X.shape[1], latent_dim)
    vae = VAE(enc, dec)
    vae.compile(optimizer=keras.optimizers.Adam(1e-3))
    hist = vae.fit(
        X[tr_idx], validation_data=(X[val_idx],), epochs=epochs, batch_size=256,
        callbacks=[BetaAnneal(anneal_epochs, beta_max)], verbose=2,
    )
    mu, logvar = enc.predict(X, batch_size=1024, verbose=0)

    # Top-k note recall on validation set using the posterior mean (deterministic reconstruction)
    x_hat = dec.predict(mu[val_idx], batch_size=1024, verbose=0)
    k = 10
    topk = np.argsort(-x_hat, axis=1)[:, :k]
    Xv = X[val_idx]
    hits = np.take_along_axis(Xv, topk, axis=1).sum(1)
    recall_at_k = float(np.mean(hits / np.minimum(Xv.sum(1), k)))

    result = {
        "latent_dim": latent_dim,
        "beta_max": beta_max,
        "epochs": epochs,
        "final_train": {k2: float(v[-1]) for k2, v in hist.history.items() if not k2.startswith("val_")},
        "final_val": {k2: float(v[-1]) for k2, v in hist.history.items() if k2.startswith("val_")},
        "val_recall_at_10": recall_at_k,
        "history": {k2: [float(x) for x in v] for k2, v in hist.history.items()},
    }
    out = MODELS / f"latent_{latent_dim}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "mu.npy", mu.astype(np.float32))
    np.save(out / "logvar.npy", logvar.astype(np.float32))
    np.save(out / "val_idx.npy", val_idx)
    (out / "train_result.json").write_text(json.dumps(result, indent=1))
    if save_main:
        enc.save(MODELS / "encoder.keras")
        dec.save(MODELS / "decoder.keras")
    print(f"[dim={latent_dim}] val_rec={result['final_val'].get('val_rec'):.3f} "
          f"val_kl={result['final_val'].get('val_kl'):.3f} recall@10={recall_at_k:.3f}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[16])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--anneal", type=int, default=20)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--save_main", action="store_true")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    for d in a.dims:
        train(d, a.epochs, a.anneal, save_main=a.save_main, beta_max=a.beta, tag=a.tag)
