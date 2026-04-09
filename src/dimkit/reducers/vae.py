"""Variational Autoencoder (VAE) reducer.

Requires optional dependency: ``pip install dimkit[deep]``
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dimkit.base import BaseReducer
from dimkit.utils.validation import check_optional_dependency


class VAEReducer(BaseReducer):
    """Nonlinear dimensionality reduction using a Variational Autoencoder.

    A VAE learns a probabilistic latent space by training an encoder that
    predicts a Gaussian distribution (mean ``μ`` and log-variance ``log σ²``)
    and a decoder that reconstructs input from samples drawn from that
    distribution. The KL-divergence term regularises the latent space to be
    smooth and continuous, making it suitable for generation as well as
    compression.

    ``transform()`` returns the posterior mean ``μ`` — the most probable
    point in the latent space for each input.

    Requires ``torch``. Install with::

        pip install dimkit[deep]

    Parameters
    ----------
    n_components:
        Latent dimension (bottleneck size).
    random_state:
        Seed for weight initialisation and training.
    hidden_dims:
        Encoder hidden layer widths. The decoder mirrors these in reverse.
        Default: ``[128, 64]``.
    epochs:
        Training epochs.
    batch_size:
        Mini-batch size.
    learning_rate:
        Adam optimiser learning rate.
    beta:
        Weight on the KL-divergence term (``beta-VAE``). ``beta=1`` is the
        standard VAE. Higher values enforce a more disentangled latent space
        but may reduce reconstruction quality.
    activation:
        Hidden layer activation: ``"relu"``, ``"tanh"``, or ``"leaky_relu"``.

    Attributes
    ----------
    training_losses_ : list[float]
        Per-epoch total loss (reconstruction + beta * KL).
    recon_losses_ : list[float]
        Per-epoch reconstruction loss (MSE).
    kl_losses_ : list[float]
        Per-epoch KL divergence.

    Examples
    --------
    >>> from dimkit.reducers.vae import VAEReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((500, 30)).astype("float32")
    >>> reducer = VAEReducer(n_components=4, epochs=50, beta=1.0)
    >>> X_latent = reducer.fit_transform(X)       # returns μ
    >>> X_recon  = reducer.inverse_transform(X_latent)
    >>> X_sample = reducer.sample(n=10)           # sample from the prior
    """

    method_name = "VAE"
    method_family = "deep"
    linearity = "nonlinear"
    deterministic = False
    supports_transform = True
    supports_explained_variance = False
    supports_inverse_transform = True
    scalability = "high"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        hidden_dims: Optional[List[int]] = None,
        epochs: int = 100,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        beta: float = 1.0,
        activation: str = "relu",
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.hidden_dims = hidden_dims or [128, 64]
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.beta = beta
        self.activation = activation
        self._encoder: Optional[object] = None
        self._decoder: Optional[object] = None
        self._fc_mu: Optional[object] = None
        self._fc_log_var: Optional[object] = None
        self.training_losses_: List[float] = []
        self.recon_losses_: List[float] = []
        self.kl_losses_: List[float] = []

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "VAEReducer":
        self.fit_transform(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return the posterior mean μ for each input (deterministic encoding)."""
        self._check_fitted()
        check_optional_dependency("torch", "deep")
        import torch  # noqa: PLC0415

        X = np.asarray(X, dtype=np.float32)
        self._encoder.eval()  # type: ignore[union-attr]
        self._fc_mu.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            t = torch.tensor(X)
            h = self._encoder(t)  # type: ignore[operator]
            mu = self._fc_mu(h)  # type: ignore[operator]
            return mu.numpy()

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        check_optional_dependency("torch", "deep")
        import torch  # noqa: PLC0415
        import torch.nn as nn  # noqa: PLC0415
        from torch.utils.data import DataLoader, TensorDataset  # noqa: PLC0415

        X = self._validate(X)
        X = X.astype(np.float32)
        n_features = X.shape[1]

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        # Build encoder body, mu/logvar heads, and decoder
        act = self._get_activation(nn)
        enc_body, dec_layers = self._build_layers(n_features, nn, act)
        self._encoder = nn.Sequential(*enc_body)
        self._fc_mu = nn.Linear(self.hidden_dims[-1], self.n_components)
        self._fc_log_var = nn.Linear(self.hidden_dims[-1], self.n_components)
        self._decoder = nn.Sequential(*dec_layers)

        all_params = (
            list(self._encoder.parameters())  # type: ignore[union-attr]
            + list(self._fc_mu.parameters())  # type: ignore[union-attr]
            + list(self._fc_log_var.parameters())  # type: ignore[union-attr]
            + list(self._decoder.parameters())  # type: ignore[union-attr]
        )
        optimiser = torch.optim.Adam(all_params, lr=self.learning_rate)
        dataset = TensorDataset(torch.tensor(X))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.training_losses_ = []
        self.recon_losses_ = []
        self.kl_losses_ = []

        t0 = time.perf_counter()
        for _ in range(self.epochs):
            epoch_total = epoch_recon = epoch_kl = 0.0
            for (batch,) in loader:
                optimiser.zero_grad()
                mu, log_var = self._encode(batch)
                z = self._reparametrize(mu, log_var)
                x_recon = self._decoder(z)  # type: ignore[operator]
                recon_loss = nn.functional.mse_loss(x_recon, batch, reduction="mean")
                kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
                loss = recon_loss + self.beta * kl_loss
                loss.backward()
                optimiser.step()
                epoch_total += loss.item()
                epoch_recon += recon_loss.item()
                epoch_kl += kl_loss.item()
            n_batches = len(loader)
            self.training_losses_.append(epoch_total / n_batches)
            self.recon_losses_.append(epoch_recon / n_batches)
            self.kl_losses_.append(epoch_kl / n_batches)

        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return self.transform(X)

    def inverse_transform(self, X_reduced: np.ndarray) -> np.ndarray:
        """Decode latent codes back to the original feature space."""
        self._check_fitted()
        check_optional_dependency("torch", "deep")
        import torch  # noqa: PLC0415

        self._decoder.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            z = torch.tensor(np.asarray(X_reduced, dtype=np.float32))
            return self._decoder(z).numpy()  # type: ignore[operator]

    def sample(self, n: int = 1) -> np.ndarray:
        """Sample from the standard normal prior and decode.

        Parameters
        ----------
        n:
            Number of samples to generate.

        Returns
        -------
        np.ndarray of shape ``(n, n_features)``.
        """
        self._check_fitted()
        check_optional_dependency("torch", "deep")
        import torch  # noqa: PLC0415

        z = torch.randn(n, self.n_components)
        self._decoder.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            return self._decoder(z).numpy()  # type: ignore[operator]

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "hidden_dims": self.hidden_dims,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "beta": self.beta,
            "activation": self.activation,
        }

    def get_evaluation_metrics(
        self,
        X_original: np.ndarray,
        X_reduced: np.ndarray,
    ) -> Dict[str, Any]:
        if not self._is_fitted:
            return {}
        X_recon = self.inverse_transform(X_reduced)
        mse = float(np.mean((X_original.astype(np.float32) - X_recon) ** 2))
        return {
            "reconstruction_mse": mse,
            "final_total_loss": self.training_losses_[-1] if self.training_losses_ else None,
            "final_recon_loss": self.recon_losses_[-1] if self.recon_losses_ else None,
            "final_kl_loss": self.kl_losses_[-1] if self.kl_losses_ else None,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode(self, x: object) -> Tuple[object, object]:
        h = self._encoder(x)  # type: ignore[operator]
        return self._fc_mu(h), self._fc_log_var(h)  # type: ignore[operator]

    def _reparametrize(self, mu: object, log_var: object) -> object:
        import torch  # noqa: PLC0415

        std = torch.exp(0.5 * log_var)  # type: ignore[operator]
        eps = torch.randn_like(std)
        return mu + eps * std  # type: ignore[operator]

    def _build_layers(
        self,
        n_features: int,
        nn: object,
        act: type,
    ) -> Tuple[list, list]:
        # Encoder body: n_features → hidden_dims[-1]
        enc: list = []
        in_dim = n_features
        for h in self.hidden_dims:
            enc += [nn.Linear(in_dim, h), act()]  # type: ignore[attr-defined]
            in_dim = h
        # Note: fc_mu and fc_log_var are separate heads after the encoder body

        # Decoder: n_components → reversed hidden_dims → n_features
        dec: list = []
        out_dims = list(reversed(self.hidden_dims)) + [n_features]
        in_dim = self.n_components
        for i, h in enumerate(out_dims):
            dec.append(nn.Linear(in_dim, h))  # type: ignore[attr-defined]
            if i < len(out_dims) - 1:
                dec.append(act())
            in_dim = h

        return enc, dec

    def _get_activation(self, nn: object) -> type:
        mapping = {
            "relu": nn.ReLU,  # type: ignore[attr-defined]
            "tanh": nn.Tanh,  # type: ignore[attr-defined]
            "leaky_relu": nn.LeakyReLU,  # type: ignore[attr-defined]
        }
        if self.activation not in mapping:
            raise ValueError(
                f"Unknown activation '{self.activation}'. Choose from: {list(mapping)}"
            )
        return mapping[self.activation]

    def get_interpretation(self) -> str:
        return (
            "VAE (Variational Autoencoder)\n"
            "  Nonlinear | Stochastic | Probabilistic latent space\n\n"
            "  Learns a Gaussian distribution over the latent space for each\n"
            "  input. The encoder outputs (μ, σ²); transform() returns μ.\n"
            "  The KL term regularises the latent space to be smooth, enabling\n"
            "  generation via sampling from the prior N(0, I).\n\n"
            "  Best for: generative modelling, smooth latent interpolation,\n"
            "             large datasets with complex nonlinear structure.\n"
            "  Avoid when: small datasets, quick EDA, or interpretability needed.\n\n"
            "  Cautions:\n"
            "  - beta > 1 encourages disentanglement at the cost of reconstruction.\n"
            "  - Requires tuning: hidden_dims, epochs, learning_rate, beta.\n"
            "  - Requires pip install dimkit[deep]."
        )
