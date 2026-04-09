"""Autoencoder reducer — deep nonlinear dimensionality reduction.

Requires optional dependency: ``pip install dimkit[deep]``
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dimkit.base import BaseReducer
from dimkit.utils.validation import check_optional_dependency


class AutoencoderReducer(BaseReducer):
    """Nonlinear dimensionality reduction using a feedforward autoencoder.

    Trains a symmetric encoder–decoder network (PyTorch) where the bottleneck
    layer has ``n_components`` units. The encoder half is used for
    ``transform()``.

    Requires ``torch``. Install with::

        pip install dimkit[deep]

    Parameters
    ----------
    n_components:
        Bottleneck dimension (latent code size).
    random_state:
        Random seed for weight initialisation and data shuffling.
    hidden_dims:
        Sequence of hidden layer widths for the **encoder**. The decoder
        mirrors this in reverse. Defaults to ``[128, 64]``.
    epochs:
        Number of training epochs.
    batch_size:
        Mini-batch size.
    learning_rate:
        Adam optimiser learning rate.
    activation:
        Activation function: ``"relu"`` (default), ``"tanh"``, or
        ``"leaky_relu"``.

    Examples
    --------
    >>> from dimkit.reducers.autoencoder import AutoencoderReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((500, 30)).astype("float32")
    >>> reducer = AutoencoderReducer(n_components=4, epochs=50)
    >>> X_reduced = reducer.fit_transform(X)
    >>> X_recon = reducer.inverse_transform(X_reduced)
    """

    method_name = "Autoencoder"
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
        activation: str = "relu",
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.hidden_dims = hidden_dims or [128, 64]
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.activation = activation
        self._encoder: Optional[object] = None
        self._decoder: Optional[object] = None
        self.training_losses_: List[float] = []

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "AutoencoderReducer":
        self.fit_transform(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        check_optional_dependency("torch", "deep")
        import torch  # noqa: PLC0415

        X = np.asarray(X, dtype=np.float32)
        self._encoder.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            tensor = torch.tensor(X)
            return self._encoder(tensor).numpy()  # type: ignore[union-attr]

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

        encoder_layers, decoder_layers = self._build_layers(n_features, nn)
        self._encoder = nn.Sequential(*encoder_layers)
        self._decoder = nn.Sequential(*decoder_layers)

        params = list(self._encoder.parameters()) + list(self._decoder.parameters())  # type: ignore[union-attr]
        optimiser = torch.optim.Adam(params, lr=self.learning_rate)
        criterion = nn.MSELoss()

        dataset = TensorDataset(torch.tensor(X))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.training_losses_ = []
        t0 = time.perf_counter()
        self._encoder.train()  # type: ignore[union-attr]
        self._decoder.train()  # type: ignore[union-attr]
        for _ in range(self.epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                optimiser.zero_grad()
                encoded = self._encoder(batch)  # type: ignore[operator]
                decoded = self._decoder(encoded)  # type: ignore[operator]
                loss = criterion(decoded, batch)
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item()
            self.training_losses_.append(epoch_loss / len(loader))

        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return self.transform(X)

    def inverse_transform(self, X_reduced: np.ndarray) -> np.ndarray:
        """Decode latent representations back to the original feature space."""
        self._check_fitted()
        check_optional_dependency("torch", "deep")
        import torch  # noqa: PLC0415

        X_reduced = np.asarray(X_reduced, dtype=np.float32)
        self._decoder.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            tensor = torch.tensor(X_reduced)
            return self._decoder(tensor).numpy()  # type: ignore[union-attr]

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
            "final_training_loss": self.training_losses_[-1] if self.training_losses_ else None,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_layers(
        self,
        n_features: int,
        nn: object,
    ) -> Tuple[list, list]:
        """Build encoder and decoder layer lists."""
        act = self._get_activation(nn)

        # Encoder: n_features → hidden_dims → n_components
        enc_layers: list = []
        in_dim = n_features
        for h in self.hidden_dims:
            enc_layers += [nn.Linear(in_dim, h), act()]  # type: ignore[attr-defined]
            in_dim = h
        enc_layers.append(nn.Linear(in_dim, self.n_components))  # type: ignore[attr-defined]

        # Decoder: n_components → reversed hidden_dims → n_features
        dec_layers: list = []
        out_dims = list(reversed(self.hidden_dims)) + [n_features]
        in_dim = self.n_components
        for i, h in enumerate(out_dims):
            dec_layers.append(nn.Linear(in_dim, h))  # type: ignore[attr-defined]
            if i < len(out_dims) - 1:
                dec_layers.append(act())
            in_dim = h

        return enc_layers, dec_layers

    def _get_activation(self, nn: object) -> type:
        activations = {
            "relu": nn.ReLU,  # type: ignore[attr-defined]
            "tanh": nn.Tanh,  # type: ignore[attr-defined]
            "leaky_relu": nn.LeakyReLU,  # type: ignore[attr-defined]
        }
        if self.activation not in activations:
            raise ValueError(
                f"Unknown activation '{self.activation}'. "
                f"Choose from: {list(activations)}"
            )
        return activations[self.activation]

    def get_interpretation(self) -> str:
        return (
            "Autoencoder (Deep Nonlinear Autoencoder)\n"
            "  Nonlinear | Stochastic | Learned latent representation\n\n"
            "  Trains a neural network to compress data to a bottleneck of\n"
            "  n_components units and reconstruct the input. The encoder\n"
            "  produces the embedding; the decoder enables reconstruction.\n\n"
            "  Best for: large datasets with complex nonlinear structure,\n"
            "             when reconstruction quality matters.\n"
            "  Avoid when: dataset is small (overfitting risk), or quick\n"
            "               exploratory analysis is needed.\n"
            "  Caution: requires tuning (epochs, hidden_dims, learning_rate);\n"
            "           not interpretable; requires torch."
        )
