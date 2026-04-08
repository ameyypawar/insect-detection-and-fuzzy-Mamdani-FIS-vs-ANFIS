"""Custom ANFIS (Adaptive Neuro-Fuzzy Inference System) using TensorFlow."""
import numpy as np
import tensorflow as tf
from sklearn.cluster import KMeans


class ANFISModel(tf.keras.Model):
    """ANFIS for multi-class classification.

    Architecture (5 layers):
      L1: Gaussian MF fuzzification (trainable centers and widths)
      L2: Rule firing strengths (log-space product)
      L3: Firing strength normalization
      L4: TSK linear consequents
      L5: Weighted sum + softmax
    """

    def __init__(self, n_inputs, n_rules, n_classes, **kwargs):
        super().__init__(**kwargs)
        self.n_inputs = n_inputs
        self.n_rules = n_rules
        self.n_classes = n_classes

        # Layer 1: Gaussian MF parameters
        self.centers = self.add_weight(
            name="centers", shape=(n_rules, n_inputs),
            initializer="glorot_uniform", trainable=True,
        )
        self.log_sigmas = self.add_weight(
            name="log_sigmas", shape=(n_rules, n_inputs),
            initializer="zeros", trainable=True,
        )

        # Layer 4: TSK consequent parameters (linear)
        self.consequent_w = self.add_weight(
            name="consequent_w", shape=(n_rules, n_classes, n_inputs),
            initializer="glorot_uniform", trainable=True,
        )
        self.consequent_b = self.add_weight(
            name="consequent_b", shape=(n_rules, n_classes),
            initializer="zeros", trainable=True,
        )

    def get_config(self):
        config = super().get_config()
        config.update({
            "n_inputs": self.n_inputs,
            "n_rules": self.n_rules,
            "n_classes": self.n_classes,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    def call(self, inputs, training=False):
        # inputs shape: (batch, n_inputs)
        x = tf.cast(inputs, tf.float32)

        # Layer 1: Fuzzification — Gaussian MFs
        # x: (batch, 1, n_inputs), centers: (n_rules, n_inputs)
        x_expanded = tf.expand_dims(x, axis=1)  # (batch, 1, n_inputs)
        sigmas = tf.exp(self.log_sigmas) + 1e-8  # (n_rules, n_inputs)
        # Membership: exp(-(x - c)^2 / (2 * sigma^2))
        diff = x_expanded - self.centers  # (batch, n_rules, n_inputs)
        membership = tf.exp(-0.5 * tf.square(diff / sigmas))  # (batch, n_rules, n_inputs)

        # Layer 2: Rule firing strengths (log-space for stability)
        log_membership = tf.math.log(tf.clip_by_value(membership, 1e-8, 1.0))
        log_firing = tf.reduce_sum(log_membership, axis=-1)  # (batch, n_rules)
        firing = tf.exp(log_firing)  # (batch, n_rules)

        # Layer 3: Normalization
        firing_sum = tf.reduce_sum(firing, axis=-1, keepdims=True) + 1e-8
        normalized_firing = firing / firing_sum  # (batch, n_rules)

        # Layer 4: TSK consequents
        # For each rule r, class c: f_rc = sum(w_rci * x_i) + b_rc
        # consequent_w: (n_rules, n_classes, n_inputs)
        # x_expanded for matmul: (batch, 1, n_inputs) -> einsum
        consequents = tf.einsum("bi,rci->brc", x, self.consequent_w) + self.consequent_b
        # consequents: (batch, n_rules, n_classes)

        # Layer 5: Weighted sum
        # normalized_firing: (batch, n_rules) -> (batch, n_rules, 1)
        weighted = tf.expand_dims(normalized_firing, -1) * consequents
        output = tf.reduce_sum(weighted, axis=1)  # (batch, n_classes)

        # Softmax for classification
        return tf.nn.softmax(output, axis=-1)

    def initialize_from_data(self, X_train):
        """Initialize MF centers from K-means clustering."""
        print(f"  Initializing ANFIS with K-means ({self.n_rules} clusters)...")
        km = KMeans(n_clusters=self.n_rules, random_state=42, n_init=10)
        km.fit(X_train)

        centers = km.cluster_centers_.astype(np.float32)
        # Compute per-cluster std
        labels = km.labels_
        log_sigmas = np.zeros_like(centers)
        for r in range(self.n_rules):
            mask = labels == r
            if mask.sum() > 1:
                std = X_train[mask].std(axis=0)
                std = np.maximum(std, 0.1)
            else:
                std = np.ones(self.n_inputs) * 0.5
            log_sigmas[r] = np.log(std)

        self.centers.assign(centers)
        self.log_sigmas.assign(log_sigmas.astype(np.float32))
        print("  ANFIS initialized.")


def create_anfis(n_inputs, n_rules=30, n_classes=15):
    """Create and return an ANFIS model."""
    model = ANFISModel(n_inputs=n_inputs, n_rules=n_rules, n_classes=n_classes)
    return model


def train_anfis(model, X_train, y_train, X_val, y_val,
                epochs=200, batch_size=32, lr=0.01):
    """Train ANFIS model and return history."""
    # Initialize from data
    model.initialize_from_data(X_train)

    # Build model by calling it once
    _ = model(X_train[:1].astype(np.float32))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=20,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=8,
            min_lr=1e-6, verbose=1,
        ),
    ]

    print("  Training ANFIS...")
    history = model.fit(
        X_train.astype(np.float32), y_train,
        validation_data=(X_val.astype(np.float32), y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    return history
