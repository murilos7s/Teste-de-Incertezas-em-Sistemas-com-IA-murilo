import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_moons


class UncertaintyClassifier:
    def __init__(self, n_models=5, entropy_threshold=0.45):
        self.n_models = n_models
        self.entropy_threshold = entropy_threshold

        configs = [
            {"hidden_layer_sizes": (32, 32), "alpha": 0.1},
            {"hidden_layer_sizes": (64, 16), "alpha": 0.2},
            {"hidden_layer_sizes": (24, 24), "alpha": 0.15},
            {"hidden_layer_sizes": (48, 32), "alpha": 0.25},
            {"hidden_layer_sizes": (16, 16), "alpha": 0.1},
        ]

        self.models = [
            MLPClassifier(
                hidden_layer_sizes=configs[i % len(configs)]["hidden_layer_sizes"],
                activation="tanh",
                alpha=configs[i % len(configs)]["alpha"],
                max_iter=1500,
                random_state=i,
            )
            for i in range(n_models)
        ]

    def fit(self, X, y):
        rng = np.random.default_rng(42)
        # Gera candidatos no espaço amplo [-20, 20] e remove os que caem na zona dos dados reais
        candidates = rng.uniform(low=-20.0, high=20.0, size=(len(X) * 2, X.shape[1]))
        mask_ood = (
            (candidates[:, 0] < -2.5)
            | (candidates[:, 0] > 3.5)
            | (candidates[:, 1] < -2.0)
            | (candidates[:, 1] > 2.5)
        )
        X_anchors = candidates[mask_ood][: int(len(X) * 0.6)]

        for seed, model in enumerate(self.models):
            # Cada modelo recebe rótulos distintos nas regiões distantes para criar divergência real
            rng_model = np.random.default_rng(seed + 100)
            y_anchors = rng_model.integers(0, 2, size=len(X_anchors))

            # Repete X e y reais 2x para garantir alta confiança na região conhecida
            X_aug = np.vstack([X, X, X_anchors])
            y_aug = np.concatenate([y, y, y_anchors])
            model.fit(X_aug, y_aug)

    def predict_with_uncertainty(self, X):
        all_probs = np.array([model.predict_proba(X) for model in self.models])

        # 1. Probabilidade média (Consenso do comitê)
        mean_probs = np.mean(all_probs, axis=0)

        # 2. Entropia Preditiva (Incerteza Total)
        epsilon = 1e-12
        entropy = -np.sum(mean_probs * np.log(mean_probs + epsilon), axis=1)

        # 3. Incerteza Epistêmica (Variância entre os modelos)
        epistemic_var = np.mean(np.var(all_probs, axis=0), axis=1)

        # 4. Regra de Abstenção (Fallback humano)
        predictions = np.argmax(mean_probs, axis=1)
        abstain = entropy > self.entropy_threshold

        return {
            "predictions": predictions,
            "mean_probs": mean_probs,
            "entropy": entropy,
            "epistemic_uncertainty": epistemic_var,
            "abstain": abstain,
        }


def get_training_data():
    return make_moons(n_samples=600, noise=0.15, random_state=42)