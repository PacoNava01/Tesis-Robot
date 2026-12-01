"""
Clasificador SVM de objetos.
"""

import joblib


class SVMClassifier:

    def __init__(
        self,
        model_path,
        scaler_path
    ):
        self.model = None
        self.scaler = None

    def load(self):
        pass

    def predict(
        self,
        features
    ):
        pass