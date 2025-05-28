import numpy as np
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation
from gptcache.embedding import Onnx



class CosineDistanceEvaluation(SearchDistanceEvaluation):
    def distance(self, x, y):
        x = np.array(x, dtype=float)
        y = np.array(y, dtype=float)
        cos_sim = np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)
        return float(1.0 - cos_sim)