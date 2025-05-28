import numpy as np
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation
from gptcache.embedding import Onnx



class CosineDistanceEvaluation(SearchDistanceEvaluation):
    """  
    distance = 1 - cos(a,b)
    HIT if distance <= self.score_threshold  
    """
    def distance(self, x, y):
        # x, y는 1-D list or np.ndarray
        x = np.array(x, dtype=float)
        y = np.array(y, dtype=float)
        # 코사인 유사도
        cos_sim = np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)
        return float(1.0 - cos_sim)