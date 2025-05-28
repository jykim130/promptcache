# from gptcache import Cache
# from gptcache.manager import manager_factory
# from gptcache.processor.pre import get_prompt
# from gptcache.similarity_evaluation import ExactMatchEvaluation
# from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation
# from crslab.system.utils.cosine_eval import CosineDistanceEvaluation
# import numpy as np
import numpy as np
from gptcache import Cache
from gptcache.manager.factory import manager_factory
from gptcache.processor.pre import get_prompt
from crslab.system.utils.cosine_eval import CosineDistanceEvaluation
from gptcache.embedding import Onnx

SQL_PATH   = "/home/jykim/kgsf/CRSLab/sqlite.db"
FAISS_PATH = "/home/jykim/kgsf/CRSLab/faiss.index"
embedder = Onnx()
_tokenizer = embedder.tokenizer  
def norm_embed(texts):
    """
    texts: str or List[str]
    반환: (N, D) numpy array, 각 벡터가 L2 정규화된 상태
    """
    def embed_one(text: str):
        toks = _tokenizer(
            text,
            max_length=512,
            truncation=True,
            padding="max_length",
            return_tensors="np",
        )
        ort_inputs = {
            "input_ids": toks["input_ids"],
            "attention_mask": toks["attention_mask"],
            "token_type_ids": toks["token_type_ids"],
        }
        ort_outs = embedder.ort_session.run(None, ort_inputs)
        vec = ort_outs[0][0]
        return vec

    if isinstance(texts, str):
        vec = embed_one(texts)
        vecs = vec[None, :]  # (1, D)
    else:
        vecs = np.vstack([embed_one(t) for t in texts])

    # L2 정규화
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs / norms
def build_exact_cache(sql_path: str = SQL_PATH):

    dm = manager_factory(
        "sqlite,faiss",                     
        scalar_params={"sql_url": sql_path},
        vector_params={"dimension": 1,       
                       "db_path": FAISS_PATH}
    )

    cache = Cache()
    cache.init(
        pre_embedding_func=get_prompt,
        data_manager=dm,
        similarity_evaluation=ExactMatchEvaluation()
    )
    return cache
def build_semantic_cache(sql_path=SQL_PATH,          
                         faiss_path=FAISS_PATH,
                         threshold: float = 0.6):
    """
    scalar = SQLite  ── 질의·응답 메타 정보
    vector = Faiss    ── 임베딩 벡터
    """
    embedder = Onnx()                             
    cache = Cache()
    dim = len(embedder.to_embeddings("hi"))
    dm = manager_factory(
        "sqlite,faiss",
        scalar_params={"sql_url": f"sqlite:///{sql_path}"},
        vector_params={"dimension": dim, "db_path": faiss_path}
    )
    cache.init(
        embedding_func=norm_embed,
        data_manager=dm,
        similarity_evaluation=CosineDistanceEvaluation(1.0 - threshold)
    )
    cache.similarity_threshold = threshold
    cache.distance_threshold   = 1.0 - threshold
    return cache



# ONNX 임베더 + L2 정규화
# _embedder = Onnx()
# def _norm_embed(texts):
#     if isinstance(texts, str):
#         vec = _embedder.to_embeddings(texts)
#         vecs = np.array(vec, dtype=float)[None, :]
#     else:
#         vecs = np.array(_embedder.to_embeddings(texts), dtype=float)
#     norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
#     return vecs / norms

# def build_redis_semantic_cache(
#     redis_url: str = "redis://localhost:6379",
#     cosine_threshold: float = 0.75
# ):
#     # 1) 벡터 차원 결정
#     dim = len(_embedder.to_embeddings("hi"))

#     # 2) index_name 제거한 파라미터 준비
#     scalar_params = {"url": redis_url}
#     vector_params = {"url": redis_url, "dimension": dim}

#     # 3) 캐시 매니저 생성
#     dm = manager_factory(
#         "redis,redis",
#         scalar_params=scalar_params,
#         vector_params=vector_params
#     )

#     # 4) Cache 초기화
#     cache = Cache()
#     cache.init(
#         pre_embedding_func=get_prompt,
#         embedding_func=_norm_embed,
#         data_manager=dm,
#         similarity_evaluation=CosineDistanceEvaluation(1.0 - cosine_threshold)
#     )
#     return cache