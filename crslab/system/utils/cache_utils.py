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
        vecs = vec[None, :]  
    else:
        vecs = np.vstack([embed_one(t) for t in texts])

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



