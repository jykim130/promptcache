# @Time   : 2020/11/22
# @Author : Kun Zhou
# @Email  : francis_kun_zhou@163.com

# UPDATE:
# @Time   : 2020/11/24, 2021/1/3
# @Author : Kun Zhou, Xiaolei Wang
# @Email  : francis_kun_zhou@163.com, wxl1999@foxmail.com

import os
import time
import torch
from loguru import logger

from crslab.evaluator.metrics.base import AverageMetric
from crslab.evaluator.metrics.gen import PPLMetric
from crslab.system.base import BaseSystem
from crslab.system.utils.functions import ind2txt
from gptcache.manager.scalar_data.base import CacheData


class KGSFSystem(BaseSystem):
    """This is the system for KGSF model"""

    def __init__(self, opt, train_dataloader, valid_dataloader, test_dataloader, vocab, side_data, restore_system=False,
                 interact=False, debug=False, tensorboard=False, cache=None):
        """

        Args:
            opt (dict): Indicating the hyper parameters.
            train_dataloader (BaseDataLoader): Indicating the train dataloader of corresponding dataset.
            valid_dataloader (BaseDataLoader): Indicating the valid dataloader of corresponding dataset.
            test_dataloader (BaseDataLoader): Indicating the test dataloader of corresponding dataset.
            vocab (dict): Indicating the vocabulary.
            side_data (dict): Indicating the side data.
            restore_system (bool, optional): Indicating if we store system after training. Defaults to False.
            interact (bool, optional): Indicating if we interact with system. Defaults to False.
            debug (bool, optional): Indicating if we train in debug mode. Defaults to False.
            tensorboard (bool, optional) Indicating if we monitor the training performance in tensorboard. Defaults to False. 

        """
        super(KGSFSystem, self).__init__(opt, train_dataloader, valid_dataloader, test_dataloader, vocab, side_data,
                                         restore_system, interact, debug, tensorboard,cache)
        self.vc = self.vocab if 'tok2ind' in self.vocab else self.vocab['conv']
        self.pad_id = self.vc['tok2ind'].get('__pad__', None)
        self.ind2tok = vocab['ind2tok']
        self.end_token_idx = vocab['end']
        self.item_ids = side_data['item_entity_ids']

        self.pretrain_optim_opt = self.opt['pretrain']
        self.rec_optim_opt = self.opt['rec']
        self.conv_optim_opt = self.opt['conv']
        self.pretrain_epoch = self.pretrain_optim_opt['epoch']
        self.rec_epoch = self.rec_optim_opt['epoch']
        self.conv_epoch = self.conv_optim_opt['epoch']
        self.pretrain_batch_size = self.pretrain_optim_opt['batch_size']
        self.rec_batch_size = self.rec_optim_opt['batch_size']
        self.conv_batch_size = self.conv_optim_opt['batch_size']

    def txt2ind(text, tok2ind, unk_token='<unk>'):
        return [tok2ind.get(tok, tok2ind[unk_token]) for tok in text.split()]

    def rec_evaluate(self, rec_predict, item_label):
        rec_predict = rec_predict.cpu()
        rec_predict = rec_predict[:, self.item_ids]
        _, rec_ranks = torch.topk(rec_predict, 50, dim=-1)
        rec_ranks = rec_ranks.tolist()
        item_label = item_label.tolist()
        for rec_rank, item in zip(rec_ranks, item_label):
            item = self.item_ids.index(item)
            self.evaluator.rec_evaluate(rec_rank, item)

    def conv_evaluate(self, prediction, response):
        prediction = prediction.tolist()
        response = response.tolist()
        for p, r in zip(prediction, response):
            p_str = ind2txt(p, self.ind2tok, self.end_token_idx)
            r_str = ind2txt(r, self.ind2tok, self.end_token_idx)
            self.evaluator.gen_evaluate(p_str, [r_str])

    

    def _cache_lookup(self, prompt: str) -> str | None:
        """prompt에 대응하는 캐시된 answer를 반환하거나, 없으면 None."""
        if not self.cache:
            return None
        dm = self.cache.data_manager

        # 1) 임베딩 계산 및 (1, D) 형태 보장
        emb = self.cache.embedding_func(prompt)
        if emb.ndim == 1:
            emb = emb[None, :]
        emb = emb.astype("float32")

        # 2) 벡터 검색
        hits = dm.search(emb)
        if not hits:
            return None

        dist, best_id = hits[0]
        # print(f"[CACHE] prompt='{prompt[:30]}...', dist={dist:.4f}, threshold={self.cache.distance_threshold:.4f}")
        if dist > self.cache.distance_threshold:
            return None
        # 3) 첫 번째 히트의 ID로 스칼라 데이터 가져오기
        # _, best_id = hits[0]
        # cache_data: CacheData = dm.s.get_data_by_id(best_id)
        cache_data = dm.s.get_data_by_id(best_id)
        # 4) answers 리스트에서 첫 답변 반환
        if cache_data is None or not cache_data.answers:
            return None
        return cache_data.answers[0].answer



    def _cache_store(self, prompt: str, answer: str) -> None:
        """prompt–answer 쌍과 임베딩을 캐시에 저장."""
        if not self.cache:
            return
        dm = self.cache.data_manager

        # 1) 임베딩 계산
        emb = self.cache.embedding_func(prompt)
        # 2) (1, D) → (D,) 로 변환
        if emb.ndim == 2 and emb.shape[0] == 1:
            emb_to_save = emb[0]
        else:
            emb_to_save = emb
        emb_to_save = emb_to_save.astype("float32")

        # 3) 저장
        dm.save(
            question=prompt,
            answer=answer,
            embedding_data=emb_to_save
        )


    def step(self, batch, stage, mode):
        batch = [ele.to(self.device) for ele in batch]
        if stage == 'pretrain':
            info_loss = self.model.forward(batch, stage, mode)
            if info_loss is not None:
                self.backward(info_loss.sum())
                info_loss = info_loss.sum().item()
                self.evaluator.optim_metrics.add("info_loss", AverageMetric(info_loss))
        elif stage == 'rec':
            rec_loss, info_loss, rec_predict = self.model.forward(batch, stage, mode)
            if info_loss:
                loss = rec_loss + 0.025 * info_loss
            else:
                loss = rec_loss
            if mode == "train":
                self.backward(loss.sum())
            else:
                self.rec_evaluate(rec_predict, batch[-1])
            rec_loss = rec_loss.sum().item()
            self.evaluator.optim_metrics.add("rec_loss", AverageMetric(rec_loss))
            if info_loss:
                info_loss = info_loss.sum().item()
                self.evaluator.optim_metrics.add("info_loss", AverageMetric(info_loss))
        elif stage == "conv":
            if mode != "test":
                gen_loss, pred = self.model.forward(batch, stage, mode)
                if mode == 'train':
                    self.backward(gen_loss.sum())
                else:
                    self.conv_evaluate(pred, batch[-1])
                gen_loss = gen_loss.sum().item()
                self.evaluator.optim_metrics.add("gen_loss", AverageMetric(gen_loss))
                self.evaluator.gen_metrics.add("ppl", PPLMetric(gen_loss))
            else:
                dm = self.cache.data_manager
                # print("DEBUG scalar rows:", len(dm.s.get_ids(deleted=False)))
                if not hasattr(self, "_dbg"):
                    self._dbg = {"lookups": 0, "hits": 0}
                self._dbg["lookups"] += 1
                prompt = self._make_prompt(batch)
                self.cache_lookups += 1

                # emb = self.cache.embedding_func(prompt).reshape(1,-1).astype("float32")
                # Dsq, I = dm.v._index.search(emb, 1)
                # sim = float(1.0 - Dsq[0, 0])             
                # best_id = int(I[0,0])
                # dist_sq = float(Dsq[0,0])
                # dist = dist_sq**0.5
                # print(f"[DIST#{self._dbg['lookups']}] best_id={best_id}, "
                #             f"dist_sq={dist_sq:.4f}, dist={dist:.4f}")
                
                hit_txt = self._cache_lookup(prompt)
                if hit_txt is not None:
                    self._dbg["hits"] += 1
                    # 캐시 HIT → 텍스트를 다시 토큰 ID로
                    self.cache_hits += 1
                    from crslab.system.utils.functions import txt2ind
                    pred = txt2ind(hit_txt, self.vc['tok2ind'])  # (1,D) list[int]
                    pred = torch.tensor(pred).unsqueeze(0).to(self.device)
                else:
                    pred = self.model.converse(batch, mode)
                    # 캐시 MISS → 디코딩해서 저장
                    from crslab.system.utils.functions import ind2txt
                    true_ids = batch[-1][0].tolist()  # (1, T)
                    txt = ind2txt(true_ids, self.vc['ind2tok'], self.vc['end'])
                    self._cache_store(prompt, txt)
                self.conv_evaluate(pred, batch[-1])
        else:
            raise

    def _make_prompt(self, batch):
        # 1) batch[0][0]에 담긴 모든 context token ID 목록
        ctx_ids = batch[0][0].tolist()
        if self.pad_id is not None:
            ctx_ids = [i for i in ctx_ids if i != self.pad_id]

        # 2) <eos> 토큰 기준 문장(발화) 단위로 분리
        eos_id = self.vc['tok2ind'].get('__eos__')
        sents, sent = [], []
        for tid in ctx_ids:
            if tid == eos_id:
                if sent:
                    sents.append(sent)
                    sent = []
            else:
                sent.append(tid)
        if sent: sents.append(sent)


        user_sents = sents[::2]

        user_sents = user_sents[-1:]

        # 5) 토큰 → 문자열
        toks = [ self.vc['ind2tok'][tid]
                 for sent in user_sents
                 for tid in sent ]
        return " ".join(toks).strip()


    def pretrain(self):
        self.init_optim(self.pretrain_optim_opt, self.model.parameters())

        for epoch in range(self.pretrain_epoch):
            self.evaluator.reset_metrics()
            logger.info(f'[Pretrain epoch {str(epoch)}]')
            for batch in self.train_dataloader.get_pretrain_data(self.pretrain_batch_size, shuffle=False):
                self.step(batch, stage="pretrain", mode='train')
            self.evaluator.report()

    def train_recommender(self):
        self.init_optim(self.rec_optim_opt, self.model.parameters())

        for epoch in range(self.rec_epoch):
            self.evaluator.reset_metrics()
            logger.info(f'[Recommendation epoch {str(epoch)}]')
            logger.info('[Train]')
            for batch in self.train_dataloader.get_rec_data(self.rec_batch_size, shuffle=False):
                self.step(batch, stage='rec', mode='train')
            self.evaluator.report(epoch=epoch, mode='train')
            # val
            logger.info('[Valid]')
            with torch.no_grad():
                self.evaluator.reset_metrics()
                for batch in self.valid_dataloader.get_rec_data(self.rec_batch_size, shuffle=False):
                    self.step(batch, stage='rec', mode='val')
                self.evaluator.report(epoch=epoch, mode='val')
                # early stop
                metric = self.evaluator.rec_metrics['hit@1'] + self.evaluator.rec_metrics['hit@50']
                if self.early_stop(metric):
                    break
        # test
        logger.info('[Test]')
        with torch.no_grad():
            self.evaluator.reset_metrics()


    def _batch_size(self,batch):
        if isinstance(batch, dict):
            first_tensor = next(v for v in batch.values() if isinstance(v, torch.Tensor))
            return first_tensor.size(0)
        else:  

            for elem in batch:
                if isinstance(elem, torch.Tensor):
                    return elem.size(0)
            raise ValueError("Batch has no tensor field")

    def train_conversation(self):
        
        model = getattr(self.model, "module", self.model)
        model.freeze_parameters()

        self.init_optim(self.conv_optim_opt, model.parameters())

        for epoch in range(self.conv_epoch):
            self.evaluator.reset_metrics()
            logger.info(f'[Conversation epoch {str(epoch)}]')
            logger.info('[Train]')
            for batch in self.train_dataloader.get_conv_data(batch_size=self.conv_batch_size, shuffle=False):
                self.step(batch, stage='conv', mode='train')
            self.evaluator.report(epoch=epoch, mode='train')
            # val
            logger.info('[Valid]')
            with torch.no_grad():
                self.evaluator.reset_metrics()
                for batch in self.valid_dataloader.get_conv_data(batch_size=self.conv_batch_size, shuffle=False):
                    self.step(batch, stage='conv', mode='val')
                self.evaluator.report(epoch=epoch, mode='val')
        # test
        logger.info('[Test]')
        logger.info(f"[Cache object] {self.cache}")
        with torch.no_grad():
            self.evaluator.reset_metrics()
            self.latencies.clear() 
            self.cache_hits = 0
            self.cache_lookups = 0
            for batch in self.test_dataloader.get_rec_data(self.rec_batch_size, shuffle=False):
                self.step(batch, stage='rec', mode='test')
            self.evaluator.report(mode='test')
            test_bs = self.conv_optim_opt.get('test_batch_size', self.conv_batch_size)
            for batch in self.test_dataloader.get_conv_data(batch_size=test_bs, shuffle=False):
                start = time.perf_counter()
                self.step(batch, stage='conv', mode='test')
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                bsz = self._batch_size(batch)
                latency = (time.perf_counter() - start) / bsz
                self.latencies.append(latency)
            avg_lat = (sum(self.latencies) / len(self.latencies)) if self.latencies else 0.0
            hit_rate = (self.cache_hits / self.cache_lookups) if self.cache_lookups else 0.0
            # print("DBG  lookups=", self._dbg["lookups"], " hits=", self._dbg["hits"])
            self.evaluator.gen_metrics.add('avg_latency_sec', AverageMetric(avg_lat))
            self.evaluator.gen_metrics.add('cache_hit_rate', AverageMetric(hit_rate * 100))
            self.evaluator.report(mode='test')

    def fit(self):
        self.pretrain()
        self.train_recommender()
        self.train_conversation()

    def interact(self):
        pass
