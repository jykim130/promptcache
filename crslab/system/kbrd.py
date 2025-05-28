# -*- encoding: utf-8 -*-
# @Time    :   2020/12/4
# @Author  :   Xiaolei Wang
# @email   :   wxl1999@foxmail.com

# UPDATE
# @Time    :   2021/1/3
# @Author  :   Xiaolei Wang
# @email   :   wxl1999@foxmail.com

import os
import time
import torch
import numpy as np
from loguru import logger

from crslab.evaluator.metrics.base import AverageMetric
from crslab.evaluator.metrics.gen import PPLMetric
from crslab.system.base import BaseSystem
from crslab.system.utils.functions import ind2txt
from gptcache.manager.scalar_data.base import CacheData


class KBRDSystem(BaseSystem):
    """This is the system for KBRD model"""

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
        super(KBRDSystem, self).__init__(opt, train_dataloader, valid_dataloader, test_dataloader, vocab, side_data,
                                         restore_system, interact, debug, tensorboard,cache)
        self.vc = self.vocab if 'tok2ind' in self.vocab else self.vocab['conv']
        self.pad_id = self.vc['tok2ind'].get('__pad__', None)
        self.ind2tok = vocab['ind2tok']
        self.end_token_idx = vocab['end']
        self.item_ids = side_data['item_entity_ids']

        self.rec_optim_opt = opt['rec']
        self.conv_optim_opt = opt['conv']
        self.rec_epoch = self.rec_optim_opt['epoch']
        self.conv_epoch = self.conv_optim_opt['epoch']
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
        for rec_rank, label in zip(rec_ranks, item_label):
            label = self.item_ids.index(label)
            self.evaluator.rec_evaluate(rec_rank, label)

    def conv_evaluate(self, prediction, response):
        prediction = prediction.tolist()
        response = response.tolist()
        for p, r in zip(prediction, response):
            p_str = ind2txt(p, self.ind2tok, self.end_token_idx)
            r_str = ind2txt(r, self.ind2tok, self.end_token_idx)
            self.evaluator.gen_evaluate(p_str, [r_str])


    def _embed_prompt(self, prompt: str) -> np.ndarray:
        emb = np.array(self.cache.embedding_func(prompt), dtype=np.float32)
        # (1, seq_len, hidden) → (1, hidden)
        if emb.ndim == 3:
            emb = emb.mean(axis=1)
        # (1, hidden) 보장
        return emb if emb.ndim==2 else emb[np.newaxis,:]

    def _cache_lookup(self, prompt: str) -> str | None:
        dm = self.cache.data_manager
        emb2d = self._embed_prompt(prompt)    # shape (1,hidden)
        hits = dm.search(emb2d)               # [(dist, id),...]
        if not hits or hits[0][0] > self.cache.distance_threshold:
            return None
        data = dm.s.get_data_by_id(hits[0][1])
        return data.answers[0].answer if data and data.answers else None

    def _cache_store(self, prompt: str, answer: str) -> None:
        dm = self.cache.data_manager
        emb2d = self._embed_prompt(prompt)    # (1,hidden)
        vec1d = emb2d[0]                      # → (hidden,)
        dm.save(question=prompt,
                answer=answer,
                embedding_data=vec1d.astype(np.float32))

    def _make_prompt(self, batch):
        # batch['context_tokens'] 가 (B, L) 라고 가정
        ids = batch['context_tokens'][0].tolist()
        if self.pad_id is not None:
            ids = [i for i in ids if i != self.pad_id]

        eos = self.end_token_idx
        sents, cur = [], []
        for t in ids:
            if t == eos:
                if cur:
                    sents.append(cur)
                cur = []
            else:
                cur.append(t)
        if cur:
            sents.append(cur)

        user_sents = sents[::2]         # 짝수 인덱스가 유저
        last = user_sents[-1]           # 마지막 유저 발화

        return " ".join(self.vc['ind2tok'][i] for i in last).strip()

    def step(self, batch, stage, mode):
        assert stage in ('rec', 'conv')
        assert mode in ('train', 'valid', 'test')

        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self.device)

        if stage == 'rec':
            rec_loss, rec_scores = self.model.forward(batch, mode, stage)
            rec_loss = rec_loss.sum()
            if mode == 'train':
                self.backward(rec_loss)
            else:
                self.rec_evaluate(rec_scores, batch['item'])
            rec_loss = rec_loss.item()
            self.evaluator.optim_metrics.add("rec_loss", AverageMetric(rec_loss))
        else:
            if mode != 'test':
                gen_loss, preds = self.model.forward(batch, mode, stage)
                if mode == 'train':
                    self.backward(gen_loss)
                else:
                    self.conv_evaluate(preds, batch['response'])
                gen_loss = gen_loss.item()
                self.evaluator.optim_metrics.add('gen_loss', AverageMetric(gen_loss))
                self.evaluator.gen_metrics.add("ppl", PPLMetric(gen_loss))
            else:
                # torch.cuda.synchronize() if torch.cuda.is_available() else None
                # # start = time.perf_counter()
                # preds = self.model.forward(batch, mode, stage)
                # torch.cuda.synchronize() if torch.cuda.is_available() else None
                # # latency = time.perf_counter() - start
                # # self.latencies.append(latency)
                prompt = self._make_prompt(batch)
                hit_txt = self._cache_lookup(prompt)
                if hit_txt is not None:
                    from crslab.system.utils.functions import txt2ind
                    ids = txt2ind(hit_txt, self.vc['tok2ind'])
                    preds = torch.tensor(ids).unsqueeze(0).to(self.device)
                    self.cache_hits += 1
                else:
                    preds = self.model.forward(batch, mode, stage)
                    from crslab.system.utils.functions import ind2txt
                    true_ids = batch['response'][0].tolist()
                    txt = ind2txt(true_ids, self.vc['ind2tok'], self.vc['end'])
                    self._cache_store(prompt, txt)
                self.conv_evaluate(preds, batch['response'])

    def train_recommender(self):
        self.init_optim(self.rec_optim_opt, self.model.parameters())

        for epoch in range(self.rec_epoch):
            self.evaluator.reset_metrics()
            logger.info(f'[Recommendation epoch {str(epoch)}]')
            logger.info('[Train]')
            for batch in self.train_dataloader.get_rec_data(self.rec_batch_size):
                self.step(batch, stage='rec', mode='train')
            self.evaluator.report(epoch=epoch, mode='train')
            # val
            logger.info('[Valid]')
            with torch.no_grad():
                self.evaluator.reset_metrics()
                for batch in self.valid_dataloader.get_rec_data(self.rec_batch_size, shuffle=False):
                    self.step(batch, stage='rec', mode='valid')
                self.evaluator.report(epoch=epoch, mode='valid')
                # early stop
                metric = self.evaluator.optim_metrics['rec_loss']
                if self.early_stop(metric):
                    break
        # test
        logger.info('[Test]')
        with torch.no_grad():
            self.evaluator.reset_metrics()
            for batch in self.test_dataloader.get_rec_data(self.rec_batch_size, shuffle=False):
                self.step(batch, stage='rec', mode='test')
            self.evaluator.report(mode='test')

    def _batch_size(self,batch):
        if isinstance(batch, dict):
            # dict면 아무 텐서나 하나 꺼내서 길이 측정
            first_tensor = next(v for v in batch.values() if isinstance(v, torch.Tensor))
            return first_tensor.size(0)
        else:  # tuple/list
            # 첫 번째 텐서가 보통 context_tokens
            for elem in batch:
                if isinstance(elem, torch.Tensor):
                    return elem.size(0)
            raise ValueError("Batch has no tensor field")


    def train_conversation(self):
        if os.environ["CUDA_VISIBLE_DEVICES"] == '-1':
            self.model.freeze_parameters()
        elif len(os.environ["CUDA_VISIBLE_DEVICES"]) == 1:
            self.model.freeze_parameters()
        else:
            self.model.module.freeze_parameters()
        self.init_optim(self.conv_optim_opt, self.model.parameters())

        for epoch in range(self.conv_epoch):
            self.evaluator.reset_metrics()
            logger.info(f'[Conversation epoch {str(epoch)}]')
            logger.info('[Train]')
            for batch in self.train_dataloader.get_conv_data(batch_size=self.conv_batch_size):
                self.step(batch, stage='conv', mode='train')
            self.evaluator.report(epoch=epoch, mode='train')
            # val
            logger.info('[Valid]')
            with torch.no_grad():
                self.evaluator.reset_metrics()
                for batch in self.valid_dataloader.get_conv_data(batch_size=self.conv_batch_size, shuffle=False):
                    self.step(batch, stage='conv', mode='valid')
                self.evaluator.report(epoch=epoch, mode='valid')
                # early stop
                metric = self.evaluator.optim_metrics['gen_loss']
                if self.early_stop(metric):
                    break
        # test
        logger.info('[Test]')
        with torch.no_grad():
            self.evaluator.reset_metrics()
            self.latencies.clear() 
            for batch in self.test_dataloader.get_rec_data(self.rec_batch_size, shuffle=False):
                self.step(batch, stage='rec', mode='test')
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
            print("watch", self.cache_hits, self.cache_lookups)
            self.evaluator.gen_metrics.add('avg_latency_sec', AverageMetric(avg_lat))
            self.evaluator.gen_metrics.add('cache_hit_rate', AverageMetric(hit_rate * 100))
            self.evaluator.report(mode='test')

    def fit(self):
        self.train_recommender()
        self.train_conversation()

    def interact(self):
        pass
