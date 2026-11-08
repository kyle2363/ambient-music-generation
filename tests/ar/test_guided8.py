from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.ar.config import ModelConfig, TrainConfig
from src.ar.data import CodeStore
from src.ar_guided.train import load as load_two
from src.ar_guided8.train import Bank, load, train
from tests.ar.test_guided import make_bank


def test_eight_bank_reuses_original_guides_and_rejects_two_book_view(tmp_path):
    view, directory=make_bank(tmp_path)
    source=CodeStore(tmp_path/'source.json')
    bank=Bank(directory,source)
    assert bank.batch(bank.train_rows[:2],'cpu').shape==(2,32,14)
    with pytest.raises(ValueError,match='exact original DAC8'):
        Bank(directory,view)


def test_eight_trainer_exact_resume_and_separate_checkpoint_type(tmp_path):
    _,directory=make_bank(tmp_path)
    source=CodeStore(tmp_path/'source.json')
    cfg=TrainConfig(model=ModelConfig(n_codebooks=8,d_model=16,n_layers=1,n_heads=2,n_kv_heads=1,
        ff_hidden=32,max_seq_len=608,dropout=.1),manifest=str(source.path),out_dir=str(tmp_path/'full'),
        seconds=8,prompt_seconds=2,batch_size=1,grad_accum=2,max_steps=2,warmup_steps=0,
        eval_every=2,save_every=1,eval_windows=1,bf16=False,sample_every=0)
    train(cfg,directory,stop_after=2)
    split=replace(cfg,out_dir=str(tmp_path/'split'))
    train(split,directory,stop_after=1)
    train(split,directory,resume=Path(split.out_dir)/'last.pt',stop_after=1)
    bank=Bank(directory,source)
    _,a=load(Path(cfg.out_dir)/'last.pt',bank=bank,store=source)
    _,b=load(Path(split.out_dir)/'last.pt',bank=bank,store=source)
    assert a['step']==b['step']==2 and a['microstep']==b['microstep']==4
    assert a['valid_tokens']==b['valid_tokens']==4*600*8
    for key in a['model']:
        assert torch.equal(a['model'][key],b['model'][key]),key
    with pytest.raises(ValueError):load_two(Path(cfg.out_dir)/'last.pt')
