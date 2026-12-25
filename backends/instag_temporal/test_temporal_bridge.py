import unittest
import torch
from torch import nn

from temporal_bridge import (
    TemporalAudioAdapter, PaperTemporalPoolingAdapter, audio_adapter_hook, masked_temporal_delta,
    delayed_temporal_weight, linear_warmup_cosine,
)


class TemporalBridgeTests(unittest.TestCase):
    def test_identity_and_optimizer_updates(self):
        torch.manual_seed(1)
        tokens = torch.randn(2, 8, 32)
        adapter = TemporalAudioAdapter(32, heads=4)
        before = adapter(tokens)
        self.assertTrue(torch.equal(tokens, before))
        opt = torch.optim.AdamW(adapter.parameters(), lr=.01)
        loss = (before - torch.zeros_like(before)).square().mean()
        loss.backward()
        grad = adapter.attention.out_proj.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.)
        opt.step()
        opt.zero_grad(set_to_none=True)
        after = adapter(tokens)
        self.assertFalse(torch.equal(tokens, after))
        after.square().mean().backward()
        self.assertGreater(float(adapter.attention.in_proj_weight.grad.abs().sum()), 0.)

    def test_hook_preserves_base_state(self):
        torch.manual_seed(3)
        tokens = torch.randn(1, 8, 32)
        pool = nn.Sequential(nn.Linear(32, 32))
        before = pool(tokens)
        original_keys = tuple(pool.state_dict())
        adapter = TemporalAudioAdapter(32, heads=4)
        with audio_adapter_hook(pool, adapter):
            self.assertTrue(torch.equal(pool(tokens), before))
            self.assertEqual(tuple(pool.state_dict()), original_keys)
            with torch.no_grad():
                adapter.attention.out_proj.bias.fill_(.25)
            self.assertFalse(torch.equal(pool(tokens), before))
        self.assertTrue(torch.equal(pool(tokens), before))

    def test_adjacent_delta_matches_motion_not_static(self):
        prev = torch.zeros(3, 2, 2, requires_grad=True)
        target_prev = torch.zeros_like(prev)
        target = torch.ones_like(prev)
        same_motion = target.clone().requires_grad_(True)
        static = torch.zeros_like(prev).requires_grad_(True)
        mask = torch.ones(2, 2, dtype=torch.bool)
        self.assertEqual(float(masked_temporal_delta(same_motion,prev,target,target_prev,mask)),0.)
        self.assertEqual(float(masked_temporal_delta(static,prev,target,target_prev,mask)),1.)
        loss = masked_temporal_delta(static, prev, target, target_prev, mask)
        loss.backward()
        self.assertIsNone(prev.grad)
        self.assertGreater(float(static.grad.abs().sum()), 0.)

    def test_intersection_and_empty(self):
        a=torch.ones(3,2,2,requires_grad=True)
        b=torch.zeros_like(a)
        m=torch.tensor([[True,False],[False,False]])
        mm=torch.tensor([[False,True],[False,False]])
        self.assertEqual(float(masked_temporal_delta(a,b,b,b,m,mm)),0.)
        masked_temporal_delta(a,b,b,b,m,mm).backward()
        self.assertEqual(float(a.grad.abs().sum()),0.)
        self.assertEqual(float(masked_temporal_delta(a,b,b,b,m,m)),1.)

    def test_half_full_frame(self):
        a=torch.ones(3,512,512,dtype=torch.float16)
        b=torch.zeros_like(a)
        mask=torch.ones(512,512,dtype=torch.bool)
        value=masked_temporal_delta(a,b,b,b,mask)
        self.assertTrue(torch.isfinite(value).item())
        self.assertEqual(float(value),1.)

    def test_batch_and_stopgrad_flag(self):
        a=torch.ones(2,3,3,3,requires_grad=True)
        b=torch.zeros(2,3,3,3,requires_grad=True)
        m=torch.ones(2,3,3,dtype=torch.bool)
        z=torch.zeros_like(a)
        loss=masked_temporal_delta(a,b,z,z,m,stop_gradient=False)
        self.assertEqual(float(loss),1.)
        loss.backward()
        self.assertGreater(float(b.grad.abs().sum()),0.)

    def test_checkpoint_sidecar_and_rng(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from temporal_bridge_runtime import create_adapter_pair, load_adapter_pair, save_adapter_pair, remove_adapter_pair
        class Pool(nn.Module):
            def __init__(self):
                super().__init__()
                self.dim_aud=32
                self.seq_len=8
                self.proj=nn.Linear(32,32)
            def forward(self,x):
                return self.proj(x).mean(1)
        class Motion(nn.Module):
            def __init__(self):
                super().__init__()
                self.audio_att_net=Pool()
        face,mouth=Motion(),Motion()
        tokens=torch.randn(1,8,32)
        before=face.audio_att_net(tokens)
        state=torch.random.get_rng_state().clone()
        pair,opt=create_adapter_pair(face,mouth,.01,seed=5)
        self.assertTrue(torch.equal(torch.random.get_rng_state(),state))
        self.assertTrue(torch.equal(face.audio_att_net(tokens),before))
        self.assertFalse(any("attention" in k for k in face.state_dict()))
        face.audio_att_net(tokens).square().mean().backward()
        opt.step()
        after=face.audio_att_net(tokens)
        self.assertFalse(torch.equal(before,after))
        with TemporaryDirectory() as tmp:
            ckpt=Path(tmp)/"native.pth";sidecar=Path(tmp)/"adapter.pth"
            ckpt.write_bytes(b"original-fuse-checkpoint")
            save_adapter_pair(pair,str(ckpt),str(sidecar),1)
            remove_adapter_pair(pair)
            self.assertTrue(torch.equal(face.audio_att_net(tokens),before))
            loaded=load_adapter_pair(face,mouth,str(ckpt),str(sidecar))
            self.assertTrue(torch.equal(face.audio_att_net(tokens),after))
            remove_adapter_pair(loaded)
            ckpt.write_bytes(b"wrong-checkpoint")
            with self.assertRaises(RuntimeError):
                load_adapter_pair(face,mouth,str(ckpt),str(sidecar))

    def test_paper_query_pool_identity_and_learning(self):
        tokens=torch.randn(1,8,32)
        adapter=PaperTemporalPoolingAdapter(32)
        zero=adapter(tokens)
        self.assertTrue(torch.equal(zero,torch.zeros_like(zero)))
        opt=torch.optim.AdamW(adapter.parameters(),lr=.01)
        target=torch.ones_like(zero)
        (zero-target).square().mean().backward()
        self.assertGreater(float(adapter.output_projection.weight.grad.abs().sum()),0.)
        opt.step()
        opt.zero_grad(set_to_none=True)
        delta=adapter(tokens)
        self.assertFalse(torch.equal(delta,zero))
        (delta-target).square().mean().backward()
        self.assertGreater(float(adapter.encoder.self_attn.in_proj_weight.grad.abs().sum()),0.)
        self.assertGreater(float(adapter.query.grad.abs().sum()),0.)

    def test_paper_raw_l1_sums_channels(self):
        pred=torch.ones(3,2,2,requires_grad=True)
        prev=torch.zeros_like(pred,requires_grad=True)
        mask=torch.tensor([[True,False],[False,False]])
        zero=torch.zeros_like(pred)
        val=masked_temporal_delta(pred,prev,zero,zero,mask,gt_relative=False)
        self.assertEqual(float(val),3.)
        val.backward()
        self.assertIsNone(prev.grad)
        self.assertEqual(float(pred.grad.abs().sum()),3.)

    def test_schedule(self):
        self.assertEqual(delayed_temporal_weight(0,.01,4,2),0.)
        self.assertEqual(delayed_temporal_weight(3,.01,4,2),0.)
        self.assertEqual(delayed_temporal_weight(4,.01,4,2),.005)
        self.assertEqual(delayed_temporal_weight(5,.01,4,2),.01)
        self.assertEqual(linear_warmup_cosine(0,10,2),.5)
        self.assertEqual(linear_warmup_cosine(1,10,2),1.)
        self.assertEqual(linear_warmup_cosine(2,10,2),1.)
        self.assertAlmostEqual(linear_warmup_cosine(10,10,2,.1),.1)


if __name__=="__main__":
    unittest.main(verbosity=2)
