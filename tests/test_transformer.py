import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from multi_timescale_transformer import (
    BatchPrefetcher,
    MultiStreamTransformer,
    TokenDataset,
    evaluate_dataset,
    load_checkpoint,
    pretrain,
)
from multi_timescale_transformer.data import DataSource, prepare_data
from multi_timescale_transformer.kernels import mhc_mix_add_fused, mhc_mix_add_ref, sinkhorn_knopp_ref
from multi_timescale_transformer.modal_runner import build_modal_config, render_modal_app
from multi_timescale_transformer.train import _AsyncHubPusher
from multi_timescale_transformer.transformer import (
    TemporalGate,
    chunked_cross_entropy,
    parallel_scan,
    sinkhorn_knopp,
)


class TestMultiStreamTransformer(unittest.TestCase):
    def test_sinkhorn_knopp_doubly_stochastic(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(2, 8, 4, 4)
        M = sinkhorn_knopp(logits, n_iters=20)
        self.assertTrue((M > 0).all())
        torch.testing.assert_close(M.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(M.sum(dim=-2), torch.ones(2, 8, 4), atol=1e-4, rtol=1e-4)

    def test_parallel_scan_matches_sequential_recurrence(self) -> None:
        torch.manual_seed(0)
        # Test both <= chunk_size (64) and > chunk_size (including non-multiples and exact zeros in `a`)
        for seq_len in (1, 2, 5, 16, 64, 100, 145):
            a = torch.rand(2, seq_len, 4, 1, requires_grad=True)
            b = torch.randn(2, seq_len, 4, 16, requires_grad=True)
            # Inject exact zeros in `a` to verify segsum handles log(0) = -inf with zero NaNs
            a_zero = a.clone()
            if seq_len > 3:
                with torch.no_grad():
                    a_zero[:, 0] = 0.0
                    a_zero[:, seq_len // 2] = 0.0
            a_in = a_zero.detach().requires_grad_(True)
            b_in = b.detach().requires_grad_(True)

            fast = parallel_scan(a_in, b_in)

            a_ref = a_zero.detach().requires_grad_(True)
            b_ref = b.detach().requires_grad_(True)
            states = []
            h = torch.zeros(2, 4, 16)
            for t in range(seq_len):
                h = a_ref[:, t] * h + b_ref[:, t]
                states.append(h)
            ref = torch.stack(states, dim=1)

            torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-5)

            # Verify custom backward matches sequential autograd exactly
            grad_out = torch.randn_like(fast)
            fast.backward(grad_out)
            ref.backward(grad_out)
            assert a_in.grad is not None and a_ref.grad is not None
            assert b_in.grad is not None and b_ref.grad is not None
            torch.testing.assert_close(a_in.grad, a_ref.grad, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(b_in.grad, b_ref.grad, atol=1e-4, rtol=1e-4)

    def test_temporal_gate_parallel_equals_step_by_step(self) -> None:
        torch.manual_seed(1)
        gate = TemporalGate(d_model=16, n_streams=4)
        X = torch.randn(2, 13, 4, 16, requires_grad=True)

        S_parallel, g_parallel = gate(X)

        state: torch.Tensor | None = None
        S_steps, g_steps = [], []
        for t in range(X.size(1)):
            s_t, g_t = gate(X[:, t : t + 1], prev_state=state)
            state = s_t[:, 0]
            S_steps.append(s_t)
            g_steps.append(g_t)
        S_seq = torch.cat(S_steps, dim=1)
        g_seq = torch.cat(g_steps, dim=1)

        torch.testing.assert_close(S_parallel, S_seq, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_parallel, g_seq, atol=1e-6, rtol=1e-6)

        S_parallel.sum().backward()
        self.assertIsNotNone(X.grad)
        self.assertIsNotNone(gate.W_gate.grad)
        assert gate.b_gate.grad is not None
        self.assertTrue(gate.b_gate.grad.abs().sum().item() > 0)

    def test_causality(self) -> None:
        torch.manual_seed(2)
        model = MultiStreamTransformer(
            d_model=32,
            n_heads=4,
            d_ff=64,
            n_layers=3,
            vocab_size=50,
            max_seq_len=16,
            n_streams=4,
        )
        model.eval()
        tokens = torch.randint(0, 50, (2, 12))
        logits_orig = model(tokens)

        tokens_mut = tokens.clone()
        tokens_mut[:, 7:] = (tokens_mut[:, 7:] + 1) % 50
        logits_mut = model(tokens_mut)

        torch.testing.assert_close(logits_orig[:, :7], logits_mut[:, :7], atol=1e-5, rtol=1e-5)

    def test_gradient_checkpointing_matches_eager(self) -> None:
        torch.manual_seed(0)
        tokens = torch.randint(0, 100, (2, 12))
        eager = MultiStreamTransformer(
            d_model=32, n_heads=4, d_ff=64, n_layers=2, vocab_size=100, max_seq_len=16, gradient_checkpointing=False
        )
        ckpt = MultiStreamTransformer(
            d_model=32, n_heads=4, d_ff=64, n_layers=2, vocab_size=100, max_seq_len=16, gradient_checkpointing=True
        )
        ckpt.load_state_dict(eager.state_dict())

        eager(tokens).sum().backward()
        ckpt(tokens).sum().backward()
        for p1, p2 in zip(eager.parameters(), ckpt.parameters(), strict=True):
            assert p1.grad is not None and p2.grad is not None
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-5)

    def test_chunked_cross_entropy_matches_exact(self) -> None:
        torch.manual_seed(7)
        hidden = torch.randn(3, 17, 32, requires_grad=True)
        weight = torch.randn(64, 32, requires_grad=True)
        targets = torch.randint(0, 64, (3, 17))

        # Test chunk_size smaller than total tokens (3*17=51, chunk=16 -> 4 uneven chunks)
        loss_chunked = chunked_cross_entropy(hidden, targets, weight, chunk_size=16)
        loss_chunked.backward()
        assert hidden.grad is not None and weight.grad is not None
        gh_chunked, gw_chunked = hidden.grad.clone(), weight.grad.clone()

        hidden_ref = hidden.detach().clone().requires_grad_(True)
        weight_ref = weight.detach().clone().requires_grad_(True)
        loss_ref = F.cross_entropy(F.linear(hidden_ref, weight_ref).flatten(0, 1), targets.flatten())
        loss_ref.backward()
        assert hidden_ref.grad is not None and weight_ref.grad is not None

        torch.testing.assert_close(loss_chunked, loss_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(gh_chunked, hidden_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(gw_chunked, weight_ref.grad, atol=1e-5, rtol=1e-5)

        # Also verify model(tokens, targets) matches F.cross_entropy(model(tokens), targets)
        model = MultiStreamTransformer(d_model=32, n_heads=4, d_ff=64, n_layers=2, vocab_size=64, max_seq_len=17)
        tokens = torch.randint(0, 64, (2, 17))
        t2 = torch.randint(0, 64, (2, 17))
        torch.testing.assert_close(
            model(tokens, t2, ce_chunk_size=10),
            F.cross_entropy(model(tokens).flatten(0, 1), t2.flatten()),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_torch_compile_graph_breaks(self) -> None:
        model = MultiStreamTransformer(
            d_model=32,
            n_heads=4,
            d_ff=64,
            n_layers=2,
            vocab_size=32,
            max_seq_len=16,
            n_streams=4,
        )
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        tokens = torch.randint(0, 32, (2, 10))
        targets = torch.randint(0, 32, (2, 10))
        loss = compiled(tokens, targets)
        loss.backward()
        self.assertEqual(loss.ndim, 0)

    def test_sequential_prefetcher_cursor_and_wrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "train.bin"
            np.arange(100, dtype=np.uint16).tofile(shard)
            with TokenDataset(shard) as ds:
                # 2x16 = 32 tokens per micro-batch; test resume offset and clean wrap around 100
                p = BatchPrefetcher(ds, batch_size=2, seq_len=16, device=torch.device("cpu"), start_offset=64)
                x0, y0 = p.next()
                self.assertEqual(x0[0, 0].item(), 64)
                self.assertEqual(y0[0, 0].item(), 65)
                self.assertEqual(x0[1, -1].item(), 95)
                self.assertEqual(y0[1, -1].item(), 96)

                # Next batch starts at 96 and wraps cleanly to 0..27
                x1, y1 = p.next()
                self.assertEqual(x1[0, 0].item(), 96)
                self.assertEqual(x1[0, 4].item(), 0)
                self.assertEqual(y1[0, 3].item(), 0)

                # Multi-GPU rank sharding produces the exact same global token stream as single-GPU grad_accum
                p_single = BatchPrefetcher(ds, batch_size=2, seq_len=8, device=torch.device("cpu"), start_offset=10)
                p_ranks = [
                    BatchPrefetcher(
                        ds, batch_size=2, seq_len=8, device=torch.device("cpu"), start_offset=10, rank=r, world_size=4
                    )
                    for r in range(4)
                ]
                for _ in range(3):
                    single_chunks = [p_single.next() for _ in range(4)]
                    rank_chunks = [pr.next() for pr in p_ranks]
                    for (sx, sy), (rx, ry) in zip(single_chunks, rank_chunks, strict=True):
                        torch.testing.assert_close(rx, sx)
                        torch.testing.assert_close(ry, sy)

    def test_pretrain_converges_and_resumes(self) -> None:
        torch.manual_seed(4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            ckpt_dir = tmp_dir / "ckpts"
            data_dir.mkdir()

            pattern = np.tile(np.arange(32, dtype=np.uint16), 200)
            pattern.tofile(data_dir / "train.bin")
            pattern[:1024].tofile(data_dir / "val.bin")

            with (
                TokenDataset(data_dir / "train.bin") as train_ds,
                TokenDataset(data_dir / "val.bin") as val_ds,
            ):
                model = MultiStreamTransformer(
                    d_model=32, n_heads=4, d_ff=64, n_layers=2, vocab_size=32, max_seq_len=16, n_streams=4
                ).to(device)
                initial_loss = evaluate_dataset(model, val_ds, batch_size=4, seq_len=16, max_batches=5)

                pretrain(
                    model,
                    train_ds,
                    val_ds,
                    seq_len=16,
                    batch_size=4,
                    grad_accum_steps=2,
                    total_steps=6,
                    optimizer="muon",
                    lr=3e-3,
                    warmup_steps=2,
                    log_every=6,
                    eval_every=6,
                    eval_batches=5,
                    save_every=6,
                    checkpoint_dir=ckpt_dir,
                    compile=False,
                )

                resumed_model, ckpt = load_checkpoint(ckpt_dir / "latest.pt", device)
                self.assertEqual(ckpt["step"], 6)
                metrics = pretrain(
                    resumed_model,
                    train_ds,
                    val_ds,
                    seq_len=16,
                    batch_size=4,
                    total_steps=10,
                    optimizer="muon",
                    lr=3e-3,
                    warmup_steps=2,
                    log_every=4,
                    eval_every=4,
                    eval_batches=5,
                    save_every=4,
                    checkpoint_dir=ckpt_dir,
                    resume_from=ckpt_dir / "latest.pt",
                    compile=False,
                )
                self.assertLess(metrics["best_val_loss"], initial_loss)

    def test_prepare_data_interleaves_unbiased_val(self) -> None:
        # Emit uniquely identifiable 4-token docs [doc_id, doc_id, doc_id, eot] so we can verify
        # exact shard lengths, zero train/val overlap, and val sampling across the full stream.
        def fake_iter(
            source: DataSource,
            _enc: object,
            *,
            seed: int = 42,
            shuffle_buffer_size: int = 10_000,
        ) -> object:
            base = 1000 if source.name == "fineweb-edu" else (2000 if source.name == "codeparrot-python" else 3000)

            def _gen() -> object:
                for i in range(1, 500):
                    yield [base + i, base + i, base + i, 50256]

            return _gen()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "shard"
            with patch("multi_timescale_transformer.data._iter_source_tokens", side_effect=fake_iter):
                prepare_data(out_dir, preset="mix", train_tokens=800, val_tokens=200, seed=7, flush_size=64)

            val_arr = np.fromfile(out_dir / "val.bin", dtype=np.uint16)
            train_arr = np.fromfile(out_dir / "train.bin", dtype=np.uint16)
            self.assertEqual(len(val_arr), 200)
            self.assertEqual(len(train_arr), 800)

            val_docs = {int(x) for x in val_arr if x != 50256}
            train_docs = {int(x) for x in train_arr if x != 50256}
            self.assertTrue(val_docs.isdisjoint(train_docs))
            fw_val = [d - 1000 for d in val_docs if 1000 < d < 2000]
            self.assertGreater(max(fw_val), 80)
            self.assertLess(min(fw_val), 60)

    def test_modal_app_template_valid_syntax(self) -> None:
        # _MODAL_APP_TEMPLATE is a string literal so ruff/ty/import cannot catch syntax errors inside it.
        cfg = build_modal_config(
            app_name="mst-mid",
            gpu="H100",
            volume_name="mst-cache",
            mount_path="/vol",
            timeout=86400,
            max_retries=5,
            cpu=None,
            memory=None,
            python_version="3.12",
            cuda_tag="cu128",
            pkg_zip=Path("/tmp/mst_pkg.zip"),
            remote_cmd=["train", "--hf-repo", "user/mst-runs"],
        )
        ast.parse(render_modal_app(cfg))

    def test_async_hub_pusher_stages_and_retries_best_on_error(self) -> None:
        calls: list[tuple[list[str], int, bytes]] = []

        def fake_push(
            stage_dir: Path, _repo: str, _run: str, filenames: list[str], *, step: int, private: bool = True
        ) -> None:
            calls.append((list(filenames), step, (stage_dir / "metrics.jsonl").read_bytes()))
            if step == 100:
                raise RuntimeError("storage quota exceeded")

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            (ckpt_dir / "latest.pt").write_bytes(b"v1")
            (ckpt_dir / "best.pt").write_bytes(b"best1")
            (ckpt_dir / "metrics.jsonl").write_bytes(b'{"step": 100}\n')

            pusher = _AsyncHubPusher(ckpt_dir, "user/mst-runs", "run_a")
            with patch("multi_timescale_transformer.train.push_run_files", side_effect=fake_push):
                pusher.submit(["latest.pt", "metrics.jsonl", "best.pt"], step=100)
                # Mutate metrics.jsonl in-place right after submit to verify staged snapshot is isolated
                (ckpt_dir / "metrics.jsonl").write_bytes(b'{"step": 100}\n{"step": 200}\n')
                pusher.submit(["latest.pt", "metrics.jsonl"], step=200)
                pusher.close(wait=True)

            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][0], ["latest.pt", "metrics.jsonl", "best.pt"])
            self.assertEqual(calls[0][2], b'{"step": 100}\n')
            # Failed step 100 upload included best.pt, so step 200 automatically retries it
            self.assertIn("best.pt", calls[1][0])
            self.assertFalse((ckpt_dir / ".hf_stage").exists())

    def test_v2_per_channel_eot_reset_and_step_equivalence(self) -> None:
        torch.manual_seed(11)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gate = TemporalGate(d_model=32, n_streams=4, gate_mode="channel", gate_rank=8, learned_init_state=True).to(
            device
        )
        with torch.no_grad():
            assert gate.s_init is not None
            gate.s_init.normal_(0.0, 0.2)

        B, T = 2, 15
        X = torch.randn(B, T, 4, 32, device=device, requires_grad=True)
        reset_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
        reset_mask[:, 0] = True
        reset_mask[0, 6] = True
        reset_mask[1, 10] = True

        S_par, g_par = gate(X, reset_mask=reset_mask)

        # Verify exact step-by-step equivalence including EOT resets and learned s_init
        state: torch.Tensor | None = None
        S_steps, g_steps = [], []
        for t in range(T):
            s_t, g_t = gate(X[:, t : t + 1], prev_state=state, reset_mask=reset_mask[:, t : t + 1])
            state = s_t[:, 0]
            S_steps.append(s_t)
            g_steps.append(g_t)
        torch.testing.assert_close(S_par, torch.cat(S_steps, dim=1), atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(g_par, torch.cat(g_steps, dim=1), atol=1e-3, rtol=1e-3)

        # Verify strict EOT isolation: mutating tokens before reset_mask[0, 6] must not affect S[0, 6:]
        X_mut = X.detach().clone()
        X_mut[0, :6] += 5.0
        S_mut, _ = gate(X_mut, reset_mask=reset_mask)
        torch.testing.assert_close(S_par[0, 6:].detach(), S_mut[0, 6:], atol=1e-3, rtol=1e-3)

        # Verify gradients flow through all v2 gate parameters including s_init
        S_par.sum().backward()
        assert X.grad is not None
        assert gate.W_gate_down.grad is not None and gate.W_gate_up.grad is not None
        assert gate.b_gate.grad is not None and gate.s_init is not None and gate.s_init.grad is not None
        self.assertGreater(gate.s_init.grad.abs().sum().item(), 0.0)

    def test_v2_model_causality_param_groups_and_compile(self) -> None:
        torch.manual_seed(12)
        model = MultiStreamTransformer(
            d_model=32,
            n_heads=4,
            d_ff=64,
            n_layers=4,
            vocab_size=32,
            max_seq_len=16,
            n_streams=4,
            recurrent_layers=(1, 2),
            gate_mode="channel",
            gate_rank=8,
            learned_init_state=True,
            eot_token_id=31,
            readout_mode="linear",
            swa_window=4,
            swa_full_every=2,
        )

        # Verify b_gate and s_init are excluded from weight decay
        muon_p, decay_p, nodecay_p = model.parameter_groups()
        decay_ids = {id(p) for p in decay_p}
        nodecay_ids = {id(p) for p in nodecay_p}
        self.assertGreater(len(muon_p), 0)
        for name, p in model.named_parameters():
            if name.endswith((".b_gate", ".s_init", ".b_mix")):
                self.assertIn(id(p), nodecay_ids)
                self.assertNotIn(id(p), decay_ids)
            elif name.endswith(("temporal_gate.W_gate_down", "temporal_gate.W_gate_up")):
                self.assertIn(id(p), decay_ids)

        # Causality including EOT token inside sequence
        model.eval()
        tokens = torch.randint(0, 31, (2, 12))
        tokens[0, 4] = 31
        logits_orig = model(tokens)
        tokens_mut = tokens.clone()
        tokens_mut[:, 7:] = (tokens_mut[:, 7:] + 1) % 32
        logits_mut = model(tokens_mut)
        torch.testing.assert_close(logits_orig[:, :7], logits_mut[:, :7], atol=1e-5, rtol=1e-5)

        # Full-graph compile check (zero graph breaks)
        model.train()
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        targets = torch.randint(0, 32, (2, 12))
        loss = compiled(tokens, targets)
        loss.backward()
        self.assertEqual(loss.ndim, 0)

    def test_fused_mhc_kernels_match_reference(self) -> None:
        torch.manual_seed(13)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logits = torch.randn(2, 16, 4, 4, device=device, requires_grad=True)
        logits_ref = logits.detach().clone().requires_grad_(True)
        M_fused = sinkhorn_knopp(logits, n_iters=15)
        M_ref = sinkhorn_knopp_ref(logits_ref, n_iters=15)
        gM = torch.randn_like(M_fused)
        M_fused.backward(gM)
        M_ref.backward(gM)
        torch.testing.assert_close(M_fused, M_ref, atol=1e-5, rtol=1e-5)
        assert logits.grad is not None and logits_ref.grad is not None
        torch.testing.assert_close(logits.grad, logits_ref.grad, atol=1e-5, rtol=1e-5)

        X = torch.randn(2, 16, 4, 64, device=device, requires_grad=True)
        M = M_ref.detach().clone().requires_grad_(True)
        beta = torch.rand(2, 16, 4, device=device, requires_grad=True)
        y = torch.randn(2, 16, 64, device=device, requires_grad=True)

        X_r, M_r, b_r, y_r = (t.detach().clone().requires_grad_(True) for t in (X, M, beta, y))
        out_f = mhc_mix_add_fused(X, M, beta, y)
        out_r = mhc_mix_add_ref(X_r, M_r, b_r, y_r)
        go = torch.randn_like(out_f)
        out_f.backward(go)
        out_r.backward(go)
        torch.testing.assert_close(out_f, out_r, atol=1e-5, rtol=1e-5)
        for t_f, t_r in ((X, X_r), (M, M_r), (beta, b_r), (y, y_r)):
            assert t_f.grad is not None and t_r.grad is not None
            torch.testing.assert_close(t_f.grad, t_r.grad, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
