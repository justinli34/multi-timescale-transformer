import ast
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import torch.nn.functional as F

from multi_timescale_transformer import (
    BatchPrefetcher,
    MultiStreamTransformer,
    TokenDataset,
    evaluate,
    evaluate_dataset,
    generate,
    load_checkpoint,
    measure_dataset_gates,
    measure_stream_gates,
    pretrain,
    push_data_dir,
    push_run_files,
    train,
)
from multi_timescale_transformer.cli import (
    _resolve_resume_hf,
    compare_runs_main,
    parse_recurrent_layers,
    test_main,
    train_main,
)
from multi_timescale_transformer.colab_runner import (
    EXIT_SENTINEL,
    _exec_remote,
    _provision_session,
    bundle_project,
    parse_gpu_list,
    prepare_attempt_cmd,
)
from multi_timescale_transformer.colab_runner import main as colab_run_main
from multi_timescale_transformer.data import DataSource, prepare_data
from multi_timescale_transformer.hub import _CREATED_REPOS
from multi_timescale_transformer.modal_runner import (
    build_modal_config,
    parse_gpu_spec,
    prepare_remote_cmd,
    render_modal_app,
)
from multi_timescale_transformer.modal_runner import main as modal_run_main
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

    def test_tied_embeddings_and_gradient_checkpointing(self) -> None:
        tied = MultiStreamTransformer(
            d_model=32, n_heads=4, d_ff=64, n_layers=2, vocab_size=100, max_seq_len=16, tie_embeddings=True
        )
        untied = MultiStreamTransformer(
            d_model=32, n_heads=4, d_ff=64, n_layers=2, vocab_size=100, max_seq_len=16, tie_embeddings=False
        )
        self.assertIsNone(tied.W_unembed)
        self.assertIsNotNone(untied.W_unembed)
        self.assertEqual(
            sum(p.numel() for p in untied.parameters()) - sum(p.numel() for p in tied.parameters()),
            32 * 100,
        )

        # Gradient checkpointing must match non-checkpointed forward & backward
        torch.manual_seed(0)
        tokens = torch.randint(0, 100, (2, 12))
        ckpt_model = MultiStreamTransformer(
            d_model=32, n_heads=4, d_ff=64, n_layers=2, vocab_size=100, max_seq_len=16, gradient_checkpointing=True
        )
        ckpt_model.load_state_dict(tied.state_dict())

        tied(tokens).sum().backward()
        ckpt_model(tokens).sum().backward()
        for p1, p2 in zip(tied.parameters(), ckpt_model.parameters(), strict=True):
            assert p1.grad is not None and p2.grad is not None
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-5)

    def test_recurrent_layer_configurations_and_cli_parser(self) -> None:
        self.assertEqual(parse_recurrent_layers("all", 6), (0, 1, 2, 3, 4, 5))
        self.assertEqual(parse_recurrent_layers("mid", 10), (2, 3, 4, 5, 6))
        self.assertEqual(parse_recurrent_layers("mid", 12), (3, 4, 5, 6, 7, 8))
        self.assertEqual(parse_recurrent_layers("none", 6), ())
        self.assertEqual(parse_recurrent_layers("1, 3, 5", 6), (1, 3, 5))

        tokens = torch.randint(0, 32, (2, 10))
        for recurrent_layers, expected_n in ((None, 4), ((1, 2), 2), ((), 0)):
            model = MultiStreamTransformer(
                d_model=32,
                n_heads=4,
                d_ff=64,
                n_layers=4,
                vocab_size=32,
                max_seq_len=16,
                n_streams=4,
                recurrent_layers=recurrent_layers,
            )
            logits, gates = model(tokens, return_gates=True)
            self.assertEqual(logits.shape, (2, 10, 32))
            self.assertEqual(gates.shape, (expected_n, 2, 10, 4))

            rebuilt = MultiStreamTransformer(**model.config)
            rebuilt.load_state_dict(model.state_dict())

    def test_parameter_groups_muon_isolation(self) -> None:
        model = MultiStreamTransformer(
            d_model=32, n_heads=4, d_ff=64, n_layers=2, vocab_size=64, max_seq_len=16, n_streams=4
        )
        muon_p, adamw_decay, adamw_nodecay = model.parameter_groups()
        all_ids = [id(p) for p in model.parameters()]
        grouped_ids = [id(p) for p in muon_p + adamw_decay + adamw_nodecay]
        self.assertEqual(len(grouped_ids), len(set(grouped_ids)))
        self.assertEqual(set(grouped_ids), set(all_ids))
        # 4 matrices per layer (W_QKV, W_O, W_gate_up, W_down) x 2 layers = 8 Muon matrices
        self.assertEqual(len(muon_p), 8)
        muon_id_set = {id(p) for p in muon_p}
        # Routing, gating, and embeddings must NOT go to Muon
        self.assertNotIn(id(model.token_embeddings.weight), muon_id_set)
        for name, p in model.named_parameters():
            if name.endswith((".W_dyn", ".W_gate", ".b_mix", ".W_read")):
                self.assertNotIn(id(p), muon_id_set)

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

    def test_pretrain_checkpoint_resume_and_cli(self) -> None:
        torch.manual_seed(4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            ckpt_dir = tmp_dir / "ckpts"
            data_dir.mkdir()

            # Write small synthetic repeating uint16 token shards
            pattern = np.tile(np.arange(32, dtype=np.uint16), 200)
            pattern.tofile(data_dir / "train.bin")
            pattern[:1024].tofile(data_dir / "val.bin")
            (data_dir / "meta.json").write_text('{"vocab_size": 32}')

            train_ds = TokenDataset(data_dir / "train.bin")
            val_ds = TokenDataset(data_dir / "val.bin")
            try:
                model = MultiStreamTransformer(
                    d_model=32, n_heads=4, d_ff=64, n_layers=2, vocab_size=32, max_seq_len=16, n_streams=4
                ).to(device)
                initial_loss = evaluate_dataset(model, val_ds, batch_size=4, seq_len=16, max_batches=5)

                # Train 6 steps with Muon + AdamW and checkpointing
                stdout_buf = io.StringIO()
                with contextlib.redirect_stdout(stdout_buf):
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
                        min_lr_ratio=0.1,
                        warmup_steps=2,
                        log_every=2,
                        eval_every=3,
                        eval_batches=5,
                        save_every=3,
                        keep_step_checkpoints=True,
                        checkpoint_dir=ckpt_dir,
                        compile=False,
                    )
                printed_steps = [
                    int(line.split()[1].split("/")[0])
                    for line in stdout_buf.getvalue().splitlines()
                    if line.startswith("step ")
                ]
                self.assertEqual(printed_steps, [2, 3, 4, 6])
                self.assertTrue((ckpt_dir / "latest.pt").exists())
                self.assertTrue((ckpt_dir / "best.pt").exists())
                self.assertTrue((ckpt_dir / "step_0000003.pt").exists())
                self.assertTrue((ckpt_dir / "step_0000006.pt").exists())
                self.assertTrue((ckpt_dir / "metrics.jsonl").exists())

                # Resume from step 6 -> step 10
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
                    min_lr_ratio=0.1,
                    warmup_steps=2,
                    log_every=2,
                    eval_every=4,
                    eval_batches=5,
                    save_every=4,
                    checkpoint_dir=ckpt_dir,
                    resume_from=ckpt_dir / "latest.pt",
                    compile=False,
                )
                self.assertLess(metrics["best_val_loss"], initial_loss)

                # Verify metrics.jsonl has monotonically increasing steps, tokens_seen, and wall_time_s across resume
                records = [json.loads(line) for line in (ckpt_dir / "metrics.jsonl").read_text().splitlines()]
                self.assertGreaterEqual(len(records), 5)
                steps = [r["step"] for r in records]
                tokens_hist = [r["tokens_seen"] for r in records]
                wall_hist = [r["wall_time_s"] for r in records]
                self.assertEqual(steps, sorted(steps))
                self.assertEqual(tokens_hist, sorted(tokens_hist))
                self.assertEqual(wall_hist, sorted(wall_hist))
                self.assertTrue(any("val_loss" in r and "stream_gates_mean" in r for r in records))

                gate_mean, gate_std = measure_dataset_gates(
                    resumed_model, val_ds, batch_size=4, seq_len=16, max_batches=5
                )
                self.assertEqual(gate_mean.shape, (2, 4))
                self.assertEqual(gate_std.shape, (2, 4))

                # Sampling smoke test
                prompt = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=device)
                sampled = generate(resumed_model, prompt, max_new_tokens=6, temperature=0.8, top_k=8)
                self.assertEqual(sampled.shape, (1, 10))
            finally:
                train_ds.close()
                val_ds.close()

            # CLI smoke test (train_main + test_main)
            cli_ckpt_dir = tmp_dir / "cli_ckpts"
            train_main(
                [
                    "--data-dir",
                    str(data_dir),
                    "--checkpoint-dir",
                    str(cli_ckpt_dir),
                    "--d-model",
                    "32",
                    "--n-heads",
                    "4",
                    "--d-ff",
                    "64",
                    "--n-layers",
                    "2",
                    "--seq-len",
                    "16",
                    "--n-streams",
                    "4",
                    "--recurrent-layers",
                    "mid",
                    "--steps",
                    "4",
                    "--batch-size",
                    "4",
                    "--grad-accum",
                    "1",
                    "--eval-every",
                    "2",
                    "--eval-batches",
                    "4",
                    "--save-every",
                    "2",
                    "--no-compile",
                ]
            )
            test_main(
                [
                    "--checkpoint",
                    str(cli_ckpt_dir / "best.pt"),
                    "--data-dir",
                    str(data_dir),
                    "--batch-size",
                    "4",
                    "--max-batches",
                    "4",
                ]
            )

    def test_hub_push_helpers(self) -> None:
        _CREATED_REPOS.clear()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "meta.json").write_text('{"vocab_size": 50257}')
            (d / "val.bin").write_bytes(b"\x00\x01")
            (d / "train.bin").write_bytes(b"\x02\x03")
            (d / "latest.pt").write_bytes(b"ckpt")
            (d / "best.pt").write_bytes(b"best")
            (d / "metrics.jsonl").write_text('{"step": 10}\n')

            mock_api = MagicMock()
            with patch("multi_timescale_transformer.hub.HfApi", return_value=mock_api):
                push_data_dir(d, "user/mst-data", subdir="mix-1b", private=True)
                mock_api.create_repo.assert_called_once_with(
                    repo_id="user/mst-data", repo_type="dataset", private=True, exist_ok=True
                )
                data_ops = mock_api.create_commit.call_args.kwargs["operations"]
                self.assertEqual(
                    [op.path_in_repo for op in data_ops],
                    ["mix-1b/meta.json", "mix-1b/val.bin", "mix-1b/train.bin"],
                )

                push_run_files(
                    d, "user/mst-runs", "multistream_mid", ["latest.pt", "best.pt", "metrics.jsonl"], step=10
                )
                run_ops = mock_api.create_commit.call_args.kwargs["operations"]
                self.assertEqual(
                    [op.path_in_repo for op in run_ops],
                    ["multistream_mid/latest.pt", "multistream_mid/best.pt", "multistream_mid/metrics.jsonl"],
                )

    def test_compare_runs_and_bundle_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            log_path = d / "run_a.jsonl"
            log_path.write_text(
                '{"step": 25, "tokens_seen": 1000, "wall_time_s": 5.0, "train_loss": 5.0, "tok_per_sec": 50000}\n'
                '{"step": 50, "tokens_seen": 2000, "wall_time_s": 8.0, "train_loss": 4.2, "val_loss": 4.1, '
                '"tok_per_sec": 100000, "stream_gates_mean": [0.2, 0.5, 0.8, 0.9]}\n',
                encoding="utf-8",
            )
            compare_runs_main([str(log_path)])

            zip_path = bundle_project(Path(__file__).resolve().parent.parent, d / "pkg.zip")
            self.assertTrue(zip_path.exists())
            self.assertGreater(zip_path.stat().st_size, 1000)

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

    def test_train_and_eval_smoke(self) -> None:
        torch.manual_seed(3)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MultiStreamTransformer(
            d_model=32,
            n_heads=4,
            d_ff=64,
            n_layers=2,
            vocab_size=16,
            max_seq_len=16,
            n_streams=4,
        ).to(device)

        base = torch.arange(16, device=device).repeat(8, 1)
        train_data = base[:6]
        test_data = base[6:]

        loss_before = evaluate(model, test_data, batch_size=2)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "ckpt.pt"
            train(model, train_data, test_data, batch_size=2, lr=3e-3, epochs=5, save_path=ckpt_path, compile=True)
            self.assertTrue(ckpt_path.exists())
            rebuilt, _ = load_checkpoint(ckpt_path, device)
            self.assertEqual(rebuilt.config, model.config)

        loss_after = evaluate(model, test_data, batch_size=2)
        self.assertLess(loss_after, loss_before)

        gates = measure_stream_gates(model, test_data, batch_size=2)
        self.assertEqual(gates.shape, (4,))
        self.assertTrue(((gates > 0) & (gates < 1)).all())

    def test_colab_runner_gpu_parsing_and_retry_cmd(self) -> None:
        self.assertEqual(parse_gpu_list("A100"), ["A100"])
        self.assertEqual(parse_gpu_list("a100, L4, a100, h100"), ["A100", "L4", "H100"])
        self.assertEqual(parse_gpu_list("none"), ["none"])
        with self.assertRaises(ValueError):
            parse_gpu_list("V100")
        with self.assertRaises(ValueError):
            parse_gpu_list(" , ")

        base_cmd = ["train", "--hf-repo", "user/mst-runs"]
        self.assertEqual(prepare_attempt_cmd(base_cmd, 1), base_cmd)
        self.assertEqual(prepare_attempt_cmd(base_cmd, 2), [*base_cmd, "--resume-hf"])
        self.assertEqual(
            prepare_attempt_cmd(["train", "--hf-repo=user/mst-runs", "--resume-hf"], 2),
            ["train", "--hf-repo=user/mst-runs", "--resume-hf"],
        )
        self.assertEqual(
            prepare_attempt_cmd(["prepare-data", "--hf-repo", "user/mst-data"], 2),
            ["prepare-data", "--hf-repo", "user/mst-data"],
        )

    def test_colab_runner_wait_and_gpu_fallback(self) -> None:
        import subprocess

        err = subprocess.CalledProcessError(1, ["colab", "new"])

        # Fallback without --wait: A100 fails, L4 succeeds immediately without sleeping
        with (
            patch("multi_timescale_transformer.colab_runner._run_colab", side_effect=[err, None]) as mock_colab,
            patch("multi_timescale_transformer.colab_runner.time.sleep") as mock_sleep,
        ):
            gpu = _provision_session("s1", ["A100", "L4"], high_mem=False, wait=False, retry_interval=10.0)
            self.assertEqual(gpu, "L4")
            self.assertEqual(mock_colab.call_count, 2)
            self.assertEqual(mock_colab.call_args.kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"], "0")
            mock_sleep.assert_not_called()

        # Polling with --wait: round 1 fails both GPUs -> sleeps -> round 2 succeeds on A100
        with (
            patch("multi_timescale_transformer.colab_runner._run_colab", side_effect=[err, err, None]) as mock_colab,
            patch("multi_timescale_transformer.colab_runner.time.sleep") as mock_sleep,
        ):
            gpu = _provision_session("s1", ["A100", "L4"], high_mem=True, wait=True, retry_interval=30.0)
            self.assertEqual(gpu, "A100")
            self.assertEqual(mock_colab.call_count, 3)
            mock_sleep.assert_called_once_with(30.0)

    def test_colab_runner_exec_remote_sentinel(self) -> None:
        def make_proc(lines: list[str], rc: int = 0) -> MagicMock:
            p = MagicMock()
            p.stdout = iter(lines)
            p.wait.return_value = rc
            return p

        with patch(
            "multi_timescale_transformer.colab_runner.subprocess.Popen",
            return_value=make_proc(["training...\n", f"{EXIT_SENTINEL}0\n"], rc=0),
        ):
            self.assertEqual(_exec_remote("s", Path("r.py"), ["train"], timeout=0.0), 0)

        with patch(
            "multi_timescale_transformer.colab_runner.subprocess.Popen",
            return_value=make_proc(["ValueError: bad\n", f"{EXIT_SENTINEL}2\n"], rc=0),
        ):
            self.assertEqual(_exec_remote("s", Path("r.py"), ["train"], timeout=0.0), 2)

        with patch(
            "multi_timescale_transformer.colab_runner.subprocess.Popen",
            return_value=make_proc(["step 100\n", "RuntimeError: Connection was lost.\n"], rc=1),
        ):
            self.assertIsNone(_exec_remote("s", Path("r.py"), ["train"], timeout=0.0))

    def test_colab_runner_auto_resume_and_fail_fast(self) -> None:
        # Disconnect on attempt 1 -> auto-resume succeeds on attempt 2 with --resume-hf added
        seen_cmds: list[list[str]] = []

        def fake_exec(_session: str, _runner: Path, cmd: list[str], *, timeout: float) -> int | None:
            seen_cmds.append(list(cmd))
            return None if len(seen_cmds) == 1 else 0

        with (
            patch("multi_timescale_transformer.colab_runner._run_colab") as mock_colab,
            patch("multi_timescale_transformer.colab_runner._exec_remote", side_effect=fake_exec),
            patch("multi_timescale_transformer.colab_runner.time.sleep") as mock_sleep,
        ):
            colab_run_main(
                [
                    "--gpu",
                    "A100,L4",
                    "--auto-resume",
                    "--retry-interval",
                    "5",
                    "--no-hf-token",
                    "--",
                    "train",
                    "--hf-repo",
                    "user/mst-runs",
                ]
            )
            self.assertEqual(seen_cmds[0], ["train", "--hf-repo", "user/mst-runs"])
            self.assertEqual(seen_cmds[1], ["train", "--hf-repo", "user/mst-runs", "--resume-hf"])
            mock_sleep.assert_called_once_with(5.0)
            stop_calls = [c for c in mock_colab.call_args_list if c.args[0][0] == "stop"]
            self.assertEqual(len(stop_calls), 2)

        # Deterministic non-zero remote exit fails fast without retrying
        with (
            patch("multi_timescale_transformer.colab_runner._run_colab"),
            patch("multi_timescale_transformer.colab_runner._exec_remote", return_value=2) as mock_exec,
            patch("multi_timescale_transformer.colab_runner.time.sleep") as mock_sleep,
        ):
            with self.assertRaises(SystemExit) as cm:
                colab_run_main(["--auto-resume", "--no-hf-token", "--", "train", "--hf-repo", "user/mst-runs"])
            self.assertEqual(cm.exception.code, 2)
            self.assertEqual(mock_exec.call_count, 1)
            mock_sleep.assert_not_called()

        # --max-restarts stops after N restarts
        with (
            patch("multi_timescale_transformer.colab_runner._run_colab"),
            patch("multi_timescale_transformer.colab_runner._exec_remote", return_value=None) as mock_exec,
            patch("multi_timescale_transformer.colab_runner.time.sleep") as mock_sleep,
        ):
            with self.assertRaises(SystemExit) as cm:
                colab_run_main(
                    [
                        "--auto-resume",
                        "--max-restarts",
                        "1",
                        "--retry-interval",
                        "5",
                        "--no-hf-token",
                        "--",
                        "train",
                        "--hf-repo",
                        "user/mst-runs",
                    ]
                )
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(mock_exec.call_count, 2)
            mock_sleep.assert_called_once_with(5.0)

    def test_modal_runner_gpu_parsing_and_render(self) -> None:
        self.assertEqual(parse_gpu_spec("H100"), "H100")
        self.assertEqual(parse_gpu_spec("h100:2"), "H100:2")
        self.assertEqual(parse_gpu_spec("h100, a100-80gb, h100"), ["H100", "A100-80GB"])
        self.assertIsNone(parse_gpu_spec("none"))
        for bad in ("V100", " , ", "H100:0", "H100:abc", "none:1", "H100,none"):
            with self.assertRaises(ValueError):
                parse_gpu_spec(bad)

        base_cmd = ["train", "--hf-repo", "user/mst-runs"]
        self.assertEqual(prepare_remote_cmd(base_cmd, auto_resume=True), [*base_cmd, "--resume-hf"])
        self.assertEqual(prepare_remote_cmd(base_cmd, auto_resume=False), base_cmd)
        self.assertEqual(
            prepare_remote_cmd(["train", "--hf-repo=user/mst-runs", "--resume-hf"], auto_resume=True),
            ["train", "--hf-repo=user/mst-runs", "--resume-hf"],
        )
        self.assertEqual(
            prepare_remote_cmd(["prepare-data", "--hf-repo", "user/mst-data"], auto_resume=True),
            ["prepare-data", "--hf-repo", "user/mst-data"],
        )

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
            remote_cmd=base_cmd,
        )
        rendered = render_modal_app(cfg)
        ast.parse(rendered)
        self.assertIn("mst-mid", rendered)
        self.assertIn("build-essential", rendered)
        self.assertIn("torchrun", rendered)
        self.assertNotIn("secret-token", rendered)

    def test_modal_runner_main_invokes_cli(self) -> None:
        captured: dict[str, object] = {}

        def fake_modal_cli(app_script: Path, *, detach: bool, env: dict[str, str]) -> int:
            captured["script"] = app_script.read_text(encoding="utf-8")
            captured["detach"] = detach
            captured["hf_token"] = env.get("MST_MODAL_HF_TOKEN")
            return 0

        with (
            patch("multi_timescale_transformer.modal_runner.load_hf_token", return_value="hf_test_tok"),
            patch("multi_timescale_transformer.modal_runner._run_modal_cli", side_effect=fake_modal_cli),
        ):
            # Default GPU should be H100:4
            modal_run_main(["--", "train", "--hf-repo", "justinli34/mst-runs"])
            self.assertIn('"gpu": "H100:4"', str(captured["script"]))

            modal_run_main(
                [
                    "--app",
                    "mst-mid",
                    "--gpu",
                    "H100,A100-80GB",
                    "--detach",
                    "--max-retries",
                    "3",
                    "--",
                    "train",
                    "--hf-repo",
                    "justinli34/mst-runs",
                ]
            )
            self.assertTrue(captured["detach"])
            self.assertEqual(captured["hf_token"], "hf_test_tok")
            script = str(captured["script"])
            self.assertIn("--resume-hf", script)
            self.assertIn("A100-80GB", script)
            self.assertNotIn("hf_test_tok", script)

        with (
            patch("multi_timescale_transformer.modal_runner.load_hf_token", return_value=None),
            patch("multi_timescale_transformer.modal_runner._run_modal_cli", return_value=127),
            self.assertRaises(SystemExit) as cm,
        ):
            modal_run_main(["--no-hf-token", "--", "train"])
        self.assertEqual(cm.exception.code, 127)

    def test_resolve_resume_hf_prefers_newer_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "run"
            ckpt_dir.mkdir()
            local_latest = ckpt_dir / "latest.pt"
            torch.save({"step": 1200}, local_latest)

            def fake_pull_older(_repo: str, _run: str, dst: Path, *, filename: str = "latest.pt") -> Path:
                out = dst / filename
                torch.save({"step": 1000}, out)
                return out

            with patch("multi_timescale_transformer.cli.pull_run_checkpoint", side_effect=fake_pull_older):
                chosen = _resolve_resume_hf("user/mst-runs", "run", ckpt_dir)
                self.assertEqual(chosen, local_latest)
                self.assertEqual(torch.load(local_latest, weights_only=True)["step"], 1200)

            def fake_pull_newer(_repo: str, _run: str, dst: Path, *, filename: str = "latest.pt") -> Path:
                out = dst / filename
                torch.save({"step": 1500}, out)
                (dst / "metrics.jsonl").write_text('{"step": 1500}\n', encoding="utf-8")
                return out

            with patch("multi_timescale_transformer.cli.pull_run_checkpoint", side_effect=fake_pull_newer):
                chosen = _resolve_resume_hf("user/mst-runs", "run", ckpt_dir)
                self.assertEqual(chosen, local_latest)
                self.assertEqual(torch.load(local_latest, weights_only=True)["step"], 1500)
                self.assertIn("1500", (ckpt_dir / "metrics.jsonl").read_text(encoding="utf-8"))

    def test_pretrain_emergency_checkpoint_on_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            ckpt_dir = tmp_dir / "ckpts"
            data_dir.mkdir()
            np.tile(np.arange(32, dtype=np.uint16), 64).tofile(data_dir / "train.bin")
            np.tile(np.arange(32, dtype=np.uint16), 32).tofile(data_dir / "val.bin")

            with (
                TokenDataset(data_dir / "train.bin") as train_ds,
                TokenDataset(data_dir / "val.bin") as val_ds,
            ):
                model = MultiStreamTransformer(
                    d_model=32, n_heads=4, d_ff=64, n_layers=1, vocab_size=32, max_seq_len=16, n_streams=2
                )
                real_next = BatchPrefetcher.next
                calls = 0

                def interrupting_next(self_p: BatchPrefetcher) -> tuple[torch.Tensor, torch.Tensor]:
                    nonlocal calls
                    calls += 1
                    if calls == 3:
                        raise KeyboardInterrupt
                    return real_next(self_p)

                with (
                    patch.object(BatchPrefetcher, "next", interrupting_next),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    pretrain(
                        model,
                        train_ds,
                        val_ds,
                        seq_len=16,
                        batch_size=2,
                        grad_accum_steps=1,
                        total_steps=10,
                        log_every=10,
                        eval_every=10,
                        save_every=10,
                        checkpoint_dir=ckpt_dir,
                        compile=False,
                    )
                saved = torch.load(ckpt_dir / "latest.pt", weights_only=True)
                self.assertEqual(saved["step"], 2)

    def test_pretrain_ddp_rank_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            data_dir.mkdir()
            np.tile(np.arange(32, dtype=np.uint16), 64).tofile(data_dir / "train.bin")
            np.tile(np.arange(32, dtype=np.uint16), 32).tofile(data_dir / "val.bin")

            no_sync_calls = 0

            class FakeDDP(torch.nn.Module):
                def __init__(self, module: torch.nn.Module, **_kwargs: object) -> None:
                    super().__init__()
                    self.module = module

                def no_sync(self) -> contextlib.AbstractContextManager[None]:
                    nonlocal no_sync_calls
                    no_sync_calls += 1
                    return contextlib.nullcontext()

                def forward(self, *args: object, **kwargs: object) -> object:
                    return self.module(*args, **kwargs)

            with (
                TokenDataset(data_dir / "train.bin") as train_ds,
                TokenDataset(data_dir / "val.bin") as val_ds,
            ):
                # Rank 0 writes unwrapped checkpoints & metrics with tokens_seen scaled by world_size=4
                ckpt0 = tmp_dir / "ckpts_r0"
                m0 = MultiStreamTransformer(
                    d_model=32, n_heads=4, d_ff=64, n_layers=1, vocab_size=32, max_seq_len=16, n_streams=2
                )
                with (
                    patch("multi_timescale_transformer.train.dist.is_available", return_value=True),
                    patch("multi_timescale_transformer.train.dist.is_initialized", return_value=True),
                    patch("multi_timescale_transformer.train.dist.all_reduce") as mock_ar,
                    patch("multi_timescale_transformer.train.dist.barrier") as mock_bar,
                    patch("multi_timescale_transformer.train.DDP", FakeDDP),
                ):
                    pretrain(
                        m0,
                        train_ds,
                        val_ds,
                        seq_len=16,
                        batch_size=2,
                        grad_accum_steps=2,
                        total_steps=2,
                        log_every=1,
                        eval_every=2,
                        eval_batches=2,
                        save_every=2,
                        checkpoint_dir=ckpt0,
                        compile=False,
                        rank=0,
                        local_rank=0,
                        world_size=4,
                    )
                self.assertEqual(no_sync_calls, 2)  # 1 no_sync per step when grad_accum_steps=2
                self.assertEqual(mock_ar.call_count, 2)
                self.assertEqual(mock_bar.call_count, 1)
                saved = torch.load(ckpt0 / "latest.pt", weights_only=True)
                self.assertEqual(saved["tokens_seen"], 2 * 2 * 2 * 4 * 16)
                self.assertFalse(any(k.startswith("module.") for k in saved["model"]))
                self.assertTrue((ckpt0 / "metrics.jsonl").exists())

                # Non-zero rank must not write checkpoints or metrics
                ckpt1 = tmp_dir / "ckpts_r1"
                m1 = MultiStreamTransformer(
                    d_model=32, n_heads=4, d_ff=64, n_layers=1, vocab_size=32, max_seq_len=16, n_streams=2
                )
                with (
                    patch("multi_timescale_transformer.train.dist.is_available", return_value=True),
                    patch("multi_timescale_transformer.train.dist.is_initialized", return_value=True),
                    patch("multi_timescale_transformer.train.dist.all_reduce"),
                    patch("multi_timescale_transformer.train.dist.barrier"),
                    patch("multi_timescale_transformer.train.DDP", FakeDDP),
                ):
                    pretrain(
                        m1,
                        train_ds,
                        val_ds,
                        seq_len=16,
                        batch_size=2,
                        grad_accum_steps=1,
                        total_steps=2,
                        log_every=1,
                        eval_every=2,
                        eval_batches=2,
                        save_every=2,
                        checkpoint_dir=ckpt1,
                        compile=False,
                        rank=1,
                        local_rank=1,
                        world_size=4,
                    )
                self.assertFalse(ckpt1.exists())

    def test_prepare_data_interleaves_unbiased_val(self) -> None:
        # Emit uniquely identifiable 4-token docs [doc_id, doc_id, doc_id, eot] so we can verify
        # zero overlap and that val samples across the entire stream (not just the front).
        def fake_iter(
            source: DataSource,
            _enc: object,
            *,
            seed: int = 42,
            shuffle_buffer_size: int = 10_000,
        ) -> object:
            self.assertGreater(shuffle_buffer_size, 0)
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
            # Verify val sampled from both early and late documents in the stream (not front-loaded)
            fw_val = [d - 1000 for d in val_docs if 1000 < d < 2000]
            self.assertGreater(max(fw_val), 80)
            self.assertLess(min(fw_val), 60)

            meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["val_sampling"], "interleaved_shuffled")
            self.assertEqual(meta["val_tokens"], 200)
            self.assertEqual(meta["train_tokens"], 800)


if __name__ == "__main__":
    unittest.main()
