"""CPU regression tests for Phase 2 model and CLI behavior."""

import json
import math
from contextlib import nullcontext
from copy import deepcopy
from importlib import import_module
from inspect import signature
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.distributions import MultivariateNormal, kl_divergence
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import transforms as T

PRIVATE = (Path(__file__).resolve().parents[1] / "src/vcl_fpft/VCL_FPFT.py").is_file()
vcl = import_module("vcl_fpft.VCL_FPFT" if PRIVATE else "VCL_FPFT")
runner = import_module("scripts.run_vcl_fpft" if PRIVATE else "run_vcl_fpft")
build_config_from_args = runner.build_config_from_args
build_parser = runner.build_parser
MobileNetAttentionEmbedder = vcl.MobileNetAttentionEmbedder
VariationalProxyNCA = vcl.VariationalProxyNCA
fit_feature_gaussians_vpnca_full = vcl.fit_feature_gaussians_vpnca_full
make_synth_loader_weighted = vcl.make_synth_loader_weighted
train_embedder_vpnca = vcl.train_embedder_vpnca


@pytest.fixture(autouse=True)
def reproducible_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("prior_std", [None, 0.0625, 0.8])
def test_analytic_kl_and_cholesky(prior_std):
    model = VariationalProxyNCA(4, 6, prior_std=prior_std)
    initial = model.scale_tril().diagonal(dim1=-2, dim2=-1)
    torch.testing.assert_close(
        initial, torch.full_like(initial, 0.05), rtol=0, atol=1e-8
    )
    with torch.no_grad():
        model.mu.normal_(std=0.09)
        model.raw_tril.normal_(std=0.035)
        model.raw_diag.add_(0.2 * torch.randn_like(model.raw_diag))
    L = model.scale_tril()
    assert torch.equal(L, L.tril())
    assert (L.diagonal(dim1=-2, dim2=-1) >= model.min_diag).all()
    assert (torch.linalg.eigvalsh(L @ L.mT) > 0).all()
    prior = MultivariateNormal(
        torch.zeros(6, dtype=torch.float64),
        scale_tril=torch.eye(6, dtype=torch.float64) * model.prior_std,
    )
    present = [0, 2]
    posterior = MultivariateNormal(
        model.mu[present].double(), scale_tril=L[present].double()
    )
    expected = kl_divergence(posterior, prior).sum()
    assert (model.kl_divergence(present).double() - expected).abs().item() < 1e-4
    with torch.no_grad():
        model.mu[1].add_(10)
        model.raw_tril[3].add_(100)
    assert (model.kl_divergence(present).double() - expected).abs().item() < 1e-4
    mu, exported = model.export_gaussians(present)
    assert mu.shape == (4, 6) and exported.shape == (4, 6, 6)
    assert mu.device.type == exported.device.type == "cpu"
    assert not mu.requires_grad and not exported.requires_grad
    assert not mu[[1, 3]].any() and not exported[[1, 3]].any()


def test_forward_matches_mc_cosine_ce_plus_present_kl():
    model = VariationalProxyNCA(3, 4, mc_samples=3, kl_weight=0.8, scale=1.25)
    z, y = torch.randn(7, 4), torch.arange(7) % 2
    state = torch.random.get_rng_state()
    loss = model(z, y, [0, 1], 12)
    torch.random.set_rng_state(state)
    eps = torch.randn(3, 3, 4)
    drawn = model.mu + torch.einsum("cij,scj->sci", model.scale_tril(), eps)
    logits = model.scale * torch.einsum(
        "bd,scd->sbc", F.normalize(z), F.normalize(drawn, dim=-1)
    )
    nll = torch.stack([F.cross_entropy(sample, y) for sample in logits]).mean()
    torch.testing.assert_close(loss, nll + 0.8 / 12 * model.kl_divergence([0, 1]))
    assert torch.equal(model.eval_loss(z, y), model.eval_loss(z, y))
    torch.testing.assert_close(
        model.eval_loss(z, y),
        F.cross_entropy(model.scale * F.normalize(z) @ F.normalize(model.mu).T, y),
    )


def test_bfloat16_backbone_preserves_fp32_loss_and_gradients():
    backbone = nn.Linear(4, 6)
    model = VariationalProxyNCA(3, 6)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z = backbone(torch.randn(9, 4))
        z.retain_grad()
        loss = model(z, torch.arange(9) % 3, [0, 1, 2], 9)
        val_loss = model.eval_loss(z, torch.arange(9) % 3)
    assert z.dtype == torch.bfloat16
    assert loss.dtype == val_loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert not model.raw_tril.grad.triu().any()
    for grad in (
        z.grad,
        backbone.weight.grad,
        model.mu.grad,
        model.raw_diag.grad,
        model.raw_tril.grad.tril(-1),
    ):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_local_training_keeps_fixed_bn_and_updates_both_models():
    base = nn.Module()
    bn = nn.BatchNorm2d(3)
    base.features = nn.Sequential(bn, nn.Conv2d(3, 1280, kernel_size=1))
    backbone = MobileNetAttentionEmbedder(4, base_model=base, fix_bn=True)
    vpnca = VariationalProxyNCA(2, 4)
    data = DataLoader(
        TensorDataset(torch.randn(6, 3, 1, 1), torch.arange(6) % 2), batch_size=3
    )
    fc_before = backbone.fc.weight.detach().clone()
    mu_before = vpnca.mu.detach().clone()
    train_embedder_vpnca(backbone, vpnca, data, data, [0, 1], 6, epochs=1, device="cpu")
    assert bn.num_batches_tracked.item() == 0
    assert not torch.equal(backbone.fc.weight, fc_before)
    assert not torch.equal(vpnca.mu, mu_before)


@pytest.mark.parametrize("batch_size", [None, 48])
def test_shared_space_fit_converges_and_feeds_weighted_sampler(batch_size):
    centers = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    noise = (
        torch.randn(2, 48, 4)
        * torch.tensor([[0.04, 0.22, 0.07, 0.02], [0.11, 0.02, 0.30, 0.04]])[:, None]
    )
    Z = F.normalize((centers[:, None] + noise).reshape(-1, 4))
    Y = torch.arange(2).repeat_interleave(48)
    initial = VariationalProxyNCA(3, 4, prior_std=0.18)
    with torch.no_grad():
        initial.mu[:2].copy_(Z.reshape(2, 48, 4).mean(dim=1))
    state = torch.random.get_rng_state()
    start = initial(Z, Y, [0, 1], len(Y)).item()
    mu, L = fit_feature_gaussians_vpnca_full(
        Z,
        Y,
        3,
        prior_std=0.18,
        steps=100,
        batch_size=batch_size,
    )
    # Match the Monte Carlo draws to estimate the improvement against initialization.
    with torch.no_grad():
        updated = VariationalProxyNCA(3, 4, prior_std=0.18)
        updated.mu[:2].copy_(mu[:2])
        updated.raw_tril[:2].copy_(L[:2].tril(-1))
        diag = L[:2].diagonal(dim1=-2, dim2=-1) - updated.min_diag
        updated.raw_diag[:2].copy_(torch.log(torch.expm1(diag)))
        torch.random.set_rng_state(state)
        assert updated(Z, Y, [0, 1], len(Y)).item() < start - 0.05
    assert not torch.allclose(L[0], L[1])
    assert L[:2].tril(-1).abs().sum() > 0
    assert not mu[2].any() and not L[2].any()
    loader = make_synth_loader_weighted(
        {c: [(mu[c], L[c], 48)] for c in (0, 1)},
        torch.tensor([0.5, 0.5, 0.0]),
        40,
    )
    features, labels = loader.dataset.tensors
    assert torch.isfinite(features).all() and features.shape == (40, 4)
    torch.testing.assert_close(features.norm(dim=1), torch.ones(40))
    assert labels.unique().tolist() == [0, 1]


def test_phase1_cli_defaults_and_vpnca_options():
    parser = build_parser()
    for preset, toggles in (
        ("original", (False, False, False, 20000)),
        ("fixed", (True, True, True, 2000)),
    ):
        cfg = build_config_from_args(parser.parse_args(["--preset", preset]))
        assert (
            cfg.fix_bn,
            cfg.fix_dirichlet,
            cfg.kd_seen_only,
            cfg.per_class_synth,
        ) == toggles
        assert (cfg.local_loss, cfg.fit_mode) == ("ce", "moments_full")
        assert cfg.vpnca_prior_std is None
        assert cfg.to_dict()["vpnca_prior_std"] == 1 / math.sqrt(cfg.embed_dim)
        assert cfg.vpnca_post_steps == 200
    cfg = build_config_from_args(
        parser.parse_args(
            [
                "--local-loss",
                "vpnca",
                "--fit-mode",
                "vpnca_full",
                "--vpnca-mc-samples",
                "3",
                "--vpnca-prior-std",
                "0.125",
                "--vpnca-init-sigma",
                "0.03",
                "--vpnca-kl-weight",
                "0.7",
                "--vpnca-scale",
                "2",
                "--vpnca-post-steps",
                "50",
                "--vpnca-post-lr",
                "0.02",
                "--debug",
            ]
        )
    )
    expected = {
        "local_loss": "vpnca",
        "fit_mode": "vpnca_full",
        "vpnca_mc_samples": 3,
        "vpnca_prior_std": 0.125,
        "vpnca_init_sigma": 0.03,
        "vpnca_kl_weight": 0.7,
        "vpnca_scale": 2.0,
        "vpnca_post_steps": 10,
        "vpnca_post_lr": 0.02,
    }
    config = cfg.to_dict()
    assert {key: config[key] for key in expected} == expected

@pytest.mark.parametrize("channels", [1, 3])
def test_batched_image_transform_matches_torchvision(channels):
    x = torch.randint(256, (6, channels, 28, 28), dtype=torch.uint8)
    transform = T.Compose([
        *([T.Grayscale(3)] if channels == 1 else []),
        T.ToTensor(), T.Resize((224, 224)), T.Normalize([0.5] * 3, [0.5] * 3),
    ])
    images = x.permute(0, 2, 3, 1).squeeze(-1)
    expected = torch.stack([transform(Image.fromarray(i.numpy())) for i in images])
    torch.testing.assert_close(vcl._resize_normalize(x), expected, rtol=0, atol=1e-4)


class LabelOnlyDataset(Dataset):
    labels = np.arange(12).reshape(-1, 1) % 3
    imgs = np.zeros((12, 4, 4), dtype=np.uint8)
    reads = 0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        self.reads += 1
        raise AssertionError(f"Unexpected item read {index}")


def test_nested_label_metadata_and_resident_balanced_batches():
    ds = LabelOnlyDataset()
    subset = Subset(Subset(ds, list(range(11, -1, -1))), [1, 3, 4, 5, 6, 8])
    labels = vcl._extract_ds_labels(subset)
    tr, _ = vcl.make_client_loaders(subset, subset, list(range(6)), [0], batch_size=3)
    assert len(tr.sampler) == 6
    assert vcl.make_task_subset_indices(subset, [1]) == np.flatnonzero(labels == 1).tolist()
    debug = vcl._make_debug_subset(subset, max_samples=3)
    assert set(vcl._extract_ds_labels(debug)) == {0, 1, 2}
    x, y = vcl._resident_images(subset, "cpu")
    assert x.dtype == torch.uint8 and x.shape == (6, 1, 4, 4)
    assert y.ndim == 1 and y.tolist() == labels.tolist()
    indices = torch.tensor([0, 1, 2, 3, 4, 5])
    batches = vcl.ResidentBatches(x, y, 4, indices=indices, balanced=True, image_batches=True)
    torch.testing.assert_close(batches.weights, 1 / (y.bincount()[y] + 1e-6))
    assert [len(batch_y) for _, batch_y in batches] == [4, 2]
    assert ds.reads == 0


@pytest.mark.parametrize("cosine", [False, True])
def test_resident_synthetic_batches_and_head_learning(cosine):
    agg = {i: [(torch.eye(4)[i], torch.eye(4) * .05, 10)] for i in range(4)}
    loader = make_synth_loader_weighted(agg, torch.full((4,), .25), 80, 13, device="cpu")
    assert loader.x.shape == (80, 4) and loader.y.bincount().tolist() == [20] * 4
    torch.testing.assert_close(loader.x.norm(dim=1), torch.ones(80))
    assert not torch.equal(torch.cat([y for _, y in loader]), torch.cat([y for _, y in loader]))
    replay = vcl.make_synth_loader_weighted_subset(
        agg, [1, 3], torch.tensor([.5, .5]), 16, 13, device="cpu",
    )
    assert replay.x.shape == (16, 4) and replay.y.bincount().tolist() == [0, 8, 0, 8]
    assert all(z.device == loader.x.device and y.device == loader.y.device for z, y in loader)
    cfg = vcl.VCLConfig(embed_dim=4, use_cosine_head=cosine)
    head = vcl.make_head(4, cfg)
    opt = torch.optim.AdamW(head.parameters(), lr=.04)
    start = F.cross_entropy(head(loader.x), loader.y).item()
    for _ in range(12):
        for z, y in loader:
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(head(z), y).backward()
            opt.step()
    assert F.cross_entropy(head(loader.x), loader.y).item() < start


@pytest.mark.parametrize("eval_ids,logit_ids", [
    ([2, 3], [0, 1, 2, 3]), ([2, 3], [2, 3]), (list(range(6)), list(range(6))),
])
def test_cached_predictions_accuracy_and_masks_match_uncached(eval_ids, logit_ids):
    x = torch.randn(53, 9)
    y = torch.arange(len(x)) % 6
    ds = TensorDataset(x, y)
    backbone = nn.Linear(9, 6).requires_grad_(False).eval()
    head = nn.Linear(6, 6)
    opt = torch.optim.AdamW(head.parameters())
    F.cross_entropy(head(F.normalize(backbone(x))), y).backward()
    opt.step()
    cfg = vcl.VCLConfig(batch_size=7)
    cache = vcl.collect_embeddings(backbone, DataLoader(ds, batch_size=7), resident=True)
    predictions, labels = vcl._cached_eval_predictions(head, cache, eval_ids, logit_ids, 7, None)
    idx = vcl.make_task_subset_indices(ds, eval_ids)
    with torch.no_grad():
        expected = torch.cat([
            vcl.mask_logits_to_classes(head(F.normalize(backbone(batch))), logit_ids).argmax(1)
            for batch in x[idx].split(7)
        ])
    assert torch.equal(predictions, expected)
    assert torch.equal(labels, y[idx])
    assert 100 * (predictions == labels).sum().item() / len(labels) == vcl.eval_class_il_on_subset(
        backbone, head, ds, eval_ids, logit_ids, batch_size=cfg.batch_size, device="cpu",
    )


@pytest.mark.parametrize("proxy", [False, True])
@pytest.mark.parametrize("fast_gpu", [False, True])
def test_validation_cadence_does_not_change_training_weights(proxy, fast_gpu):
    x = torch.randn(21, 5)
    y = torch.arange(len(x)) % 3
    ds = TensorDataset(x, y)
    backbone = nn.Sequential(nn.Linear(5, 4), nn.Dropout(.2))
    model = VariationalProxyNCA(3, 4) if proxy else nn.Linear(4, 3)

    class CountValidation(DataLoader):
        calls = 0

        def __iter__(self):
            self.calls += 1
            return super().__iter__()

    states = []
    for interval, count in [(0, 1), (1, 4), (3, 2)]:
        torch.manual_seed(171)
        candidate, classifier = deepcopy(backbone), deepcopy(model)
        validation = CountValidation(ds, batch_size=7)
        train = DataLoader(ds, batch_size=7, shuffle=True)
        opts = {"epochs": 4, "device": "cpu", "quiet": True, "fast_gpu": True, "val_every": interval}
        if proxy:
            train_embedder_vpnca(candidate, classifier, train, validation, [0, 1, 2], len(y), **opts)
        else:
            vcl.train_embedder_ce(candidate, classifier, train, validation, **opts)
        assert validation.calls == count
        states.append((candidate.state_dict(), classifier.state_dict()))
    for pair in states[1:]:
        for base, compared in zip(states[0], pair, strict=True):
            assert all(torch.equal(base[k], compared[k]) for k in base)


@pytest.mark.parametrize("native,expected", [(True, torch.bfloat16), (False, torch.float16)])
def test_cuda_precision_selection_and_fp32_vpnca(monkeypatch, native, expected):
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *, including_emulation: (
        native if not including_emulation else pytest.fail("Emulated bf16 was allowed")
    ))
    monkeypatch.setattr(torch.amp, "GradScaler", lambda device: device)
    dtype = vcl._amp_dtype("cuda", fast_gpu=True)
    assert dtype == expected
    assert vcl._grad_scaler(dtype) == (None if native else "cuda")
    proxy = VariationalProxyNCA(2, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        x = torch.randn(5, 4).bfloat16()
        y = torch.zeros(5, dtype=torch.long)
        assert proxy(x, y, [0, 1], len(y)).dtype == torch.float32
        assert proxy.eval_loss(x, y).dtype == torch.float32


def test_opt_cli_defaults_and_resume_config(tmp_path):
    default = build_config_from_args(build_parser().parse_args([]))
    assert not (default.fast_gpu or default.quiet or default.progress_events)
    assert default.val_every is None and default.resolved_val_every == 1
    fast = build_config_from_args(build_parser().parse_args(["--fast-gpu"]))
    assert fast.resolved_val_every == 0
    with pytest.raises(SystemExit, match="2"):
        build_parser().parse_args(["--val-every", "-1"])
    (tmp_path / "seed_42.json").write_text('{"config":{"fast_gpu":false,"val_every":1}}', encoding="utf-8")
    with pytest.raises(ValueError, match="resume config mismatch for fast_gpu"):
        runner.main(["--seeds", "42", "--fast-gpu", "--output-dir", str(tmp_path)])

def test_continual_runs_21_evaluations_from_one_embedding_pass(monkeypatch):
    device = "cpu"
    y = torch.arange(20) % 4
    test = TensorDataset(torch.randn(len(y), 8), y)
    loader = DataLoader(test, batch_size=7)

    class Backbone(nn.Linear):
        calls = 0

        def forward(self, x):
            self.calls += 1
            return super().forward(x)

    backbone = Backbone(8, 4)
    prior = torch.full((4,), .25)
    mu, chol = torch.eye(4), torch.eye(4).repeat(4, 1, 1) * .1
    agg = {c: [(mu[c], chol[c], 5)] for c in range(4)}
    original = vcl._cached_eval_predictions
    evaluated = []

    def record(head, cache, eval_ids, logit_ids, batch_size, dtype):
        evaluated.append((list(eval_ids), list(logit_ids)))
        assert cache[0].device.type == device
        return original(head, cache, eval_ids, logit_ids, batch_size, dtype)

    monkeypatch.setattr(vcl, "_cached_eval_predictions", record)
    cfg = vcl.VCLConfig(embed_dim=4, batch_size=7, head_epochs=1, num_tasks=4,
                        per_class_synth=12, replay_per_old_class=12, fast_gpu=True, quiet=True)
    result = vcl.run_continual_shared_head(
        backbone, agg, prior, test, test, 4, [(mu, chol)], cfg, test_loader=loader,
    )
    assert backbone.calls == len(loader)
    assert len(evaluated) == 21
    assert ([2], [0, 1, 2]) in evaluated
    assert ([2], [2]) in evaluated
    assert evaluated[-1] == (list(range(4)), list(range(4)))
    assert math.isfinite(result["overall_test_acc"])


def test_fused_adamw_fallback_keeps_all_parameters(monkeypatch):
    model = nn.Linear(2, 2)
    calls = []

    def optimizer(params, *, fused=False, **_options):
        calls.append((tuple(map(id, params)), fused))
        if fused:
            raise RuntimeError("fused optimizer unavailable")
        return "ordinary optimizer"

    monkeypatch.setattr(torch.optim, "AdamW", optimizer)
    assert vcl._adamw(model.parameters(), device="cuda", fast_gpu=True) == "ordinary optimizer"
    expected = tuple(map(id, model.parameters()))
    assert calls == [(expected, True), (expected, False)]


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("height,width", [(28, 28), (224, 225), (225, 28)])
def test_resize_antialias_policy_and_parity(monkeypatch, channels, height, width):
    images = torch.randint(256, (2, channels, height, width), dtype=torch.uint8)
    interpolate = F.interpolate
    antialias = []

    def record(*args, **kwargs):
        antialias.append(kwargs["antialias"])
        return interpolate(*args, **kwargs)

    monkeypatch.setattr(F, "interpolate", record)
    actual = vcl._resize_normalize(images)
    assert antialias == [max(height, width) > 224]
    expected = interpolate(
        images.float().expand(-1, 3, -1, -1) / 255,
        size=(224, 224), mode="bilinear", align_corners=False, antialias=True,
    ) * 2 - 1
    assert (actual - expected).abs().max().item() < 1e-5


def test_sdpa_output_and_dynamic_fullgraph_after_client_weight_reset():
    from torch._dynamo.testing import CompileCounter

    def make_backbone():
        return MobileNetAttentionEmbedder(8, fix_bn=True, pretrained=False).to(
            memory_format=torch.channels_last,
        )

    raw = make_backbone().train()
    counter = CompileCounter()
    compiled = torch.compile(raw, backend=counter, fullgraph=True, dynamic=True)
    for batches in ((4, 3, 1), (3, 4, 1)):
        raw.load_state_dict(make_backbone().state_dict())
        for size in batches:
            images = torch.randn(size, 3, 224, 224).contiguous(memory_format=torch.channels_last)
            tokens = raw.features(images).flatten(2).transpose(1, 2)
            reference, _ = raw.attn(tokens, tokens, tokens, need_weights=True)
            expected = raw.neck(raw.fc(reference.mean(dim=1)))
            actual = raw(images)
            assert (actual - expected).abs().max().item() < 1e-5
            assert (compiled(images) - actual).abs().max().item() < 1e-5
            # Dynamo specializes the singleton batch. Every other batch shares a trace.
            assert counter.frame_count == (1 if batches[0] == 4 and size > 1 else 2)


@pytest.mark.parametrize("local_loss", ["ce", "vpnca"])
def test_cpu_client_reuse_preserves_rng_optimizer_isolation_and_fedavg(monkeypatch, local_loss):
    def make_backbone():
        return nn.Sequential(
            nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Dropout(.2),
        )

    def new_backbone():
        raw = make_backbone().to(memory_format=torch.channels_last)
        backbones.append(raw)
        return raw

    adamw = vcl._adamw

    def record_optimizer(params, **options):
        assert all(p.grad is None for p in params)
        opt = adamw(params, **options)
        assert not opt.state
        optimizers.append(opt)
        return opt

    monkeypatch.setattr(vcl, "_adamw", record_optimizer)
    monkeypatch.setattr(torch, "compile", lambda *_a, **_kw: pytest.fail("CPU compile called"))
    loaders = [
        DataLoader(TensorDataset(torch.randn(size, 3, 8, 8), torch.arange(size) % 2), batch_size=4, shuffle=True)
        for size in (7, 9, 5)
    ]
    counts = [np.bincount(loader.dataset.tensors[1].numpy()) for loader in loaders]
    results, rng = [], []
    for reuse in (False, True):
        backbones, optimizers = [], []
        torch.manual_seed(812)
        cfg = vcl.VCLConfig(device="cpu", compile_backbone=reuse, num_clients=3, embed_dim=4,
                            epochs_emb=1, local_loss=local_loss, fast_gpu=True, quiet=True)
        results.append(vcl._train_client_backbones(
            cfg, make_backbone, new_backbone, loaders, loaders, counts, 2, {},
        ))
        rng.append(torch.random.get_rng_state())
        assert len(backbones) == (1 if reuse else 3)
        assert len(set(optimizers)) == 3
        for cid, optimizer in enumerate(optimizers):
            raw = backbones[0 if reuse else cid]
            params = tuple(optimizer.param_groups[0]["params"])
            raw_params = tuple(raw.parameters())
            assert tuple(map(id, params[:len(raw_params)])) == tuple(map(id, raw_params))
            assert raw[0].weight.is_contiguous(memory_format=torch.channels_last)
            assert optimizer.state[raw[0].weight]["step"].item() == len(loaders[cid])

    assert torch.equal(*rng)
    default, reused = results
    for original, snapshot in zip(default, reused, strict=True):
        assert original.keys() == snapshot.keys()
        for key, value in snapshot.items():
            assert value.device.type == "cpu" and not key.startswith("_orig_mod.")
            assert torch.equal(original[key], value)
    assert not torch.equal(reused[0]["0.weight"], reused[1]["0.weight"])
    assert not torch.equal(reused[0]["1.num_batches_tracked"], reused[1]["1.num_batches_tracked"])
    global_model = make_backbone()
    vcl._load_fedavg(global_model, reused, "cpu")
    for key, averaged in global_model.state_dict().items():
        values = [state[key] for state in default]
        expected = torch.stack(values).mean(0) if averaged.is_floating_point() else values[0]
        assert torch.equal(averaged, expected)


@pytest.mark.parametrize("compile_available", [False, True])
def test_cuda_wraps_only_the_training_forward_once_per_seed(monkeypatch, compile_available):
    compiles, trained = [], []

    def compile_model(raw, **kwargs):
        compiles.append((raw, kwargs))
        return raw.forward

    def train(raw, _proxy, *_args, training_forward, **_options):
        trained.append((raw, training_forward))

    monkeypatch.setattr(torch, "compile", compile_model if compile_available else None)
    monkeypatch.setattr(vcl, "train_embedder_vpnca", train)

    def factory():
        return nn.Linear(2, 2)

    for seed in (42, 43):
        cfg = vcl.VCLConfig(device="cuda", compile_backbone=True, seed=seed, local_loss="vpnca",
                            num_clients=3, embed_dim=2, quiet=True)
        vcl._train_client_backbones(cfg, factory, factory, [None] * 3, [None] * 3, [np.ones(2)] * 3, 2, {})
        raw = trained[0][0]
        expected = raw.forward if compile_available else None
        assert trained == [(raw, expected)] * 3
        trained.clear()
    assert len(compiles) == (2 if compile_available else 0)
    if compile_available:
        assert compiles[0][0] is not compiles[1][0]
        assert all(options == {"mode": "default", "dynamic": True} for _, options in compiles)


def test_compile_option_defaults_serialization_and_resume(tmp_path):
    parser = build_parser()
    for flags, expected in (([], False), (["--compile-backbone"], True), (["--no-compile-backbone"], False)):
        cfg = build_config_from_args(parser.parse_args(flags))
        assert cfg.compile_backbone is cfg.to_dict()["compile_backbone"] is expected
    for config in ({}, {"compile_backbone": False}):
        (tmp_path / "seed_42.json").write_text(json.dumps({"config": config}), encoding="utf-8")
        with pytest.raises(ValueError, match="resume config mismatch for compile_backbone"):
            runner.main(["--seeds", "42", "--compile-backbone", "--output-dir", str(tmp_path)])


@pytest.fixture
def tensorboard_recording(monkeypatch):
    import sys
    from types import SimpleNamespace

    writers = []

    class RecordingWriter:
        def __init__(self, log_dir):
            self.logdir = Path(log_dir)
            self.logdir.mkdir(parents=True, exist_ok=True)
            (self.logdir / "events.out.tfevents.current").write_text("current", encoding="utf-8")
            self.scalars = {}
            self.flushes = []
            self.text = []
            self.hparams = []
            self.closed = False
            writers.append(self)

        def add_scalar(self, tag, value, step):
            self.scalars.setdefault(tag, []).append((step, value))

        def add_text(self, *args):
            self.text.append(args)

        def add_hparams(self, hparams, metrics, *, run_name):
            self.hparams.append((hparams, metrics, run_name))

        def flush(self):
            self.flushes.append(sum(map(len, self.scalars.values())))

        def close(self):
            self.closed = True

    module = SimpleNamespace(SummaryWriter=RecordingWriter)
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", module)
    return module, writers


@pytest.mark.parametrize("local_loss,fit_mode,fast_gpu,val_every,val_steps", [
    ("ce", "moments_full", False, 2, [2, 3]),
    ("vpnca", "vpnca_full", True, None, [3]),
])
def test_tensorboard_training_parity_and_logging_contract(
    tmp_path, monkeypatch, tensorboard_recording, local_loss, fit_mode, fast_gpu, val_every, val_steps,
):
    class ToyImages(TensorDataset):
        @property
        def labels(self):
            return self.tensors[1].numpy()

    labels = torch.arange(48) % 4
    dataset = ToyImages(torch.randn(48, 3, 4, 4), labels)
    monkeypatch.setattr(vcl, "build_medmnist", lambda *_a, **_kw: (dataset, dataset, dataset, labels.numpy(), 3, 4))
    models = []
    original_head = vcl.make_head

    def backbone(*_args, **_kwargs):
        model = nn.Sequential(nn.Flatten(), nn.Linear(48, 4), nn.Dropout(.2))
        models.append(model)
        return model

    def head(*args, **kwargs):
        model = original_head(*args, **kwargs)
        models.append(model)
        return model

    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", backbone)
    monkeypatch.setattr(vcl, "make_head", head)
    config = vcl.VCLConfig(
        device="cpu", seed=7, num_clients=2, num_tasks=2, embed_dim=4, batch_size=8,
        epochs_emb=3, head_epochs=2, per_class_synth=8, replay_per_old_class=8,
        local_loss=local_loss, fit_mode=fit_mode, fast_gpu=fast_gpu, val_every=val_every,
        vpnca_post_steps=2, quiet=True,
    )
    results, snapshots, rng = [], [], []
    for logdir in (None, str(tmp_path)):
        models.clear()
        config.tb_logdir = logdir
        results.append(vcl.main(config))
        snapshots.append([{key: value.numpy().tobytes() for key, value in model.state_dict().items()}
                          for model in models])
        rng.append(torch.random.get_rng_state())

    baseline, logged = results
    assert json.dumps(baseline, sort_keys=True) == json.dumps(logged, sort_keys=True)
    assert snapshots[0] and snapshots[0] == snapshots[1]
    assert torch.equal(*rng)
    writer, = tensorboard_recording[1]
    assert writer.logdir == tmp_path / "seed_7"
    assert writer.closed
    assert writer.text == [("config/json", json.dumps(config.to_dict(), indent=2, sort_keys=True), 0)]
    expected_steps = {
        "oneshot/head_loss": [1, 2],
        "oneshot/test_acc": [0],
        "oneshot/test_loss": [0],
    }
    for client in range(2):
        expected_steps[f"local/client_{client}/train_loss"] = [1, 2, 3]
        expected_steps[f"local/client_{client}/val_loss"] = val_steps
    assert writer.scalars["oneshot/test_acc"] == [(0, logged["one_shot_test_acc"])]
    assert writer.scalars["oneshot/test_loss"] == [(0, logged["one_shot_test_loss"])]
    final_metrics = {"overall_test_acc": logged["overall_test_acc"], "communication_rounds": 1}
    for mode in ("class_il", "task_il"):
        matrix = logged[f"{mode}_acc_matrix"]
        for task in range(2):
            tag = f"cl/{mode}_task_{task}_acc"
            expected_steps[tag] = list(range(task, 2))
            assert writer.scalars[tag] == [(step, matrix[step][task]) for step in range(task, 2)]
        mean_tag = f"cl/{mode}_seen_mean_acc"
        expected_steps[mean_tag] = [0, 1]
        assert [value for _, value in writer.scalars[mean_tag]] == pytest.approx(
            [np.mean(row[:step + 1]) for step, row in enumerate(matrix)]
        )
        for metric in ("avg_acc", "avg_forgetting"):
            final_metrics[f"{mode}_{metric}"] = logged[mode][metric]
    for metric, value in final_metrics.items():
        tag = f"summary/{metric}"
        expected_steps[tag] = [1]
        assert writer.scalars[tag] == [(1, value)]
    assert {tag: [step for step, _ in series] for tag, series in writer.scalars.items()} == expected_steps
    total = 0
    flushed = []
    for epoch in [1, 2, 3] * 2:
        total += 1 + (epoch in val_steps)
        flushed.append(total)
    assert writer.flushes == [*flushed, total + 1, total + 2, total + 8, total + 14]
    (hparams, metrics, run_name), = writer.hparams
    assert run_name == "." and hparams["seed"] == 7
    assert all(type(value) in (str, bool, int, float) for value in hparams.values())
    assert metrics == {f"hparam/{metric}": value for metric, value in final_metrics.items()}


def test_tensorboard_cli_resume_and_event_cleanup(tmp_path, tensorboard_recording):
    output = tmp_path / "results"
    logdir = tmp_path / "logs"
    seed_dir = logdir / "seed_42"
    seed_dir.mkdir(parents=True)
    stale = seed_dir / "events.out.tfevents.old"
    stale.write_text("old", encoding="utf-8")
    unrelated = seed_dir / "keep.txt"
    unrelated.write_text("unrelated", encoding="utf-8")
    other_seed = logdir / "seed_43"
    other_seed.mkdir()
    other_event = other_seed / stale.name
    other_event.write_text("other seed", encoding="utf-8")
    cli = ["--quiet", "--seeds", "42", "--output-dir", str(output)]
    enabled = [*cli, "--tb-logdir", str(logdir)]
    parser = build_parser()
    assert build_config_from_args(parser.parse_args(cli)).tb_logdir is None
    assert build_config_from_args(parser.parse_args(enabled)).tb_logdir == str(logdir)

    def training(cfg):
        return {"seed": cfg.seed, "preset": cfg.preset, "config": cfg.to_dict()}

    runner.run_seeds(parser.parse_args(cli), runner_fn=training)
    seed_json = output / "seed_42.json"
    before = seed_json.read_bytes(), seed_json.stat().st_mtime_ns, stale.stat().st_mtime_ns
    runner.run_seeds(parser.parse_args(enabled), runner_fn=lambda _cfg: pytest.fail("unexpected training"))
    assert (seed_json.read_bytes(), seed_json.stat().st_mtime_ns, stale.stat().st_mtime_ns) == before
    assert not tensorboard_recording[1]

    runner.run_seeds(parser.parse_args([*enabled, "--no-resume"]), runner_fn=training)
    writer, = tensorboard_recording[1]
    assert writer.closed and not stale.exists()
    assert unrelated.read_text(encoding="utf-8") == "unrelated"
    assert other_event.read_text(encoding="utf-8") == "other seed"
    saved = json.loads(seed_json.read_bytes())
    assert "tb_logdir" not in saved["config"]
    assert writer.scalars == {"system/seed_duration_sec": [(0, saved["duration_sec"])]}
    current = seed_dir / "events.out.tfevents.current"
    before = seed_json.read_bytes(), seed_json.stat().st_mtime_ns, current.stat().st_mtime_ns
    runner.run_seeds(parser.parse_args(cli), runner_fn=lambda _cfg: pytest.fail("unexpected training"))
    assert (seed_json.read_bytes(), seed_json.stat().st_mtime_ns, current.stat().st_mtime_ns) == before


def test_tensorboard_import_and_writer_failures(tmp_path, monkeypatch, tensorboard_recording):
    import sys

    module, writers = tensorboard_recording
    cfg = vcl.VCLConfig(device="cpu")
    seed_dir = tmp_path / "seed_42"
    seed_dir.mkdir()
    stale = seed_dir / "events.out.tfevents.old"
    stale.write_text("old", encoding="utf-8")

    with monkeypatch.context() as missing:
        missing.setitem(sys.modules, "torch.utils.tensorboard", None)
        with vcl.tensorboard_writer(cfg) as writer:
            assert writer is None
        cfg.tb_logdir = str(tmp_path)
        with pytest.raises(ImportError, match="pip install tensorboard"), vcl.tensorboard_writer(cfg):
            pytest.fail("missing TensorBoard was accepted")
    assert stale.read_text(encoding="utf-8") == "old"

    def fail_init(**_kwargs):
        raise OSError("writer setup failed")

    with monkeypatch.context() as broken:
        broken.setattr(module, "SummaryWriter", fail_init)
        with pytest.raises(OSError, match="writer setup failed"), vcl.tensorboard_writer(cfg):
            pytest.fail("broken writer was accepted")
    assert stale.read_text(encoding="utf-8") == "old"

    with pytest.raises(RuntimeError, match="training failed"), vcl.tensorboard_writer(cfg):
        raise RuntimeError("training failed")
    writer, = writers
    assert writer.closed and not stale.exists()


def test_tensorboard_cli_cuda_peak_memory(tmp_path, monkeypatch, tensorboard_recording):
    calls = []

    def reset(device):
        calls.append(("reset", device))

    def allocated(device):
        calls.append(("allocated", device))
        return 34 * 1024**2

    def training(cfg):
        calls.append(("train", cfg.device))
        return {"seed": cfg.seed, "preset": cfg.preset, "config": cfg.to_dict()}

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", allocated)
    build_config = runner.build_config_from_args

    def cuda_config(args, seed):
        cfg = build_config(args, seed=seed)
        cfg.device = "cuda"
        return cfg

    monkeypatch.setattr(runner, "build_config_from_args", cuda_config)
    args = build_parser().parse_args([
        "--quiet", "--seeds", "42", "--output-dir", str(tmp_path / "output"),
        "--tb-logdir", str(tmp_path / "logs"),
    ])
    runner.run_seeds(args, runner_fn=training)
    writer, = tensorboard_recording[1]
    assert calls == [("reset", "cuda"), ("train", "cuda"), ("allocated", "cuda")]
    assert writer.scalars["system/peak_vram_mb"] == [(0, 34)]



@pytest.mark.parametrize("fed_mode,local_loss,fit_mode", [
    ("no_fedavg_drift", "ce", "local_vpnca"),
    ("frozen_shared", "vpnca", "local_vpnca"),
    ("fedavg", "vpnca", "local_vpnca"),
    ("no_fedavg_drift", "vpnca", "vpnca_full"),
])
def test_k1_invalid_local_vpnca_combinations(fed_mode, local_loss, fit_mode):
    flags = ["--fed-mode", fed_mode, "--local-loss", local_loss, "--fit-mode", fit_mode]
    with pytest.raises(ValueError, match="local_vpnca"):
        build_config_from_args(build_parser().parse_args(flags))
    with pytest.raises(ValueError, match="local_vpnca"):
        vcl.main(vcl.VCLConfig(fed_mode=fed_mode, local_loss=local_loss, fit_mode=fit_mode))


@pytest.fixture
def k1_data(monkeypatch):
    class ToyImages(TensorDataset):
        @property
        def labels(self):
            return self.tensors[1].numpy()

    class FixedClients:
        def __init__(self, *_args, **_kwargs):
            pass

        def load_partition(self, cid):
            return list(range(4 * cid, 4 * (cid + 1)))

    labels = torch.tensor([
        0, 0, 1, 1,
        0, 0, 1, 1,
        0, 0, 2, 2,
        0, 0, 3, 3,
        0, 0, 0, 0,
    ])
    dataset = ToyImages(torch.randn(20, 3, 4, 4), labels)
    monkeypatch.setattr(vcl, "build_medmnist", lambda *_a, **_kw: (dataset, dataset, dataset, labels.numpy(), 3, 4))
    monkeypatch.setattr(vcl, "IIDUniformPartitioner", FixedClients)
    return labels


def test_k1_frozen_reads_complete_subsets_and_fits_full_cholesky(
    tmp_path, monkeypatch, capsys, tensorboard_recording, k1_data,
):
    models, snapshots, fitted, evaluated = [], [], [], []
    collect = vcl.collect_embeddings
    continual = vcl.run_continual_shared_head
    backward = torch.Tensor.backward

    def backbone(*_args, **_kwargs):
        model = nn.Sequential(nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(48, 2))
        models.append(model)
        snapshots.append(vcl._backbone_snapshot(model))
        return model

    def check_frozen(model):
        assert model is models[0]
        assert not model.training
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        for key, tensor in model.state_dict().items():
            assert tensor.detach().numpy().tobytes() == snapshots[0][key].numpy().tobytes()

    def read_embeddings(model, *args, **kwargs):
        check_frozen(model)
        return collect(model, *args, **kwargs)

    def assert_no_backbone_backward(loss, *args, **kwargs):
        check_frozen(models[0])
        return backward(loss, *args, **kwargs)

    def fit(z, labels, classes, **options):
        cid = len(fitted)
        assert torch.equal(labels, k1_data[cid * 4:(cid + 1) * 4])
        assert torch.allclose(z.norm(dim=1), torch.ones(len(z)))
        assert options["mc_samples"] == 5 and options["prior_std"] == 0.0625
        assert options["init_sigma"] == 0.05 and options["steps"] == 200 and options["lr"] == 0.01
        mu, cholesky = fit_feature_gaussians_vpnca_full(z, labels, classes, **options)
        fitted.append((mu, cholesky))
        present = cholesky[labels.unique()]
        assert torch.equal(present, present.tril())
        assert (present.diagonal(dim1=-2, dim2=-1) > 0).all()
        return mu, cholesky

    def run_cl(**kwargs):
        check_frozen(kwargs["global_backbone"])
        assert kwargs["client_gauss"] is None
        assert [sum(count for _, _, count in uploads) for uploads in kwargs["agg"].values()] == [12, 4, 2, 2]
        evaluated.append(True)
        return continual(**kwargs)

    def unexpected(*_args, **_kwargs):
        pytest.fail("Frozen mode trained or uploaded a backbone")

    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", backbone)
    monkeypatch.setattr(vcl, "collect_embeddings", read_embeddings)
    monkeypatch.setattr(vcl, "fit_feature_gaussians_vpnca_full", fit)
    monkeypatch.setattr(torch.Tensor, "backward", assert_no_backbone_backward)
    monkeypatch.setattr(vcl, "run_continual_shared_head", run_cl)
    for name in ("train_embedder_ce", "train_embedder_vpnca", "_load_fedavg"):
        monkeypatch.setattr(vcl, name, unexpected)

    cfg = vcl.VCLConfig(
        fed_mode="frozen_shared", local_loss="vpnca", fit_mode="vpnca_full", num_clients=5,
        device="cpu", embed_dim=2, head_epochs=1, num_tasks=4, batch_size=4, vpnca_prior_std=0.0625,
        per_class_synth=4, replay_per_old_class=4, quiet=True, progress_events=True,
        tb_logdir=str(tmp_path), fast_gpu=True, compile_backbone=True,
    )
    result = vcl.main(cfg)
    assert result["config"]["fed_mode"] == "frozen_shared"
    assert result.get("k1_drift_diagnostics") is None
    assert len(models) == 1 and len(fitted) == 5 and evaluated == [True]
    check_frozen(models[0])
    assert result["task_splits"] == [[0], [1], [2], [3]]
    assert math.isfinite(result["class_il"]["avg_acc"])
    events = [json.loads(line.removeprefix("@@PROGRESS "))["event"]
              for line in capsys.readouterr().out.splitlines()]
    assert events == ["gaussians", "oneshot_head", *["cl_task"] * 4]
    writer, = tensorboard_recording[1]
    assert {tag.split("/")[0] for tag in writer.scalars} == {"oneshot", "cl", "summary"}
    assert writer.text[0][0] == "config/json"
    assert writer.hparams[0][0]["fed_mode"] == "frozen_shared"


def test_k1_drift_independent_local_exports_and_parameter_diagnostics(
    tmp_path, monkeypatch, tensorboard_recording, k1_data,
):
    class ToyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([1., 2.]))
            self.bn = nn.BatchNorm2d(3)

        def forward(self, x):
            return self.bn(x).mean((2, 3))[:, :2] * self.weight

    models, trained, exports, eval_weights, accuracies, primary_rng = [], [], [], [], [], []
    vectors = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.], [1., 0.]])
    evaluate = vcl._evaluate_one_shot
    continual = vcl.run_continual_shared_head
    export = VariationalProxyNCA.export_gaussians

    def backbone(*_args, **_kwargs):
        model = ToyBackbone()
        models.append(model)
        return model

    def train(model, proxy, _train, _val, classes, n_samples, **options):
        cid = len(trained)
        assert options["epochs"] == 50 and options["training_forward"] is None
        assert np.array_equal(classes, k1_data[cid * 4:(cid + 1) * 4].unique().numpy())
        assert n_samples == 4
        assert torch.equal(model.weight, torch.tensor([1., 2.]))
        assert torch.equal(model.bn.running_mean, torch.zeros(3))
        assert all(p.grad is None for p in model.parameters())
        with torch.no_grad():
            model.weight.add_((cid + 1) * torch.tensor([3., 4.]))
            model.bn.running_mean.fill_(1000 * (cid + 1))
            proxy.mu[0].copy_(vectors[cid])
            proxy.mu[1:].fill_(1.)
        trained.append(proxy)

    def export_local(proxy, classes):
        assert proxy is trained[len(exports)]
        result = export(proxy, classes)
        exports.append(result)
        return result

    def one_shot(model, head, loader, cfg):
        eval_weights.append((model.weight.tolist(), model.bn.running_mean.tolist()))
        metrics = evaluate(model, head, loader, cfg)
        with torch.no_grad():
            images, labels = loader.dataset.tensors
            predictions = head(F.normalize(model(images), dim=1)).argmax(dim=1)
            accuracy = 100 * int((predictions == labels).sum()) / len(labels)
        assert metrics[0] == accuracy
        accuracies.append(accuracy)
        return metrics

    def run_cl(**kwargs):
        model = kwargs["global_backbone"]
        eval_weights.append((model.weight.tolist(), model.bn.running_mean.tolist()))
        assert kwargs["client_gauss"] is None
        for c, uploads in kwargs["agg"].items():
            expected = []
            for cid, (mu, cholesky) in enumerate(exports):
                count = (k1_data[cid * 4:(cid + 1) * 4] == c).sum().item()
                if count:
                    expected.append((mu[c], cholesky[c], count))
            for (mu, cholesky, n), (want_mu, want_l, want_n) in zip(uploads, expected, strict=True):
                assert torch.equal(mu, want_mu) and torch.equal(cholesky, want_l) and n == want_n
        result = continual(**kwargs)
        primary_rng.append(torch.random.get_rng_state())
        return result

    def unexpected(*_args, **_kwargs):
        pytest.fail("Drift mode averaged the backbone, post-fit proxies or compiled on CPU")

    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", backbone)
    monkeypatch.setattr(vcl, "train_embedder_vpnca", train)
    monkeypatch.setattr(VariationalProxyNCA, "export_gaussians", export_local)
    monkeypatch.setattr(vcl, "_evaluate_one_shot", one_shot)
    monkeypatch.setattr(vcl, "run_continual_shared_head", run_cl)
    monkeypatch.setattr(vcl, "_load_fedavg", unexpected)
    monkeypatch.setattr(vcl, "fit_feature_gaussians_vpnca_full", unexpected)
    monkeypatch.setattr(torch, "compile", unexpected)
    cfg = vcl.VCLConfig(
        fed_mode="no_fedavg_drift", local_loss="vpnca", fit_mode="local_vpnca", num_clients=5,
        device="cpu", embed_dim=2, head_epochs=1, num_tasks=4, batch_size=4,
        per_class_synth=4, replay_per_old_class=4, quiet=True,
        tb_logdir=str(tmp_path), fast_gpu=True, compile_backbone=True,
    )
    result = vcl.main(cfg)
    assert len(models) == 1 and len(set(trained)) == len(exports) == 5
    assert eval_weights == [([1., 2.], [0.] * 3)] * 2 + [([4., 6.], [1000.] * 3)]
    assert models[0].weight.tolist() == [1., 2.]
    diagnostics = result["k1_drift_diagnostics"]
    assert set(diagnostics) == {
        "client0_backbone_one_shot_acc", "mean_pairwise_mu_cosine",
        "mean_backbone_l2_drift", "mean_pairwise_backbone_l2",
    }
    assert result["one_shot_test_acc"] == accuracies[0]
    assert diagnostics["client0_backbone_one_shot_acc"] == accuracies[1]
    assert torch.equal(torch.random.get_rng_state(), primary_rng[0])
    # Class 0 contributes 10 pairs whose cosines sum to -2, and class 1 contributes one +1 pair.
    assert diagnostics["mean_pairwise_mu_cosine"] == pytest.approx(-1 / 11)
    assert diagnostics["mean_backbone_l2_drift"] == 15.0
    assert diagnostics["mean_pairwise_backbone_l2"] == 10.0
    writer, = tensorboard_recording[1]
    assert {tag: series for tag, series in writer.scalars.items() if tag.startswith("k1_drift/")} == {
        f"k1_drift/{key}": [(0, value)] for key, value in diagnostics.items()
    }


def test_k1_drift_cuda_compile_reuses_one_wrapper_and_no_shared_classes(monkeypatch):
    model = nn.Linear(2, 2)
    nn.init.zeros_(model.weight)
    init_state = vcl._backbone_snapshot(model)
    compiled, trained, parameters = [], [], []
    agg = {}

    def compile_model(backbone, **options):
        assert backbone is model
        compiled.append(options)
        return model.forward

    def train(backbone, proxy, _train, _val, _classes, _n_samples, *, training_forward, **_options):
        assert training_forward == model.forward
        assert torch.equal(backbone.weight, init_state["weight"])
        with torch.no_grad():
            backbone.weight.add_(len(trained) + 1)
        trained.append(proxy)

    def upload(cid, backbone, gaussians):
        mu, L = gaussians
        agg[cid] = [(mu[cid], L[cid], 1)]
        parameters.append(vcl._parameter_vector(backbone))

    monkeypatch.setattr(torch, "compile", compile_model)
    monkeypatch.setattr(vcl, "train_embedder_vpnca", train)
    cfg = vcl.VCLConfig(
        device="cuda", compile_backbone=True, local_loss="vpnca", embed_dim=2, num_clients=2,
        fed_mode="no_fedavg_drift", fit_mode="local_vpnca", quiet=True,
    )
    initial_parameters = vcl._parameter_vector(model)
    assert vcl._train_client_backbones(
        cfg, None, None, [None] * 2, [None] * 2, [np.array([1, 0]), np.array([0, 1])], 2, {},
        shared_init=(model, init_state), record_local=upload,
    ) is None
    assert compiled == [{"mode": "default", "dynamic": True}] and len(set(trained)) == 2
    assert vcl._drift_diagnostics(agg, initial_parameters, parameters) == {
        "mean_pairwise_mu_cosine": None,
        "mean_backbone_l2_drift": 3.0,
        "mean_pairwise_backbone_l2": 2.0,
    }


def test_k1_cli_fed_mode_defaults_and_resume(tmp_path):
    parser = build_parser()
    assert build_config_from_args(parser.parse_args([])).to_dict()["fed_mode"] == "fedavg"
    flags = ["--fed-mode", "frozen_shared", "--local-loss", "vpnca", "--fit-mode", "vpnca_full"]
    cfg = build_config_from_args(parser.parse_args(flags))
    assert cfg.to_dict()["fed_mode"] == "frozen_shared"
    for saved in ({}, {"fed_mode": "no_fedavg_drift"}):
        (tmp_path / "seed_42.json").write_text(json.dumps({"config": saved}), encoding="utf-8")
        with pytest.raises(ValueError, match="resume config mismatch for fed_mode"):
            runner.main([*flags, "--seeds", "42", "--output-dir", str(tmp_path)])



@pytest.mark.parametrize(
    "local_loss,fit_mode,fast_gpu",
    [("ce", "moments_full", False), ("vpnca", "vpnca_full", True)],
)
def test_k5_strict_rounds_freeze_backbone_and_keep_future_data_out(
    monkeypatch, tensorboard_recording, tmp_path, local_loss, fit_mode, fast_gpu,
):
    class ToyBackbone(nn.Sequential):
        def __init__(self, dim, *_args, **_kwargs):
            super().__init__(nn.Conv2d(3, dim, 1), nn.BatchNorm2d(dim), nn.AdaptiveAvgPool2d(1), nn.Flatten())

    class FixedClients:
        def __init__(self, labels, num_clients, alpha, *, min_size, seed, fix_dirichlet):
            assert (num_clients, alpha, fix_dirichlet) == (5, 0.3, True)

        def load_partition(self, cid):
            return partitions[cid]

    labels = torch.tensor([
        0, 1, 0, 1, 2, 2, 3, 4,
        0, 0, 0, 1, 4, 4, 5, 6,
        2, 2, 3, 3, 4, 5, 6, 7,
        0, 1, 1, 1, 2, 6, 6, 7,
        0, 0, 0, 1, 3, 5, 7, 7,
    ])
    partitions = [list(range(start, start + 8)) for start in range(0, len(labels), 8)]
    images = torch.randn(40, 3, 4, 4)
    images[:, 0, 0, 0] = torch.arange(len(labels))
    dataset = TensorDataset(images, labels)
    dataset.labels = labels.numpy()
    monkeypatch.setattr(vcl, "build_medmnist", lambda *_a, **_kw: (dataset, dataset, dataset, labels.numpy(), 3, 8))
    monkeypatch.setattr(vcl, "DirichletPartitioner", FixedClients)
    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", ToyBackbone)

    batches = {"train": [], "val": []}
    train = vcl._train_embedder

    def record_local(backbone, classifier, tr, va, train_loss, val_loss, *options, **kwargs):
        if local_loss == "ce":
            assert classifier.fc.out_features == 2

        def record(loss, role):
            def wrapped(z, y):
                batches[role].extend(y.tolist())
                assert set(y.tolist()) <= {0, 1}
                return loss(z, y)
            return wrapped

        return train(backbone, classifier, tr, va, record(train_loss, "train"), record(val_loss, "val"),
                     *options, **kwargs)

    monkeypatch.setattr(vcl, "_train_embedder", record_local)
    if local_loss == "vpnca":
        train_proxy = vcl.train_embedder_vpnca

        def record_proxy(backbone, proxy, tr, va, present, count, **kwargs):
            assert set(present) <= {0, 1}
            assert proxy.mu.shape[0] == 2
            return train_proxy(backbone, proxy, tr, va, present, count, **kwargs)

        monkeypatch.setattr(vcl, "train_embedder_vpnca", record_proxy)

    average = vcl._load_fedavg
    snapshot = {}
    frozen = []

    def record_average(backbone, states, device):
        assert len(states) == 4
        average(backbone, states, device)
        frozen.append(backbone)
        snapshot.update(vcl._backbone_snapshot(backbone))

    def assert_frozen(backbone):
        assert backbone is frozen[0]
        assert not backbone.training and all(not p.requires_grad for p in backbone.parameters())
        for key, tensor in backbone.state_dict().items():
            assert torch.equal(tensor, snapshot[key]), key

    monkeypatch.setattr(vcl, "_load_fedavg", record_average)
    collect = vcl.collect_embeddings
    passed_indices = []

    def record_embeddings(backbone, loader, **kwargs):
        assert_frozen(backbone)
        if kwargs.get("resident"):
            return collect(backbone, loader, **kwargs)
        materialized = list(loader)
        indices = torch.cat([x[:, 0, 0, 0].long() for x, _ in materialized])
        passed_indices.append(indices.tolist())
        features, targets = collect(backbone, materialized, **kwargs)
        assert torch.allclose(features.norm(dim=1), torch.ones(len(indices)))
        assert torch.equal(targets, labels[indices])
        return features, targets

    monkeypatch.setattr(vcl, "collect_embeddings", record_embeddings)
    upload = vcl._upload_task_features
    initialize = vcl._initialize_task_rows
    teachers = []
    make_head = vcl.make_head
    original_prior = vcl._mixed_class_prior
    expected_priors = []
    consumed_priors = []

    def record_head(*args, **kwargs):
        head = make_head(*args, **kwargs)

        def record_teacher(_module, _incompatible):
            teachers.append(deepcopy(head.state_dict()))

        head.register_load_state_dict_post_hook(record_teacher)
        return head

    def inspect_upload(cfg, backbone, agg, seen_counts, *args):
        task, classes, _ = args[-3:]
        assert seen_counts.dtype == np.int64
        assert all(not agg[c] for c in range(classes[0], 8))
        seen_counts[classes[0]:] = 0
        expected_past = np.bincount(labels[labels < classes[0]].numpy(), minlength=8)[:classes[0]]
        np.testing.assert_array_equal(seen_counts[:classes[0]], expected_past)
        start = len(passed_indices)
        result = upload(cfg, backbone, agg, seen_counts, *args)
        expected_indices = [[i for i in part if labels[i].item() in classes] for part in partitions]
        assert passed_indices[start:] == [part for part in expected_indices if part]
        assert all(not agg[c] for c in range(classes[-1] + 1, 8))
        for c in classes:
            assert seen_counts[c] == (labels == c).sum().item()
            assert all(mu.device.type == L.device.type == "cpu" and n > 0 for mu, L, n in agg[c])
        expected_priors.append(original_prior(seen_counts[classes], cfg))
        if task > 0:
            expected_priors.append(original_prior(expected_past, cfg))
        if task == 3:
            expected_priors.append(original_prior(seen_counts, cfg))
        # Disturb future counts before either subset prior is calculated.
        seen_counts[classes[-1] + 1:] = 100_000 + task
        assert_frozen(backbone)
        return result

    def inspect_initialization(head, agg, classes):
        before = deepcopy(head.state_dict())
        if classes[0]:
            assert all(torch.equal(value, teachers[-1][name]) for name, value in before.items())
        guarded = {c: agg[c] for c in classes}
        initialize(head, guarded, classes)
        for name, tensor in head.state_dict().items():
            unchanged = [c for c in range(8) if c not in classes]
            assert torch.equal(tensor[unchanged], before[name][unchanged])
        layer = head.fc if hasattr(head, "fc") else head
        for c in classes:
            mean = torch.stack([mu for mu, _, _ in agg[c]]).mean(dim=0)
            assert torch.equal(layer.weight[c], F.normalize(mean, dim=0))
            assert layer.bias[c].item() == 0

    def record_prior(counts, cfg):
        prior = original_prior(counts, cfg)
        consumed_priors.append(prior)
        return prior

    monkeypatch.setattr(vcl, "make_head", record_head)
    monkeypatch.setattr(vcl, "_initialize_task_rows", inspect_initialization)
    monkeypatch.setattr(vcl, "_upload_task_features", inspect_upload)
    monkeypatch.setattr(vcl, "_mixed_class_prior", record_prior)
    one_shot = vcl._fit_and_evaluate_one_shot
    pre_one_shot_rng = []

    def record_one_shot(*args, **kwargs):
        assert len(teachers) == 3 and len(consumed_priors) == 8
        pre_one_shot_rng.append(torch.get_rng_state())
        return one_shot(*args, **kwargs)

    monkeypatch.setattr(vcl, "_fit_and_evaluate_one_shot", record_one_shot)
    cfg = vcl.VCLConfig.from_preset(
        "fixed", cl_protocol="strict_no_leak", num_clients=5, alpha=0.3, num_tasks=4, partition_mode="dirichlet",
        local_loss=local_loss, fit_mode=fit_mode, kd_seen_only=False, fast_gpu=fast_gpu,
        compile_backbone=True, val_every=0, epochs_emb=2, head_epochs=1, vpnca_post_steps=2,
        embed_dim=4, batch_size=3, per_class_synth=8, replay_per_old_class=8,
        use_cosine_head=False, quiet=True, tb_logdir=str(tmp_path), device="cpu",
    )
    result = vcl.main(cfg)
    assert torch.equal(torch.get_rng_state(), pre_one_shot_rng[0])
    assert len(consumed_priors) == len(expected_priors)
    assert all(torch.equal(actual, expected) for actual, expected in zip(consumed_priors, expected_priors, strict=True))
    assert len(batches["train"]) == 2 * len(batches["val"]) == 32
    assert set(batches["val"]) == {0, 1}
    assert_frozen(frozen[0])
    protocol = result["k5_protocol"]
    assert result["communication_rounds"] == protocol["communication_rounds"] == 4
    assert protocol["backbone_train_classes"] == [0, 1]
    assert protocol["round0_participating_clients"] == [0, 1, 3, 4]
    for task, round_record in enumerate(protocol["task_upload_rounds"]):
        classes = [2 * task, 2 * task + 1]
        active_classes = [set(labels[part].tolist()).intersection(classes) for part in partitions]
        assert round_record == {
            "round": task + 1, "task": task, "classes": classes,
            "participating_clients": [i for i, present in enumerate(active_classes) if present],
            "num_uploads": sum(map(len, active_classes)),
        }
    writer = tensorboard_recording[1][0]
    assert writer.scalars["summary/communication_rounds"] == [(3, 4)]
    assert "local/client_2/train_loss" not in writer.scalars
    assert writer.scalars["local/client_3/val_loss"][0][0] == 2


@pytest.mark.parametrize("overrides,match", [
    ({"cl_protocol": "unknown"}, "Unknown cl_protocol"),
    ({"cl_protocol": "strict_no_leak", "fed_mode": "frozen_shared"}, "requires fed_mode"),
    ({"cl_protocol": "strict_no_leak", "fit_mode": "local_vpnca"}, "does not support fit_mode"),
])
def test_k5_invalid_configuration(overrides, match):
    with pytest.raises(ValueError, match=match):
        vcl.VCLConfig.from_preset("fixed", **overrides)
    with pytest.raises(ValueError, match=match):
        vcl.main(vcl.VCLConfig(**overrides))


def test_k5_requires_at_least_one_task0_client(monkeypatch):
    empty = torch.tensor([2, 3])
    dataset = TensorDataset(torch.zeros(2, 3, 4, 4), empty)
    dataset.labels = empty.numpy()
    monkeypatch.setattr(vcl, "build_medmnist", lambda *_a, **_kw: (dataset, dataset, dataset, empty.numpy(), 3, 4))
    cfg = vcl.VCLConfig.from_preset(
        "fixed", partition_mode="iid_uniform", num_clients=1, num_tasks=2, cl_protocol="strict_no_leak",
    )
    with pytest.raises(RuntimeError, match="No clients have Task 0"):
        vcl.main(cfg)


def test_k5_standard_communication_round_and_cli_resume(
    monkeypatch, tmp_path, tensorboard_recording, k1_data,
):
    class ToyBackbone(nn.Sequential):
        def __init__(self, dim, *_args, **_kwargs):
            super().__init__(nn.Flatten(), nn.Linear(3 * 4 * 4, dim))

    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", ToyBackbone)
    cfg = vcl.VCLConfig.from_preset(
        "fixed", num_clients=5, partition_mode="iid_uniform", num_tasks=2, device="cpu",
        embed_dim=4, epochs_emb=1, head_epochs=1, per_class_synth=8, replay_per_old_class=8,
        quiet=True, tb_logdir=str(tmp_path),
    )
    result = vcl.main(cfg)
    assert result["communication_rounds"] == 1
    assert result["config"]["cl_protocol"] == "standard"
    assert tensorboard_recording[1][0].scalars["summary/communication_rounds"] == [(1, 1)]

    parser = build_parser()
    args = ["--seeds", "42", "--output-dir", str(tmp_path), "--quiet", "--resume"]
    payload = dict(result, duration_sec=1.0)
    del payload["config"]["cl_protocol"]
    path = tmp_path / "seed_42.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert runner.run_seeds(parser.parse_args(args))["seeds"] == [42]
    with pytest.raises(ValueError, match="resume config mismatch for cl_protocol"):
        runner.run_seeds(parser.parse_args([*args, "--cl-protocol", "strict_no_leak"]))
    payload["config"]["cl_protocol"] = "strict_no_leak"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="resume config mismatch for cl_protocol"):
        runner.run_seeds(parser.parse_args(args))
    with pytest.raises(SystemExit):
        parser.parse_args(["--cl-protocol", "unknown"])


# =========================================================
# Step 3 Lean BloodMNIST Baselines
# =========================================================
baselines = import_module("vcl_fpft.phase2_baselines" if PRIVATE else "phase2_baselines")
baseline_runner = import_module("scripts.run_phase2_baselines" if PRIVATE else "run_phase2_baselines")


def _make_synthetic_dataset(num_samples: int = 48, num_classes: int = 4, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    labels = torch.arange(num_samples) % num_classes
    images = torch.randn(num_samples, 3, 4, 4, generator=gen) + labels.view(-1, 1, 1, 1).float() * 0.5
    ds = TensorDataset(images, labels)
    ds.labels = labels.numpy()
    return ds, labels.numpy()


class _ToyEmbedder(nn.Sequential):
    def __init__(self, dim, *_args, **_kwargs):
        super().__init__(nn.Flatten(), nn.Linear(3 * 4 * 4, dim))


@pytest.mark.parametrize("baseline_name", ["finetune", "lwf"])
def test_step3_finetune_and_lwf_zero_future_leakage_and_kd(monkeypatch, baseline_name):
    train_ds, y_train = _make_synthetic_dataset(48, num_classes=4, seed=11)
    test_ds, _ = _make_synthetic_dataset(24, num_classes=4, seed=12)
    monkeypatch.setattr(vcl, "build_medmnist", lambda *_a, **_kw: (train_ds, test_ds, test_ds, y_train, 3, 4))
    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", _ToyEmbedder)

    seen_batch_labels = []
    future_grad_norms = []
    teachers_seen = []
    orig_train_loop = baselines._train_step_loop

    def spy_train_loop(backbone, head, loader, loss_fn, cfg, **kwargs):
        # Inspect batches and loss_fn teacher / gradients
        task_labels = set()
        for _x, y in loader:
            task_labels.update(y.reshape(-1).tolist())
        seen_batch_labels.append(task_labels)

        # Check closure/defaults for teacher (LwF) and active classes
        closure_vars = {}
        if loss_fn.__closure__:
            for name, cell in zip(loss_fn.__code__.co_freevars, loss_fn.__closure__, strict=True):
                closure_vars[name] = cell.cell_contents
        sig = signature(loss_fn)
        if "teach" in sig.parameters:
            teachers_seen.append(sig.parameters["teach"].default)
        active = sig.parameters["active"].default if "active" in sig.parameters else closure_vars.get("active", [])
        future = [c for c in range(4) if c not in active]
        if future:
            x0, y0 = next(iter(loader))
            head.zero_grad(set_to_none=True)
            logits0 = head(backbone(x0))
            loss0 = loss_fn(x0, y0.reshape(-1).long(), logits0)
            loss0.backward()
            future_grad_norms.append(float(head.fc.weight.grad[future].abs().sum().item()))
            future_grad_norms.append(float(head.fc.bias.grad[future].abs().sum().item()))
            head.zero_grad(set_to_none=True)
            backbone.zero_grad(set_to_none=True)

        return orig_train_loop(backbone, head, loader, loss_fn, cfg, **kwargs)

    monkeypatch.setattr(baselines, "_train_step_loop", spy_train_loop)

    cfg = baselines.BaselineConfig.from_args(
        baseline=baseline_name, num_tasks=2, epochs_emb=1, batch_size=8,
        embed_dim=6, device="cpu", quiet=True,
    )
    result = baselines.main(cfg)

    assert result["communication_rounds"] == 0
    assert result["baseline_info"]["baseline"] == baseline_name
    assert result["baseline_info"]["cl_applicable"] is True
    assert result["baseline_info"]["memory_budget"] == 0
    assert seen_batch_labels == [{0, 1}, {2, 3}]
    assert future_grad_norms and all(g == 0.0 for g in future_grad_norms)

    if baseline_name == "lwf":
        assert teachers_seen[0] is None
        t_backbone, t_head = teachers_seen[1]
        assert not any(p.requires_grad for p in t_backbone.parameters())
        assert not any(p.requires_grad for p in t_head.parameters())
        # Verify KD loss > 0 and finite on Task 1
        x_probe, _y_probe = next(iter(DataLoader(Subset(train_ds, [2, 3]), batch_size=2)))
        with torch.no_grad():
            s_logits = torch.randn(2, 4)
            t_logits = t_head(t_backbone(x_probe))
            T = cfg.distill_t
            kd = (T**2) * F.kl_div(
                F.log_softmax(s_logits[:, [0, 1]] / T, dim=1),
                F.softmax(t_logits[:, [0, 1]] / T, dim=1),
                reduction="batchmean",
            )
            assert math.isfinite(kd.item()) and kd.item() > 0


def test_step3_icarl_herding_memory_budget_and_nme(monkeypatch):
    # Deterministic herding check on synthetic 2D embeddings
    feats = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.9, 0.1],
        [0.1, 0.9],
    ])
    picked = baselines.select_herding_exemplars(feats, 2)
    assert len(picked) == 2 and len(set(picked)) == 2
    # [0.9, 0.1] and [0.1, 0.9] are closer to the symmetric mean after L2 normalization
    assert set(picked) == {2, 3}

    train_ds, y_train = _make_synthetic_dataset(64, num_classes=4, seed=21)
    test_ds, _ = _make_synthetic_dataset(24, num_classes=4, seed=22)
    monkeypatch.setattr(vcl, "build_medmnist", lambda *_a, **_kw: (train_ds, test_ds, test_ds, y_train, 3, 4))
    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", _ToyEmbedder)

    seen_replay_labels = []
    orig_make_loader = baselines._make_subset_loader

    def spy_loader(ds, indices, resident, cfg, *, shuffle=False, balanced=False):
        if indices is not None and shuffle:
            seen_replay_labels.append(set(y_train[indices].tolist()))
        return orig_make_loader(ds, indices, resident, cfg, shuffle=shuffle, balanced=balanced)

    monkeypatch.setattr(baselines, "_make_subset_loader", spy_loader)

    cfg = baselines.BaselineConfig.from_args(
        baseline="icarl", num_tasks=2, epochs_emb=1, batch_size=8,
        embed_dim=6, icarl_memory=12, device="cpu", quiet=True,
    )
    result = baselines.main(cfg)

    # Task 0 trains on {0,1}; Task 1 trains on {2,3} + exemplars from {0,1} (no future classes)
    assert seen_replay_labels[0] == {0, 1}
    assert seen_replay_labels[1] == {0, 1, 2, 3}
    info = result["baseline_info"]
    assert info["baseline"] == "icarl"
    assert info["classifier"] == "nme"
    assert info["memory_budget"] == 12
    assert info["exemplars_per_class_final"] == 3
    assert info["total_exemplars_final"] <= 12
    assert isinstance(info["linear_head_overall_test_acc"], float)
    assert math.isfinite(info["linear_head_overall_test_acc"])
    assert result["communication_rounds"] == 0
    assert len(result["class_il_acc_matrix"]) == 2
    assert len(result["task_il_acc_matrix"]) == 2


def test_step3_fedavg1_averages_backbone_and_head(monkeypatch):
    train_ds, y_train = _make_synthetic_dataset(60, num_classes=4, seed=31)
    test_ds, _ = _make_synthetic_dataset(20, num_classes=4, seed=32)
    monkeypatch.setattr(vcl, "build_medmnist", lambda *_a, **_kw: (train_ds, test_ds, test_ds, y_train, 3, 4))
    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", _ToyEmbedder)

    fedavg_targets = []
    orig_load_fedavg = vcl._load_fedavg

    def spy_load_fedavg(mod, states, device):
        fedavg_targets.append((type(mod).__name__, len(states)))
        return orig_load_fedavg(mod, states, device)

    monkeypatch.setattr(vcl, "_load_fedavg", spy_load_fedavg)

    cfg = baselines.BaselineConfig.from_args(
        baseline="fedavg1", num_clients=3, num_tasks=2, epochs_emb=1, batch_size=10,
        embed_dim=6, min_size=5, device="cpu", quiet=True,
    )
    result = baselines.main(cfg)

    assert fedavg_targets == [("_ToyEmbedder", 3), ("CEClassifier", 3)]
    assert result["communication_rounds"] == 1
    assert result["overall_test_acc"] == result["one_shot_test_acc"]
    assert result["baseline_info"]["setting"] == "federated_1round"
    assert result["baseline_info"]["cl_applicable"] is False


def test_step3_joint_oracle_and_resume_mismatch(monkeypatch, tmp_path):
    train_ds, y_train = _make_synthetic_dataset(48, num_classes=4, seed=41)
    test_ds, _ = _make_synthetic_dataset(20, num_classes=4, seed=42)
    monkeypatch.setattr(vcl, "build_medmnist", lambda *_a, **_kw: (train_ds, test_ds, test_ds, y_train, 3, 4))
    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", _ToyEmbedder)

    seen_classes = set()
    orig_train_loop = baselines._train_step_loop

    def spy_train_loop(backbone, head, loader, loss_fn, cfg, **kwargs):
        for _x, y in loader:
            seen_classes.update(y.reshape(-1).tolist())
        return orig_train_loop(backbone, head, loader, loss_fn, cfg, **kwargs)

    monkeypatch.setattr(baselines, "_train_step_loop", spy_train_loop)

    parser = baseline_runner.build_parser()
    base_args = [
        "--baseline", "joint", "--seeds", "42", "--output-dir", str(tmp_path),
        "--epochs-emb", "1", "--batch-size", "8", "--num-tasks", "2", "--quiet", "--resume",
    ]
    summary = baseline_runner.run_seeds(parser.parse_args(base_args))
    assert seen_classes == {0, 1, 2, 3}
    assert summary["seeds"] == [42]

    seed_payload = json.loads((tmp_path / "seed_42.json").read_text(encoding="utf-8"))
    assert seed_payload["communication_rounds"] == 0
    assert seed_payload["baseline_info"]["cl_applicable"] is False
    assert seed_payload["overall_test_acc"] == seed_payload["one_shot_test_acc"]

    with pytest.raises(ValueError, match="resume config mismatch for baseline"):
        baseline_runner.run_seeds(parser.parse_args([
            "--baseline", "icarl", "--seeds", "42", "--output-dir", str(tmp_path), "--quiet", "--resume",
        ]))
    with pytest.raises(ValueError, match="resume config mismatch for icarl_memory"):
        baseline_runner.run_seeds(parser.parse_args([
            "--baseline", "joint", "--icarl-memory", "100", "--seeds", "42",
            "--output-dir", str(tmp_path), "--quiet", "--resume",
        ]))


def test_step3_linear_eval_matches_unnormalized_backbone_forward():
    class LargeNormBackbone(nn.Module):
        def forward(self, x):
            # Output ||z||_2 = 20 >= 16: x[:, 0, 0, 0] > 0 -> [20, 0, 0, 0], else [0, 20, 0, 0]
            pos = (x[:, 0, 0, 0] > 0).float()
            return torch.stack([20.0 * pos, 20.0 * (1.0 - pos), torch.zeros_like(pos), torch.zeros_like(pos)], dim=1)

    backbone = LargeNormBackbone()
    head = vcl.CEClassifier(4, 2)
    with torch.no_grad():
        head.fc.weight.zero_()
        head.fc.weight[0, 0] = 1.0
        head.fc.weight[1, 1] = 1.0
        head.fc.bias.copy_(torch.tensor([0.0, 4.0]))

    x = torch.cat([torch.ones(4, 3, 2, 2), -torch.ones(4, 3, 2, 2)], dim=0)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    cfg = baselines.BaselineConfig.from_args(baseline="joint", num_tasks=2, batch_size=4, device="cpu", quiet=True)

    with torch.no_grad():
        direct_logits = head(backbone(x))
        # Sanity check: L2-normalizing flips class 0 predictions to class 1 due to bias=4.0
        norm_logits = head(F.normalize(backbone(x), p=2, dim=1))
        assert (norm_logits.argmax(1) == 1).all()
        expected_acc = 100.0 * float((direct_logits.argmax(1) == y).sum().item()) / float(y.numel())
        expected_loss = float(F.cross_entropy(direct_logits, y).item())

    acc, loss = baselines._eval_linear_overall(backbone, head, loader, [0, 1], cfg)
    assert acc == pytest.approx(expected_acc)
    assert loss == pytest.approx(expected_loss)

    cache = baselines._cached_test_embeddings(backbone, loader, cfg)
    assert baselines._eval_linear_on_cache(head, cache, [0], [0, 1], cfg) == pytest.approx(100.0)
    assert baselines._eval_linear_on_cache(head, cache, [1], [0, 1], cfg) == pytest.approx(100.0)

    summary = baselines._non_cl_summary(
        backbone, head, loader, [[0], [1]], 2, cfg,
        communication_rounds=0,
        baseline_info={"baseline": "joint", "setting": "centralized", "cl_applicable": False, "memory_budget": 0},
    )
    assert summary["overall_test_acc"] == pytest.approx(expected_acc)
    assert summary["one_shot_test_loss"] == pytest.approx(expected_loss)
    assert summary["class_il"]["avg_acc"] == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("cid", "feature_shape", "frozen"),
    [
        (0, (1280, 7, 7), True),
        (1, (512, 7, 7), True),
        (2, (128, 56, 56), False),
        (3, (512, 28, 28), False),
        (4, (512, 7, 7), True),
    ],
)
def test_stage3_offline_backbone_matches_224_architecture(cid, feature_shape, frozen):
    mixed = import_module("vcl_fpft.faithful_stage3" if PRIVATE else "faithful_stage3")
    model = mixed.make_backbone(cid, pretrained=False).train()
    norms = [module for module in model.modules() if isinstance(module, nn.BatchNorm2d)]
    assert norms and all(module.training is not frozen for module in norms)
    assert all(parameter.requires_grad is not frozen for norm in norms for parameter in norm.parameters())
    x = torch.rand(2, 3, 224, 224)
    shapes = []
    hook = model.features.register_forward_hook(lambda _m, _x, output: shapes.append(output.shape[1:]))
    before = [norm.num_batches_tracked.clone() for norm in norms]
    with torch.no_grad():
        z = model(x)
    hook.remove()
    assert shapes == [feature_shape]
    assert z.shape == (2, 256)
    torch.testing.assert_close(z.norm(dim=1), torch.ones(2))
    assert all(torch.equal(norm.num_batches_tracked, old + int(not frozen)) for norm, old in zip(norms, before))
    assert model.fc.bias is None and model.neck.elementwise_affine
    model.eval().train()
    assert all(module.training is not frozen for module in norms)
