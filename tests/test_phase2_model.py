"""CPU regression tests for Phase 2 model and CLI behavior."""

import math
from contextlib import nullcontext
from copy import deepcopy
from importlib import import_module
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
