"""CPU tests for full-covariance variational Proxy-NCA."""

import math

import pytest
import torch
from torch import nn
from torch.distributions import MultivariateNormal, kl_divergence
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from run_vcl_fpft import build_config_from_args, build_parser
from VCL_FPFT import (
    MobileNetAttentionEmbedder,
    VariationalProxyNCA,
    fit_feature_gaussians_vpnca_full,
    make_synth_loader_weighted,
    train_embedder_vpnca,
)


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
