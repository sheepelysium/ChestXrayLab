from copy import deepcopy

import pytest
import torch
from peft.tuners.lora import LoraLayer
from peft.tuners.tuners_utils import BaseTuner
from transformers import Dinov2Config, Dinov2Model

from chestxraylab.lora import configure_strategy
from chestxraylab.models import ChestXrayClassifier


HEAD_LR = 0.001
BACKBONE_LR = 0.0001
LEARNING_RATES = [(HEAD_LR, BACKBONE_LR), (0.002, 0.0003)]


@pytest.fixture
def model(request):
    config = Dinov2Config(
        image_size=28,
        patch_size=14,
        num_channels=3,
        hidden_size=16,
        num_hidden_layers=getattr(request, 'param', 1),
        num_attention_heads=2,
        mlp_ratio=2,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        drop_path_rate=0.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield ChestXrayClassifier(Dinov2Model(config))


def _assert_optimizer(optimizer, expected):
    assert isinstance(optimizer, torch.optim.AdamW)
    seen = set()
    for group in optimizer.param_groups:
        assert group['weight_decay'] == 0
        for parameter in group['params']:
            assert id(parameter) not in seen
            seen.add(id(parameter))
            assert id(parameter) in expected
            assert group['lr'] == expected[id(parameter)]
    assert seen == set(expected)


def _assert_trainable(model, expected):
    actual = {id(p) for p in model.parameters() if p.requires_grad}
    assert actual == set(expected)


def _snapshot(model):
    return {
        'modules': tuple(
            (name, id(module), module.training)
            for name, module in model.named_modules()
        ),
        'parameters': tuple(
            (name, id(p), p.requires_grad) for name, p in model.named_parameters()
        ),
        'parameter_versions': tuple(
            (name, id(p), p._version) for name, p in model.named_parameters()
        ),
        'buffer_versions': tuple(
            (name, id(buffer), buffer._version) for name, buffer in model.named_buffers()
        ),
        'backbone_frozen': model.backbone_frozen,
        'state': {name: value.detach().clone() for name, value in model.state_dict().items()},
    }


def _backward(model):
    pixels = torch.linspace(-1.0, 1.0, steps=2 * 3 * 28 * 28).reshape(2, 3, 28, 28)
    model.zero_grad(set_to_none=True)
    logits = model(pixels)
    logits.sum().backward()


def _assert_gradients(parameters):
    for parameter in parameters:
        assert parameter.grad is not None
        assert isinstance(parameter.grad, torch.Tensor)
        assert parameter.grad.shape == parameter.shape


@pytest.mark.parametrize(('head_lr', 'backbone_lr'), LEARNING_RATES)
def test_c1_linear_probe_freezes_backbone_and_updates_only_head(
    model, head_lr, backbone_lr
):
    """驗收標準 1：linear_probe 維持骨幹為 eval，僅以 head_lr 更新分類頭。"""
    head = tuple(model.head.parameters())
    original = tuple(model.backbone.parameters())
    expected = {id(p): head_lr for p in head}
    optimizer = configure_strategy(
        model, 'linear_probe', head_lr=head_lr, backbone_lr=backbone_lr
    )
    assert model.backbone.training is False
    assert all(not module.training for module in model.backbone.modules())
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(not p.requires_grad for p in original)
    assert {id(p) for p in model.head.parameters()} == set(expected)
    model.train()

    assert model.backbone.training is False
    assert all(not module.training for module in model.backbone.modules())
    assert model.head.training is True
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert {id(p) for p in model.head.parameters()} == set(expected)
    assert expected
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)

    _backward(model)
    _assert_gradients(head)
    assert all(p.grad is None for p in original)
    assert all(p.grad is None for p in model.backbone.parameters())


@pytest.mark.parametrize(
    ('head_lr', 'backbone_lr'),
    LEARNING_RATES + [(0.001, 0.000001), (0.001, 0.000999), (0.000002, 0.000001)],
)
def test_c2_full_trains_every_parameter_with_distinct_learning_rates(
    model, head_lr, backbone_lr
):
    """驗收標準 2：full 全參數可訓練，AdamW 依頭與骨幹設定學習率且無重複。"""
    reference = deepcopy(model)
    reference.train()
    _backward(reference)
    used_names = {
        name for name, p in reference.named_parameters() if p.grad is not None
    }
    original_parameters = dict(model.named_parameters())
    head = tuple(model.head.parameters())
    projections = {
        name.rsplit('.', 1)[-1]: module.weight
        for name, module in model.backbone.named_modules()
        if name.rsplit('.', 1)[-1] in {'q_proj', 'v_proj'}
    }
    expected = {id(p): head_lr for p in head}
    expected.update({id(p): backbone_lr for p in model.backbone.parameters()})

    optimizer = configure_strategy(
        model, 'full', head_lr=head_lr, backbone_lr=backbone_lr
    )

    assert all(p.requires_grad for p in model.parameters())
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)

    model.train()
    _backward(model)
    assert set(projections) == {'q_proj', 'v_proj'}
    _assert_gradients((*head, *projections.values()))
    assert used_names
    for name in sorted(used_names):
        parameter = original_parameters[name]
        assert parameter.grad is not None, name
        assert isinstance(parameter.grad, torch.Tensor), name
        assert parameter.grad.shape == parameter.shape, name


@pytest.mark.parametrize(('head_lr', 'backbone_lr'), LEARNING_RATES)
@pytest.mark.parametrize(
    ('options', 'rank', 'alpha'),
    [
        pytest.param({'rank': 2, 'alpha': 4}, 2, 4, id='rank-2-alpha-4'),
        pytest.param({}, 8, 16, id='defaults'),
        pytest.param({'rank': 1}, 1, 16, id='rank-1-default-alpha'),
        pytest.param({'alpha': 1}, 8, 1, id='default-rank-alpha-1'),
        pytest.param({'rank': 4, 'alpha': 12}, 4, 12, id='rank-4-alpha-12'),
        pytest.param({'rank': 1, 'alpha': 1}, 1, 1, id='rank-1-alpha-1'),
    ],
)
def test_c3_lora_targets_configuration_optimizer_and_gradients(
    model, head_lr, backbone_lr, options, rank, alpha
):
    """驗收標準 3：LoRA 僅掛載 q_proj、v_proj，核對設定、參數與反向梯度。"""
    original = tuple(model.backbone.parameters())
    head = tuple(model.head.parameters())
    targets = {
        name.rsplit('.', 1)[-1]: module
        for name, module in model.backbone.named_modules()
        if name.rsplit('.', 1)[-1] in {'q_proj', 'v_proj'}
    }
    optimizer = configure_strategy(
        model,
        'lora',
        head_lr=head_lr,
        backbone_lr=backbone_lr,
        **options,
    )
    model.train()

    layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, LoraLayer)
    ]
    assert len(layers) == 2
    assert {name.rsplit('.', 1)[-1] for name, _ in layers} == {'q_proj', 'v_proj'}

    adapters = []
    for name, layer in layers:
        projection = name.rsplit('.', 1)[-1]
        assert layer.get_base_layer() is targets[projection]
        assert len(layer.lora_A) == 1
        assert set(layer.lora_A) == set(layer.lora_B)
        adapter = next(iter(layer.lora_A))
        assert layer.r[adapter] == rank
        assert layer.lora_alpha[adapter] == alpha
        a = layer.lora_A[adapter].weight
        b = layer.lora_B[adapter].weight
        assert a.shape[0] == rank
        assert b.shape[1] == rank
        assert a.shape == (rank, targets[projection].in_features)
        assert b.shape == (targets[projection].out_features, rank)
        adapters.extend((a, b))

    assert head
    assert {id(p) for p in model.head.parameters()} == {id(p) for p in head}
    assert len({id(p) for p in adapters}) == 4
    assert all(not p.requires_grad for p in original)
    expected = {id(p): head_lr for p in (*head, *adapters)}
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)

    pixels = torch.linspace(-1.0, 1.0, steps=2 * 3 * 28 * 28).reshape(2, 3, 28, 28)
    model.zero_grad(set_to_none=True)
    logits = model(pixels)
    logits.sum().backward()

    for parameter in (*head, *adapters):
        assert parameter.grad is not None
        assert isinstance(parameter.grad, torch.Tensor)
        assert parameter.grad.shape == parameter.shape
    assert all(p.grad is None for p in original)


@pytest.mark.parametrize('model', [2], indirect=True)
def test_c3_lora_covers_every_attention_layer(model):
    """驗收標準 3：兩層 DINOv2 的四個 q_proj、v_proj 均掛載 LoRA，無額外掛載。"""
    targets = {
        name: module
        for name, module in model.backbone.named_modules()
        if name.rsplit('.', 1)[-1] in {'q_proj', 'v_proj'}
    }
    head = tuple(model.head.parameters())
    original = tuple(model.backbone.parameters())
    optimizer = configure_strategy(
        model, 'lora', head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, rank=2, alpha=4
    )

    layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
    assert len(targets) == 4
    assert len(layers) == 4
    assert {id(layer.get_base_layer()) for layer in layers} == {
        id(module) for module in targets.values()
    }
    adapters = []
    for layer in layers:
        assert len(layer.lora_A) == 1
        assert set(layer.lora_A) == set(layer.lora_B)
        adapter = next(iter(layer.lora_A))
        assert layer.r[adapter] == 2
        assert layer.lora_alpha[adapter] == 4
        a = layer.lora_A[adapter].weight
        b = layer.lora_B[adapter].weight
        assert a.shape == (2, layer.get_base_layer().in_features)
        assert b.shape == (layer.get_base_layer().out_features, 2)
        adapters.extend((a, b))
    assert len({id(p) for p in adapters}) == 8
    assert {id(p) for p in model.head.parameters()} == {id(p) for p in head}
    assert all(not p.requires_grad for p in original)
    expected = {id(p): HEAD_LR for p in (*head, *adapters)}
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    model.train()
    _backward(model)
    _assert_gradients((*head, *adapters))
    assert all(p.grad is None for p in original)


def _monitor_changes(model, monkeypatch):
    events = []
    modules = {id(module): name for name, module in model.named_modules()}
    parameters = {id(p): name for name, p in model.named_parameters()}
    module_setattr = torch.nn.Module.__setattr__
    parameter_setattr = torch.nn.Parameter.__setattr__
    requires_grad = torch.nn.Parameter.requires_grad_
    inject_adapter = BaseTuner.inject_adapter

    def record_module_setattr(module, name, value):
        if id(module) in modules:
            if name in {'training', 'backbone_frozen'}:
                if getattr(module, name, None) != value:
                    events.append((modules[id(module)], name, value))
            elif isinstance(value, LoraLayer):
                events.append((modules[id(module)], name, 'LoRA'))
        return module_setattr(module, name, value)

    def record_parameter_setattr(parameter, name, value):
        if id(parameter) in parameters and name == 'requires_grad':
            if parameter.requires_grad != value:
                events.append((parameters[id(parameter)], name, value))
        return parameter_setattr(parameter, name, value)

    def record_requires_grad(parameter, requires_grad=True):
        if id(parameter) in parameters and parameter.requires_grad != requires_grad:
            events.append((parameters[id(parameter)], 'requires_grad_', requires_grad))
        return original_requires_grad(parameter, requires_grad)

    def record_injection(tuner, *args, **kwargs):
        target = args[0] if args else kwargs.get('model')
        if id(target) in modules:
            events.append((modules[id(target)], 'inject_adapter'))
        return inject_adapter(tuner, *args, **kwargs)

    original_requires_grad = requires_grad
    monkeypatch.setattr(torch.nn.Module, '__setattr__', record_module_setattr)
    monkeypatch.setattr(torch.nn.Parameter, '__setattr__', record_parameter_setattr)
    monkeypatch.setattr(torch.nn.Parameter, 'requires_grad_', record_requires_grad)
    monkeypatch.setattr(BaseTuner, 'inject_adapter', record_injection)
    return events


@pytest.mark.parametrize(
    ('strategy', 'head_lr', 'backbone_lr', 'rank', 'alpha'),
    [
        pytest.param('unknown', HEAD_LR, BACKBONE_LR, 2, 4, id='unknown-strategy'),
        *[
            pytest.param(
                strategy, head_lr, backbone_lr, 2, 4,
                id=case if strategy == 'lora' else f'{strategy}-{case}',
            )
            for strategy in ('linear_probe', 'full', 'lora')
            for case, head_lr, backbone_lr in [
                ('zero-backbone-lr', HEAD_LR, 0.0),
                ('equal-learning-rates', HEAD_LR, HEAD_LR),
                ('larger-backbone-lr', HEAD_LR, 0.002),
                ('negative-backbone-lr', HEAD_LR, -0.000001),
                ('zero-head-lr', 0.0, BACKBONE_LR),
                ('negative-head-lr', -0.000001, BACKBONE_LR),
                ('just-larger-backbone-lr', 0.001, 0.001001),
                ('equal-alternate-rates', 0.002, 0.002),
            ]
        ],
        *[
            pytest.param(
                strategy, HEAD_LR, BACKBONE_LR, rank, alpha,
                id=case if strategy == 'lora' else f'{strategy}-{case}',
            )
            for strategy in ('linear_probe', 'full', 'lora')
            for case, rank, alpha in [
                ('zero-rank', 0, 4),
                ('zero-alpha', 2, 0),
                ('negative-rank', -1, 4),
                ('fractional-rank', 1.5, 4),
                ('negative-alpha', 2, -1),
                ('fractional-alpha', 2, 1.5),
            ]
        ],
    ],
)
def test_c4_invalid_arguments_leave_model_unchanged(
    model, monkeypatch, strategy, head_lr, backbone_lr, rank, alpha
):
    """驗收標準 4：未知策略或無效超參數在改動模型前拋出 ValueError。"""
    before = _snapshot(model)

    with monkeypatch.context() as monitor:
        events = _monitor_changes(model, monitor)
        with pytest.raises(ValueError):
            configure_strategy(
                model,
                strategy,
                head_lr=head_lr,
                backbone_lr=backbone_lr,
                rank=rank,
                alpha=alpha,
            )

    after = _snapshot(model)
    assert after['modules'] == before['modules']
    assert after['parameters'] == before['parameters']
    assert after['parameter_versions'] == before['parameter_versions']
    assert after['buffer_versions'] == before['buffer_versions']
    assert after['backbone_frozen'] == before['backbone_frozen']
    assert after['state'].keys() == before['state'].keys()
    for name, value in before['state'].items():
        assert torch.equal(after['state'][name], value), name
    assert events == []
