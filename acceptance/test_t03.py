from contextlib import contextmanager as _t03_contextmanager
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
LEARNING_RATES = [(HEAD_LR, BACKBONE_LR), (0.002, 0.0015), (0.1, 0.02), (0.0002, 0.00015), (0.002, 0.0003), (0.001, 1e-6), (2e-6, 1e-6)]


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
    _assert_effective_head(model)
    _t03_all_initial_branches(model)


def _assert_effective_head(model):
    for p in model.head.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert torch.count_nonzero(p.grad).item() > 0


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
    probe_reference = deepcopy(model)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'linear_probe', head_lr=head_lr, backbone_lr=backbone_lr
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'linear_probe', head_lr=head_lr, backbone_lr=backbone_lr)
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
    _t03_probe_path(model, probe_reference)


@pytest.mark.parametrize(
    ('head_lr', 'backbone_lr'),
    LEARNING_RATES + [(0.001, 0.000999)],
)
def test_c2_full_trains_every_parameter_with_distinct_learning_rates(
    model, head_lr, backbone_lr
):
    """驗收標準 2：full 全參數可訓練，AdamW 依頭與骨幹設定學習率且無重複。"""
    reference = deepcopy(model)
    reference.train()
    _backward(reference)
    gradient_reference = {
        name: p.grad.detach().clone()
        for name, p in reference.named_parameters() if p.grad is not None
    }
    assert any(
        name.startswith('backbone.') and torch.count_nonzero(grad).item() > 0
        for name, grad in gradient_reference.items()
    )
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

    initial_mode = model.training
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'full', head_lr=head_lr, backbone_lr=backbone_lr
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'full', head_lr=head_lr, backbone_lr=backbone_lr)
    assert all(m.training is initial_mode for m in model.modules())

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
        torch.testing.assert_close(parameter.grad, gradient_reference[name], rtol=1e-5, atol=1e-8)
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
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model,
        'lora',
        head_lr=head_lr,
        backbone_lr=backbone_lr,
        **options,
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'lora', head_lr=head_lr, backbone_lr=backbone_lr, **options)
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
        assert layer.scaling[adapter] == alpha / rank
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
    _assert_effective_head(model)
    _t03_all_initial_branches(model)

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
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'lora', head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, rank=2, alpha=4
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'lora', head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, rank=2, alpha=4)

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
        assert layer.scaling[adapter] == 2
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

    # 任何驗證失敗都須在寫入前發現，即使指定值與舊值相同亦然。
    owners = {id(obj) for obj in (
        *model.modules(), *model.parameters(), *model.buffers(), model.backbone.config,
    )}

    def watch_write(cls, operation):
        previous = getattr(cls, operation)

        def record(owner, *args, **kwargs):
            if id(owner) in owners:
                events.append((type(owner).__name__, operation, args[:1]))
            return previous(owner, *args, **kwargs)

        monkeypatch.setattr(cls, operation, record)

    original_requires_grad = requires_grad
    monkeypatch.setattr(torch.nn.Module, '__setattr__', record_module_setattr)
    monkeypatch.setattr(torch.nn.Parameter, '__setattr__', record_parameter_setattr)
    monkeypatch.setattr(torch.nn.Parameter, 'requires_grad_', record_requires_grad)
    monkeypatch.setattr(BaseTuner, 'inject_adapter', record_injection)
    for cls in (torch.nn.Module, type(model.backbone.config), torch.Tensor, torch.nn.Parameter):
        for operation in ('__setattr__', '__delattr__'):
            watch_write(cls, operation)
    watch_write(torch.nn.Parameter, 'requires_grad_')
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
                ('small-equal', 0.0002, 0.0002),
                ('small-greater', 0.0002, 0.0003),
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
        initial_behavior = _t03_behavior_snapshot(model)
        _t03_watch_temporary_behavior(model, monitor, events)
        with _t03_no_writes(model, events), pytest.raises(ValueError):
            configure_strategy(
                model,
                strategy,
                head_lr=head_lr,
                backbone_lr=backbone_lr,
                rank=rank,
                alpha=alpha,
            )

    assert _t03_behavior_snapshot(model) == initial_behavior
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


_T03_VALID_OPTIONS = [
    pytest.param({}, id='defaults'),
    pytest.param({'rank': 8, 'alpha': 16}, id='explicit-defaults'),
    pytest.param({'rank': 2, 'alpha': 4}, id='rank-2-alpha-4'),
    pytest.param({'rank': 1}, id='rank-1-default-alpha'),
    pytest.param({'alpha': 1}, id='default-rank-alpha-1'),
    pytest.param({'rank': 4, 'alpha': 12}, id='rank-4-alpha-12'),
    pytest.param({'rank': 1, 'alpha': 1}, id='rank-1-alpha-1'),
]


@pytest.mark.parametrize(('head_lr', 'backbone_lr'), LEARNING_RATES)
@pytest.mark.parametrize('options', _T03_VALID_OPTIONS)
def test_c1_linear_probe_ready_before_train(model, head_lr, backbone_lr, options):
    """驗收標準 1：回傳當下即凍結骨幹，分類頭可訓練且完整納入 optimizer。"""
    head = tuple(model.head.parameters())
    original = tuple(model.backbone.parameters())
    expected = {id(p): head_lr for p in head}
    probe_reference = deepcopy(model)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'linear_probe', head_lr=head_lr, backbone_lr=backbone_lr, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'linear_probe', head_lr=head_lr, backbone_lr=backbone_lr, **options)
    assert expected
    assert all(not module.training for module in model.backbone.modules())
    assert all(not p.requires_grad for p in original)
    assert {id(p) for p in model.head.parameters()} == set(expected)
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)

    model.train()
    assert model.head.training is True
    assert all(not module.training for module in model.backbone.modules())
    assert all(not p.requires_grad for p in original)
    assert {id(p) for p in model.head.parameters()} == set(expected)
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    _backward(model)
    _assert_gradients(head)
    assert all(p.grad is None for p in original)
    assert all(p.grad is None for p in model.backbone.parameters())
    _t03_probe_path(model, probe_reference)


@pytest.mark.parametrize('training', [True, False], ids=['train', 'eval'])
@pytest.mark.parametrize(('head_lr', 'backbone_lr'), LEARNING_RATES)
@pytest.mark.parametrize('options', _T03_VALID_OPTIONS)
def test_c2_full_preserves_mode_and_accepts_valid_options(
    model, training, head_lr, backbone_lr, options
):
    """驗收標準 2：full 保留傳入模式，合法 rank 與 alpha 不影響全參數分組。"""
    model.train(training)
    head = tuple(model.head.parameters())
    original = tuple(model.backbone.parameters())
    expected = {id(p): head_lr for p in head}
    expected.update({id(p): backbone_lr for p in original})
    initial_reference = deepcopy(model)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'full', head_lr=head_lr, backbone_lr=backbone_lr, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'full', head_lr=head_lr, backbone_lr=backbone_lr, **options)
    assert model.training is training
    assert all(module.training is training for module in model.modules())
    assert all(p.requires_grad for p in model.parameters())
    assert {id(p) for p in model.head.parameters()} == {id(p) for p in head}
    assert {id(p) for p in model.backbone.parameters()} == {id(p) for p in original}
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    _t03_full_reference_gradients(model, initial_reference)


@pytest.mark.parametrize('training', [True, False], ids=['train', 'eval'])
@pytest.mark.parametrize(('head_lr', 'backbone_lr'), LEARNING_RATES)
@pytest.mark.parametrize('options', _T03_VALID_OPTIONS)
def test_c3_lora_ready_before_train_and_preserves_mode(
    model, training, head_lr, backbone_lr, options
):
    """驗收標準 3：LoRA 回傳時即完成掛載與分組，保留模式且切換後梯度正常。"""
    model.train(training)
    original = tuple(model.backbone.parameters())
    head = tuple(model.head.parameters())
    targets = {
        name.rsplit('.', 1)[-1]: module
        for name, module in model.backbone.named_modules()
        if name.rsplit('.', 1)[-1] in {'q_proj', 'v_proj'}
    }
    rank = options.get('rank', 8)
    alpha = options.get('alpha', 16)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'lora', head_lr=head_lr, backbone_lr=backbone_lr, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'lora', head_lr=head_lr, backbone_lr=backbone_lr, **options)
    assert model.training is training
    assert all(module.training is training for module in model.modules())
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
        base = targets[projection]
        assert layer.get_base_layer() is base
        assert len(layer.lora_A) == 1
        assert set(layer.lora_A) == set(layer.lora_B)
        adapter = next(iter(layer.lora_A))
        assert layer.r[adapter] == rank
        assert layer.lora_alpha[adapter] == alpha
        assert layer.scaling[adapter] == alpha / rank
        a = layer.lora_A[adapter].weight
        b = layer.lora_B[adapter].weight
        assert a.shape == (rank, base.in_features)
        assert b.shape == (base.out_features, rank)
        adapters.extend((a, b))

    assert head
    assert len({id(p) for p in adapters}) == 4
    assert {id(p) for p in model.head.parameters()} == {id(p) for p in head}
    assert all(not p.requires_grad for p in original)
    expected = {id(p): head_lr for p in (*head, *adapters)}
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)

    model.train()
    assert all(not p.requires_grad for p in original)
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    _backward(model)
    _assert_gradients((*head, *adapters))
    assert all(p.grad is None for p in original)


def _t03_behavior_snapshot(model):
    hook_names = (
        '_forward_hooks',
        '_forward_pre_hooks',
        '_forward_hooks_with_kwargs',
        '_forward_hooks_always_called',
        '_forward_pre_hooks_with_kwargs',
        '_backward_hooks',
        '_backward_pre_hooks',
    )
    return tuple(
        (
            name,
            tuple(
                (key, tuple((handle, id(hook)) for handle, hook in registry.items()))
                for key in hook_names
                if (registry := vars(module).get(key)) is not None
            ),
            tuple(
                (key, key in vars(module), id(vars(module).get(key)))
                for key in ('train', 'forward')
            ),
            tuple(
                (key, id(getattr(method, '__func__', method)))
                for key in ('train', 'forward')
                for method in (getattr(module, key),)
            ),
        )
        for name, module in model.named_modules()
    )


def _t03_assert_rejected_without_changes(model, monkeypatch, strategy, **options):
    before = _snapshot(model)
    behavior = _t03_behavior_snapshot(model)
    modules = {id(module): name for name, module in model.named_modules()}
    with monkeypatch.context() as monitor:
        events = _monitor_changes(model, monitor)
        monitored_setattr = torch.nn.Module.__setattr__
        original_delattr = torch.nn.Module.__delattr__

        def watch_assignment(module, name, value):
            if id(module) in modules and (
                name in {'train', 'forward'} or name in module._modules
            ):
                if vars(module).get(name, module._modules.get(name)) is not value:
                    events.append((modules[id(module)], 'assignment', name))
            return monitored_setattr(module, name, value)

        def watch_deletion(module, name):
            if id(module) in modules and (
                name in {'train', 'forward'} or name in module._modules
            ):
                events.append((modules[id(module)], 'deletion', name))
            return original_delattr(module, name)

        def watch_registration(method_name):
            original = getattr(torch.nn.Module, method_name)

            def record(module, *args, **kwargs):
                if id(module) in modules:
                    events.append((modules[id(module)], method_name))
                return original(module, *args, **kwargs)

            monitor.setattr(torch.nn.Module, method_name, record)

        monitor.setattr(torch.nn.Module, '__setattr__', watch_assignment)
        monitor.setattr(torch.nn.Module, '__delattr__', watch_deletion)
        watch_registration('register_forward_hook')
        watch_registration('register_forward_pre_hook')
        _t03_watch_temporary_behavior(model, monitor, events)
        with _t03_no_writes(model, events), pytest.raises(ValueError):
            configure_strategy(model, strategy, **options)

    assert events == []
    assert _t03_behavior_snapshot(model) == behavior
    after = _snapshot(model)
    for key in ('modules', 'parameters', 'parameter_versions', 'buffer_versions',
                'backbone_frozen'):
        assert after[key] == before[key], key
    assert tuple(after['state']) == tuple(before['state'])
    for name, value in before['state'].items():
        assert torch.equal(after['state'][name], value), name


@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize(
    'options',
    [
        pytest.param({}, id='defaults'),
        pytest.param({'rank': 8, 'alpha': 16}, id='explicit-defaults'),
        pytest.param({'rank': 2, 'alpha': 4}, id='nondefaults'),
    ],
)
@pytest.mark.parametrize(
    ('head_lr', 'backbone_lr'),
    [
        pytest.param(HEAD_LR, 0.0, id='zero-backbone-lr'),
        pytest.param(HEAD_LR, HEAD_LR, id='equal-learning-rates'),
        pytest.param(HEAD_LR, 0.002, id='larger-backbone-lr'),
        pytest.param(HEAD_LR, -0.000001, id='negative-backbone-lr'),
        pytest.param(0.0, BACKBONE_LR, id='zero-head-lr'),
        pytest.param(-0.000001, BACKBONE_LR, id='negative-head-lr'),
        pytest.param(0.001, 0.001001, id='just-larger-backbone-lr'),
        pytest.param(0.002, 0.002, id='equal-alternate-rates'),
        pytest.param(0.0002, 0.0002, id='small-equal'),
        pytest.param(0.0002, 0.0003, id='small-greater'),
    ],
)
def test_c4_invalid_rates_preserve_hooks_and_methods(
    model, monkeypatch, strategy, options, head_lr, backbone_lr
):
    """驗收標準 4：合法預設或非預設參數下，非法學習率均不得改動模型。"""
    _t03_assert_rejected_without_changes(
        model, monkeypatch, strategy, head_lr=head_lr, backbone_lr=backbone_lr,
        **options,
    )


@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize('invalid_key', ['rank', 'alpha'])
@pytest.mark.parametrize('invalid_value', [0, -1, 1.5, 2.5], ids=['zero', 'negative', 'fractional', 'fractional-2-5'])
@pytest.mark.parametrize('other', ['omitted', 'default', 'nondefault'])
def test_c4_invalid_rank_or_alpha_preserves_hooks_and_methods(
    model, monkeypatch, strategy, invalid_key, invalid_value, other
):
    """驗收標準 4：單獨傳入非法 rank 或 alpha 時，模型、hook 與方法均不變。"""
    options = {invalid_key: invalid_value}
    other_key = 'alpha' if invalid_key == 'rank' else 'rank'
    if other == 'default':
        options[other_key] = {'rank': 8, 'alpha': 16}[other_key]
    elif other == 'nondefault':
        options[other_key] = {'rank': 2, 'alpha': 4}[other_key]
    _t03_assert_rejected_without_changes(
        model, monkeypatch, strategy, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR,
        **options,
    )


@pytest.mark.parametrize('strategy', ['unknown', 'partial', ''], ids=['unknown', 'partial', 'empty'])
@pytest.mark.parametrize(
    'options',
    [
        pytest.param({}, id='defaults'),
        pytest.param({'rank': 8, 'alpha': 16}, id='explicit-defaults'),
        pytest.param({'rank': 2, 'alpha': 4}, id='nondefaults'),
    ],
)
def test_c4_other_unknown_strategies_preserve_model(model, monkeypatch, strategy, options):
    """驗收標準 4：未知策略與空字串均須先拒絕，不得回退或改寫模型。"""
    _t03_assert_rejected_without_changes(
        model, monkeypatch, strategy, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR,
        **options,
    )


@pytest.mark.parametrize('model', [2], indirect=True)
@pytest.mark.parametrize('layer_index', [0, 1], ids=['first-layer', 'second-layer'])
@pytest.mark.parametrize('projection', ['q_proj', 'v_proj'])
@pytest.mark.parametrize('training', [True, False], ids=['train', 'eval'])
@pytest.mark.parametrize(
    'options',
    [
        pytest.param({}, id='defaults'),
        pytest.param({'rank': 2, 'alpha': 4}, id='nondefaults'),
    ],
)
def test_c3_lora_missing_projection_rejected_before_any_injection(
    model, monkeypatch, layer_index, projection, training, options
):
    """驗收標準 3：任一層缺少 q_proj 或 v_proj，須在掛載或變動模型前拋出 ValueError。"""
    model.train(training)
    attention_modules = [
        module for module in model.backbone.modules()
        if {'q_proj', 'v_proj'} <= set(module._modules)
    ]
    assert len(attention_modules) == 2
    delattr(attention_modules[layer_index], projection)
    _t03_assert_rejected_without_changes(
        model, monkeypatch, 'lora', head_lr=HEAD_LR, backbone_lr=BACKBONE_LR,
        **options,
    )


_T03_OPEN_INTERVAL_CASES = [
    pytest.param(True, 0.00000001, {}, id='train-small-defaults'),
    pytest.param(False, 0.00000001, {'rank': 2, 'alpha': 4}, id='eval-small-custom'),
    pytest.param(True, 0.000999, {'rank': 4, 'alpha': 12}, id='train-near-head-custom'),
    pytest.param(False, 0.000999, {}, id='eval-near-head-defaults'),
]


@pytest.mark.parametrize(
    ('training', 'head_lr', 'backbone_lr', 'options'),
    [
        pytest.param(False, HEAD_LR, BACKBONE_LR, {}, id='eval-defaults'),
        pytest.param(
            False, 0.002, 0.0003, {'rank': 4, 'alpha': 12}, id='eval-custom'
        ),
        pytest.param(True, HEAD_LR, 0.00000001, {}, id='train-small-defaults'),
        pytest.param(
            False, HEAD_LR, 0.00000001, {'rank': 2, 'alpha': 4}, id='eval-small-custom'
        ),
        pytest.param(
            True, HEAD_LR, 0.000999, {'rank': 4, 'alpha': 12}, id='train-near-head-custom'
        ),
        pytest.param(False, HEAD_LR, 0.000999, {}, id='eval-near-head-defaults'),
    ],
)
def test_c1_linear_probe_initial_mode_and_open_interval(
    model, training, head_lr, backbone_lr, options
):
    """驗收標準 1：兩種初始模式及合法邊界內的學習率均須立即完成凍結與分組。"""
    model.train(training)
    head = tuple(model.head.parameters())
    original = tuple(model.backbone.parameters())
    expected = {id(p): head_lr for p in head}
    probe_reference = deepcopy(model)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'linear_probe', head_lr=head_lr, backbone_lr=backbone_lr, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'linear_probe', head_lr=head_lr, backbone_lr=backbone_lr, **options)
    assert expected
    assert all(not module.training for module in model.backbone.modules())
    assert all(not p.requires_grad for p in original)
    assert all(p.requires_grad for p in head)
    assert {id(p) for p in model.head.parameters()} == set(expected)
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)

    model.train()
    assert model.head.training is True
    assert all(not module.training for module in model.backbone.modules())
    assert all(not p.requires_grad for p in original)
    assert {id(p) for p in model.head.parameters()} == set(expected)
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    _backward(model)
    _assert_gradients(head)
    assert all(p.grad is None for p in original)
    assert all(p.grad is None for p in model.backbone.parameters())
    _t03_probe_path(model, probe_reference)


@pytest.mark.parametrize(('training', 'backbone_lr', 'options'), _T03_OPEN_INTERVAL_CASES)
def test_c2_full_open_interval_preserves_parameter_groups(
    model, training, backbone_lr, options
):
    """驗收標準 2：full 接受嚴格開區間內的學習率並保留模式與完整分組。"""
    model.train(training)
    head = tuple(model.head.parameters())
    original = tuple(model.backbone.parameters())
    expected = {id(p): HEAD_LR for p in head}
    expected.update({id(p): backbone_lr for p in original})
    initial_reference = deepcopy(model)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'full', head_lr=HEAD_LR, backbone_lr=backbone_lr, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'full', head_lr=HEAD_LR, backbone_lr=backbone_lr, **options)
    assert model.training is training
    assert all(module.training is training for module in model.modules())
    assert all(p.requires_grad for p in model.parameters())
    assert {id(p) for p in model.head.parameters()} == {id(p) for p in head}
    assert {id(p) for p in model.backbone.parameters()} == {id(p) for p in original}
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    _t03_full_reference_gradients(model, initial_reference)


@pytest.mark.parametrize(('training', 'backbone_lr', 'options'), _T03_OPEN_INTERVAL_CASES)
def test_c3_lora_open_interval_preserves_adapters_and_mode(
    model, training, backbone_lr, options
):
    """驗收標準 3：LoRA 接受合法開區間兩端的學習率且立即完成掛載與分組。"""
    model.train(training)
    head = tuple(model.head.parameters())
    original = tuple(model.backbone.parameters())
    targets = {
        name.rsplit('.', 1)[-1]: module
        for name, module in model.backbone.named_modules()
        if name.rsplit('.', 1)[-1] in {'q_proj', 'v_proj'}
    }
    rank = options.get('rank', 8)
    alpha = options.get('alpha', 16)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'lora', head_lr=HEAD_LR, backbone_lr=backbone_lr, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'lora', head_lr=HEAD_LR, backbone_lr=backbone_lr, **options)
    assert model.training is training
    assert all(module.training is training for module in model.modules())
    layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, LoraLayer)
    ]
    assert len(layers) == 2
    assert {name.rsplit('.', 1)[-1] for name, _ in layers} == {'q_proj', 'v_proj'}
    adapters = []
    for name, layer in layers:
        base = targets[name.rsplit('.', 1)[-1]]
        assert layer.get_base_layer() is base
        assert len(layer.lora_A) == 1
        assert set(layer.lora_A) == set(layer.lora_B)
        adapter = next(iter(layer.lora_A))
        assert layer.r[adapter] == rank
        assert layer.lora_alpha[adapter] == alpha
        assert layer.scaling[adapter] == alpha / rank
        a = layer.lora_A[adapter].weight
        b = layer.lora_B[adapter].weight
        assert a.shape == (rank, base.in_features)
        assert b.shape == (base.out_features, rank)
        adapters.extend((a, b))
    assert head
    assert len({id(p) for p in adapters}) == 4
    assert {id(p) for p in model.head.parameters()} == {id(p) for p in head}
    assert all(not p.requires_grad for p in original)
    expected = {id(p): HEAD_LR for p in (*head, *adapters)}
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    model.train()
    assert all(not p.requires_grad for p in original)
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    _backward(model)
    _assert_gradients((*head, *adapters))
    assert all(p.grad is None for p in original)


def _t03_extended_method_snapshot(model):
    result = {}
    for path, module in model.named_modules():
        instance = vars(module)
        methods = {
            key: value for key, value in instance.items() if callable(value)
        }
        inherited = {}
        for cls in type(module).__mro__:
            for key, value in vars(cls).items():
                if callable(value) or isinstance(value, (classmethod, staticmethod)):
                    inherited.setdefault(key, value)
        overrides = {key: instance[key] for key in inherited if key in instance}
        bound = {}
        for key in ('train', 'forward', 'eval', 'requires_grad_'):
            method = getattr(module, key)
            bound[key] = (
                getattr(method, '__self__', None),
                getattr(method, '__func__', method),
            )
        result[path] = (methods, inherited, overrides, bound)
    return result


def _t03_assert_extended_methods_identical(before, after):
    assert before.keys() == after.keys()
    for path, (methods, inherited, overrides, bound) in before.items():
        current_methods, current_inherited, current_overrides, current_bound = after[path]
        for expected, actual in (
            (methods, current_methods),
            (inherited, current_inherited),
            (overrides, current_overrides),
        ):
            assert actual.keys() == expected.keys(), path
            for key, value in expected.items():
                assert actual[key] is value, (path, key)
        assert current_bound.keys() == bound.keys()
        for key, (owner, function) in bound.items():
            assert current_bound[key][0] is owner, (path, key)
            assert current_bound[key][1] is function, (path, key)


def _t03_reject_with_existing_behavior(model, monkeypatch, strategy, **options):
    from types import MethodType

    def existing_hook(module, inputs, output):
        return None

    def existing_method(self):
        return self.training

    backbone = model.backbone
    model.t03_existing_method = MethodType(existing_method, model)
    backbone.t03_existing_method = MethodType(existing_method, backbone)
    model_method = model.t03_existing_method
    backbone_method = backbone.t03_existing_method
    handle = backbone.register_forward_hook(existing_hook)
    handle_id = handle.id
    registry = backbone._forward_hooks
    assert registry[handle_id] is existing_hook
    behavior = _t03_behavior_snapshot(model)
    backbone_entry = next(entry for entry in behavior if entry[0] == 'backbone')
    assert (handle_id, id(existing_hook)) in dict(backbone_entry[1])['_forward_hooks']
    before = _t03_extended_method_snapshot(model)
    modules = {id(module): path for path, module in model.named_modules()}
    watched = {
        id(module): set(before[path][0]) | set(before[path][1])
        for path, module in model.named_modules()
    }
    changes = []
    original_setattr = torch.nn.Module.__setattr__
    original_delattr = torch.nn.Module.__delattr__

    def record_assignment(module, name, value):
        module_id = id(module)
        if module_id in watched and (name in watched[module_id] or callable(value)):
            if name not in vars(module) or vars(module)[name] is not value:
                changes.append((modules[module_id], 'set', name))
        return original_setattr(module, name, value)

    def record_deletion(module, name):
        module_id = id(module)
        if module_id in watched and (
            name in watched[module_id] or callable(vars(module).get(name))
        ):
            changes.append((modules[module_id], 'delete', name))
        return original_delattr(module, name)

    try:
        with monkeypatch.context() as monitor:
            monitor.setattr(torch.nn.Module, '__setattr__', record_assignment)
            monitor.setattr(torch.nn.Module, '__delattr__', record_deletion)
            _t03_assert_rejected_without_changes(model, monkeypatch, strategy, **options)
        assert changes == []
        assert model.backbone is backbone
        assert handle.id == handle_id
        assert backbone._forward_hooks is registry
        assert handle_id in registry
        assert registry[handle_id] is existing_hook
        assert _t03_behavior_snapshot(model) == behavior
        assert model.t03_existing_method is model_method
        assert backbone.t03_existing_method is backbone_method
        _t03_assert_extended_methods_identical(before, _t03_extended_method_snapshot(model))
        handle.remove()
        assert handle_id not in backbone._forward_hooks
    finally:
        handle.remove()


@pytest.mark.parametrize(
    ('model', 'layer_index', 'missing', 'training', 'options'),
    [
        pytest.param(1, 0, ('q_proj',), True, {}, id='single-q-train-defaults'),
        pytest.param(
            1, 0, ('q_proj',), False, {'rank': 2, 'alpha': 4}, id='single-q-eval-custom'
        ),
        pytest.param(1, 0, ('v_proj',), False, {}, id='single-v-eval-defaults'),
        pytest.param(
            1, 0, ('v_proj',), True, {'rank': 2, 'alpha': 4}, id='single-v-train-custom'
        ),
        pytest.param(1, 0, ('q_proj', 'v_proj'), True, {}, id='single-both-train'),
        pytest.param(
            1, 0, ('q_proj', 'v_proj'), False, {'rank': 2, 'alpha': 4},
            id='single-both-eval',
        ),
        pytest.param(2, 0, ('q_proj', 'v_proj'), False, {}, id='first-both-eval'),
        pytest.param(
            2, 0, ('q_proj', 'v_proj'), True, {'rank': 2, 'alpha': 4},
            id='first-both-train',
        ),
        pytest.param(2, 1, ('q_proj', 'v_proj'), True, {}, id='second-both-train'),
        pytest.param(
            2, 1, ('q_proj', 'v_proj'), False, {'rank': 2, 'alpha': 4},
            id='second-both-eval',
        ),
        pytest.param(2, 0, ('q_proj',), False, {}, id='first-q-existing-behavior'),
        pytest.param(
            2, 1, ('v_proj',), True, {'rank': 2, 'alpha': 4},
            id='second-v-existing-behavior',
        ),
    ],
    indirect=['model'],
)
def test_c3_lora_preflight_missing_targets_with_existing_behavior(
    model, monkeypatch, layer_index, missing, training, options
):
    """驗收標準 3：單層或多層缺一或兩個投影時，掛載前拒絕並保留既有行為。"""
    model.train(training)
    attention_modules = [
        module for module in model.backbone.modules()
        if {'q_proj', 'v_proj'} <= set(module._modules)
    ]
    assert len(attention_modules) == model.backbone.config.num_hidden_layers
    attention = attention_modules[layer_index]
    for projection in missing:
        delattr(attention, projection)
    assert all(name not in attention._modules for name in missing)
    _t03_reject_with_existing_behavior(
        model, monkeypatch, 'lora', head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options
    )


@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize(
    ('training', 'head_lr', 'backbone_lr', 'options'),
    [
        pytest.param(True, HEAD_LR, 0.0, {}, id='train-zero-defaults'),
        pytest.param(False, HEAD_LR, 0.0, {}, id='eval-zero-defaults'),
        pytest.param(
            True, HEAD_LR, HEAD_LR, {'rank': 8, 'alpha': 16}, id='train-equal-explicit'
        ),
        pytest.param(False, HEAD_LR, HEAD_LR, {}, id='eval-equal-defaults'),
        pytest.param(
            True, HEAD_LR, 0.002, {'rank': 2, 'alpha': 4}, id='train-larger-custom'
        ),
        pytest.param(
            False, HEAD_LR, 0.002, {'rank': 2, 'alpha': 4}, id='eval-larger-custom'
        ),
        pytest.param(False, HEAD_LR, -0.000001, {}, id='eval-negative-backbone'),
        pytest.param(False, 0.0, BACKBONE_LR, {}, id='eval-zero-head'),
        pytest.param(
            False, -0.000001, BACKBONE_LR, {'rank': 8, 'alpha': 16},
            id='eval-negative-head',
        ),
        pytest.param(False, HEAD_LR, 0.001001, {}, id='eval-just-larger'),
        pytest.param(
            False, 0.002, 0.002, {'rank': 2, 'alpha': 4}, id='eval-alternate-equal'
        ),
        pytest.param(
            False, HEAD_LR, 0.002, {'rank': 0, 'alpha': -1}, id='eval-multiple-invalid'
        ),
    ],
)
def test_c4_invalid_rates_keep_registered_hook_and_method_identity(
    model, monkeypatch, strategy, training, head_lr, backbone_lr, options
):
    """驗收標準 4：非法學習率及多項同時非法時均保留模式、既有 hook 與方法。"""
    model.train(training)
    _t03_reject_with_existing_behavior(
        model, monkeypatch, strategy, head_lr=head_lr, backbone_lr=backbone_lr, **options
    )


@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize(
    ('training', 'options'),
    [
        pytest.param(True, {'rank': 0}, id='train-zero-rank'),
        pytest.param(True, {'alpha': 0}, id='train-zero-alpha'),
        pytest.param(False, {'rank': 0}, id='eval-zero-rank'),
        pytest.param(False, {'alpha': 0}, id='eval-zero-alpha'),
        pytest.param(False, {'rank': -1, 'alpha': 16}, id='eval-negative-rank'),
        pytest.param(False, {'rank': 8, 'alpha': -1}, id='eval-negative-alpha'),
        pytest.param(False, {'rank': 8, 'alpha': 2.5}, id='eval-fractional-alpha-2-5'),
        pytest.param(True, {'rank': 8, 'alpha': 2.5}, id='train-fractional-alpha-2-5'),
        pytest.param(False, {'rank': 2.5, 'alpha': 16}, id='eval-fractional-rank-2-5'),
        pytest.param(True, {'rank': 2.5, 'alpha': 16}, id='train-fractional-rank-2-5'),
        pytest.param(False, {'rank': 1.5, 'alpha': 4}, id='eval-fractional-rank'),
        pytest.param(False, {'rank': 2, 'alpha': 1.5}, id='eval-fractional-alpha'),
        pytest.param(True, {'rank': -1, 'alpha': 4}, id='train-negative-rank'),
        pytest.param(True, {'rank': 2, 'alpha': -1}, id='train-negative-alpha'),
    ],
)
def test_c4_invalid_adapter_options_keep_existing_behavior(
    model, monkeypatch, strategy, training, options
):
    """驗收標準 4：非法 rank 或 alpha 在兩種初始模式下均不得改寫既有行為。"""
    model.train(training)
    _t03_reject_with_existing_behavior(
        model, monkeypatch, strategy, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options
    )


@pytest.mark.parametrize('training', [True, False], ids=['train', 'eval'])
@pytest.mark.parametrize(
    ('strategy', 'options'),
    [
        pytest.param('unknown', {}, id='unknown-defaults'),
        pytest.param('partial', {'rank': 2, 'alpha': 4}, id='partial-custom'),
        pytest.param('', {'rank': 8, 'alpha': 16}, id='empty-explicit'),
        pytest.param('partial', {}, id='partial-defaults'),
        pytest.param('', {}, id='empty-defaults'),
    ],
)
def test_c4_unknown_strategy_keeps_existing_behavior(
    model, monkeypatch, training, strategy, options
):
    """驗收標準 4：未知策略在 train 與 eval 均須保留 hook、方法身分及模型狀態。"""
    model.train(training)
    _t03_reject_with_existing_behavior(
        model, monkeypatch, strategy, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options
    )


def _t03_parameter_state(model):
    result = {}
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        registries = {}
        for key in ('_backward_hooks', '_post_accumulate_grad_hooks'):
            registry = getattr(parameter, key, None)
            registries[key] = (
                registry,
                tuple(registry.items()) if registry is not None else (),
            )
        result[name] = (
            parameter,
            grad,
            None if grad is None else grad.detach().clone(),
            None if grad is None else grad._version,
            registries,
        )
    return result


def _t03_assert_parameter_state(model, before):
    current = dict(model.named_parameters())
    assert tuple(current) == tuple(before)
    for name, (parameter, grad, value, version, registries) in before.items():
        assert current[name] is parameter, name
        assert parameter.grad is grad, name
        if grad is None:
            assert parameter.grad is None, name
        else:
            assert isinstance(parameter.grad, torch.Tensor), name
            assert parameter.grad._version == version, name
            assert parameter.grad.dtype == value.dtype, name
            assert parameter.grad.device == value.device, name
            assert torch.equal(parameter.grad, value), name
        for key, (registry, entries) in registries.items():
            actual = getattr(parameter, key, None)
            assert actual is registry, (name, key)
            if registry is not None:
                assert tuple(actual) == tuple(k for k, _ in entries), (name, key)
                for handle_id, hook in entries:
                    assert actual[handle_id] is hook, (name, key, handle_id)


def _t03_watch_parameter_changes(model, monitor):
    from torch.utils.hooks import RemovableHandle

    events = []
    names = {id(p): name for name, p in model.named_parameters()}
    registries = {}
    for name, parameter in model.named_parameters():
        for key in ('_backward_hooks', '_post_accumulate_grad_hooks'):
            registry = getattr(parameter, key, None)
            if registry is not None:
                registries[id(registry)] = (name, key)

    def watch_registration(method_name, registry_name):
        original = getattr(torch.Tensor, method_name)

        def record(parameter, *args, **kwargs):
            name = names.get(id(parameter))
            if name is not None:
                events.append((name, method_name))
            handle = original(parameter, *args, **kwargs)
            if name is not None:
                registry = getattr(parameter, registry_name, None)
                if registry is not None:
                    registries[id(registry)] = (name, registry_name)
            return handle

        monitor.setattr(torch.Tensor, method_name, record)

    original_remove = RemovableHandle.remove
    original_setattr = torch.nn.Parameter.__setattr__
    original_delattr = torch.nn.Parameter.__delattr__

    def record_remove(handle):
        registry = handle.hooks_dict_ref()
        if registry is not None and id(registry) in registries:
            events.append((*registries[id(registry)], 'remove', handle.id))
        return original_remove(handle)

    def record_assignment(parameter, key, value):
        if id(parameter) in names and key in {
            'grad', '_grad', '_backward_hooks', '_post_accumulate_grad_hooks'
        }:
            if getattr(parameter, key, None) is not value:
                events.append((names[id(parameter)], 'set', key))
        return original_setattr(parameter, key, value)

    def record_deletion(parameter, key):
        if id(parameter) in names and key in {
            'grad', '_grad', '_backward_hooks', '_post_accumulate_grad_hooks'
        }:
            events.append((names[id(parameter)], 'delete', key))
        return original_delattr(parameter, key)

    watch_registration('register_hook', '_backward_hooks')
    watch_registration('register_post_accumulate_grad_hook', '_post_accumulate_grad_hooks')
    monitor.setattr(RemovableHandle, 'remove', record_remove)
    monitor.setattr(torch.nn.Parameter, '__setattr__', record_assignment)
    monitor.setattr(torch.nn.Parameter, '__delattr__', record_deletion)
    return events


def _t03_reject_preserving_parameter_state(
    model, monkeypatch, strategy, populated, **options
):
    handles = []
    calls = []

    def existing_gradient_hook(gradient):
        calls.append('gradient')
        return gradient

    def existing_accumulation_hook(parameter):
        calls.append('accumulation')

    head_weight = model.head.weight
    assert head_weight.requires_grad
    try:
        if populated:
            for index, parameter in enumerate(model.parameters(), start=1):
                parameter.grad = torch.full_like(parameter, float(index))
            assert torch.count_nonzero(head_weight.grad) == head_weight.numel()
            for parameter in (head_weight, next(model.backbone.parameters())):
                if not parameter.requires_grad:
                    continue
                for key, register, hook in (
                    ('_backward_hooks', parameter.register_hook, existing_gradient_hook),
                    (
                        '_post_accumulate_grad_hooks',
                        parameter.register_post_accumulate_grad_hook,
                        existing_accumulation_hook,
                    ),
                ):
                    handle = register(hook)
                    registry = getattr(parameter, key)
                    handles.append((parameter, key, registry, handle, handle.id, hook))
                    assert registry[handle.id] is hook
            assert len(handles) >= 2
        else:
            assert all(p.grad is None for p in model.parameters())
            assert head_weight._backward_hooks is None

        before = _t03_parameter_state(model)
        with monkeypatch.context() as monitor:
            events = _t03_watch_parameter_changes(model, monitor)
            _t03_reject_with_existing_behavior(
                model, monkeypatch, strategy, **options
            )
        assert events == []
        assert calls == []
        _t03_assert_parameter_state(model, before)
        for parameter, key, registry, handle, handle_id, hook in handles:
            assert handle.id == handle_id
            assert getattr(parameter, key) is registry
            assert registry[handle_id] is hook
            assert handle.hooks_dict_ref() is registry

        if populated:
            head_weight.grad = None
            head_weight.sum().backward()
            assert calls == ['gradient', 'accumulation']
            assert torch.equal(head_weight.grad, torch.ones_like(head_weight))
            for parameter, key, registry, handle, handle_id, hook in handles:
                assert registry[handle_id] is hook
                handle.remove()
                assert handle_id not in getattr(parameter, key)
            calls.clear()
            head_weight.grad = None
            head_weight.sum().backward()
            assert calls == []
            assert torch.equal(head_weight.grad, torch.ones_like(head_weight))
    finally:
        for _, _, _, handle, _, _ in handles:
            handle.remove()


@pytest.mark.parametrize('populated', [False, True], ids=['empty', 'existing'])
@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize(
    ('training', 'head_lr', 'backbone_lr', 'options'),
    [
        pytest.param(True, HEAD_LR, 0.0, {}, id='zero-defaults'),
        pytest.param(False, HEAD_LR, HEAD_LR, {}, id='equal-defaults'),
        pytest.param(
            True, HEAD_LR, HEAD_LR, {'rank': 8, 'alpha': 16}, id='equal-explicit'
        ),
        pytest.param(
            False, HEAD_LR, 0.002, {'rank': 2, 'alpha': 4}, id='larger-custom'
        ),
        pytest.param(True, HEAD_LR, -0.000001, {}, id='negative-backbone'),
        pytest.param(False, 0.0, BACKBONE_LR, {}, id='zero-head'),
        pytest.param(
            False, -0.000001, BACKBONE_LR, {'rank': 8, 'alpha': 16}, id='negative-head'
        ),
        pytest.param(True, HEAD_LR, 0.001001, {}, id='just-larger'),
        pytest.param(
            False, 0.002, 0.002, {'rank': 2, 'alpha': 4}, id='alternate-equal'
        ),
        pytest.param(
            False, HEAD_LR, 0.002, {'rank': 0, 'alpha': -1}, id='multiple-invalid'
        ),
    ],
)
def test_c4_rejected_rates_preserve_parameter_hooks_and_gradients(
    model, monkeypatch, populated, strategy, training, head_lr, backbone_lr, options
):
    """驗收標準 4：拒絕非法學習率前不得註冊或移除參數 hook，也不得改動梯度。"""
    model.train(training)
    _t03_reject_preserving_parameter_state(
        model, monkeypatch, strategy, populated,
        head_lr=head_lr, backbone_lr=backbone_lr, **options,
    )


@pytest.mark.parametrize('populated', [False, True], ids=['empty', 'existing'])
@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize(
    ('training', 'options'),
    [
        pytest.param(True, {'rank': 0, 'alpha': 4}, id='zero-rank'),
        pytest.param(True, {'rank': 2, 'alpha': 0}, id='zero-alpha'),
        pytest.param(False, {'rank': 0}, id='zero-rank-default-alpha'),
        pytest.param(False, {'alpha': 0}, id='default-rank-zero-alpha'),
        pytest.param(True, {'rank': -1, 'alpha': 16}, id='negative-rank'),
        pytest.param(False, {'rank': 8, 'alpha': -1}, id='negative-alpha'),
        pytest.param(False, {'rank': 8, 'alpha': 2.5}, id='eval-fractional-alpha-2-5'),
        pytest.param(True, {'rank': 8, 'alpha': 2.5}, id='train-fractional-alpha-2-5'),
        pytest.param(False, {'rank': 2.5, 'alpha': 16}, id='eval-fractional-rank-2-5'),
        pytest.param(True, {'rank': 2.5, 'alpha': 16}, id='train-fractional-rank-2-5'),
        pytest.param(False, {'rank': 1.5, 'alpha': 4}, id='fractional-rank'),
        pytest.param(True, {'rank': 2, 'alpha': 1.5}, id='fractional-alpha'),
    ],
)
def test_c4_rejected_adapter_options_preserve_parameter_hooks_and_gradients(
    model, monkeypatch, populated, strategy, training, options
):
    """驗收標準 4：非法 rank 或 alpha 不得新增、替換或清空梯度與參數 hook。"""
    model.train(training)
    _t03_reject_preserving_parameter_state(
        model, monkeypatch, strategy, populated,
        head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options,
    )


@pytest.mark.parametrize('populated', [False, True], ids=['empty', 'existing'])
@pytest.mark.parametrize(
    ('strategy', 'training', 'options'),
    [
        pytest.param('unknown', True, {}, id='unknown-defaults'),
        pytest.param('unknown', True, {'rank': 2, 'alpha': 4}, id='unknown-custom'),
        pytest.param('partial', False, {'rank': 2, 'alpha': 4}, id='partial-custom'),
        pytest.param('partial', True, {}, id='partial-defaults'),
        pytest.param('', False, {'rank': 8, 'alpha': 16}, id='empty-explicit'),
        pytest.param('', True, {}, id='empty-defaults'),
    ],
)
def test_c4_unknown_strategy_preserves_parameter_hooks_and_gradients(
    model, monkeypatch, populated, strategy, training, options
):
    """驗收標準 4：拒絕未知策略時保留參數 hook 的身分、移除功能及梯度原狀。"""
    model.train(training)
    _t03_reject_preserving_parameter_state(
        model, monkeypatch, strategy, populated,
        head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options,
    )


@pytest.mark.parametrize('populated', [False, True], ids=['empty', 'existing'])
@pytest.mark.parametrize(
    ('model', 'layer_index', 'missing', 'training', 'options'),
    [
        pytest.param(1, 0, ('q_proj',), True, {}, id='single-q-train-defaults'),
        pytest.param(
            1, 0, ('q_proj',), False, {'rank': 2, 'alpha': 4}, id='single-q-eval-custom'
        ),
        pytest.param(1, 0, ('v_proj',), False, {}, id='single-v-eval-defaults'),
        pytest.param(
            1, 0, ('v_proj',), True, {'rank': 2, 'alpha': 4}, id='single-v-train-custom'
        ),
        pytest.param(1, 0, ('q_proj', 'v_proj'), True, {}, id='single-both'),
        pytest.param(2, 0, ('q_proj',), False, {}, id='first-q'),
        pytest.param(
            2, 0, ('v_proj',), True, {'rank': 2, 'alpha': 4}, id='first-v'
        ),
        pytest.param(2, 1, ('q_proj',), False, {}, id='second-q'),
        pytest.param(
            2, 1, ('v_proj',), True, {'rank': 2, 'alpha': 4}, id='second-v'
        ),
        pytest.param(2, 0, ('q_proj', 'v_proj'), False, {}, id='first-both'),
        pytest.param(
            2, 1, ('q_proj', 'v_proj'), True, {'rank': 2, 'alpha': 4}, id='second-both'
        ),
    ],
    indirect=['model'],
)
def test_c3_missing_targets_preserve_parameter_hooks_and_gradients(
    model, monkeypatch, populated, layer_index, missing, training, options
):
    """驗收標準 3：缺少任一層投影時，掛載前拒絕且完整保留參數 hook 與梯度。"""
    model.train(training)
    attentions = [
        module for module in model.backbone.modules()
        if {'q_proj', 'v_proj'} <= set(module._modules)
    ]
    assert len(attentions) == model.backbone.config.num_hidden_layers
    attention = attentions[layer_index]
    for projection in missing:
        delattr(attention, projection)
    assert all(projection not in attention._modules for projection in missing)
    _t03_reject_preserving_parameter_state(
        model, monkeypatch, 'lora', populated,
        head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options,
    )


@pytest.mark.parametrize('model', [2], indirect=True)
@pytest.mark.parametrize('training', [True, False], ids=['train', 'eval'])
@pytest.mark.parametrize(
    ('head_lr', 'backbone_lr', 'options', 'rank', 'alpha'),
    [
        pytest.param(HEAD_LR, BACKBONE_LR, {}, 8, 16, id='defaults'),
        pytest.param(
            HEAD_LR, BACKBONE_LR, {'rank': 2, 'alpha': 4}, 2, 4, id='rank-2-alpha-4'
        ),
        pytest.param(
            0.002, 0.0003, {'rank': 8, 'alpha': 16}, 8, 16, id='explicit-defaults'
        ),
        pytest.param(HEAD_LR, 0.00000001, {'rank': 1}, 1, 16, id='small-default-alpha'),
        pytest.param(HEAD_LR, 0.000999, {'alpha': 1}, 8, 1, id='near-head-default-rank'),
        pytest.param(
            0.002, 0.0003, {'rank': 4, 'alpha': 12}, 4, 12, id='alternate-custom'
        ),
        pytest.param(
            0.000002, 0.000001, {'rank': 1, 'alpha': 1}, 1, 1, id='minimum-integers'
        ),
    ],
)
def test_c3_multilayer_lora_immediate_mode_groups_and_gradient_paths(
    model, training, head_lr, backbone_lr, options, rank, alpha
):
    """驗收標準 3：兩層 LoRA 立即保留模式，逐層驗證合法設定、分組與反向梯度。"""
    model.train(training)
    assert all(module.training is training for module in model.modules())
    attentions = [
        module for module in model.backbone.modules()
        if {'q_proj', 'v_proj'} <= set(module._modules)
    ]
    assert len(attentions) == 2
    targets = {
        (index, projection): getattr(attention, projection)
        for index, attention in enumerate(attentions)
        for projection in ('q_proj', 'v_proj')
    }
    assert len({id(base) for base in targets.values()}) == 4
    original = tuple(model.backbone.parameters())
    head = tuple(model.head.parameters())
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'lora', head_lr=head_lr, backbone_lr=backbone_lr, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'lora', head_lr=head_lr, backbone_lr=backbone_lr, **options)
    assert model.training is training
    assert all(module.training is training for module in model.modules())
    layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
    assert len(layers) == 4
    assert {id(layer.get_base_layer()) for layer in layers} == {
        id(base) for base in targets.values()
    }
    adapters = {}
    for (index, projection), base in targets.items():
        layer = getattr(attentions[index], projection)
        assert isinstance(layer, LoraLayer), (index, projection)
        assert layer.get_base_layer() is base, (index, projection)
        assert len(layer.lora_A) == 1
        assert set(layer.lora_A) == set(layer.lora_B)
        adapter = next(iter(layer.lora_A))
        assert layer.r[adapter] == rank, (index, projection)
        assert layer.lora_alpha[adapter] == alpha, (index, projection)
        assert layer.scaling[adapter] == alpha / rank, (index, projection)
        a = layer.lora_A[adapter].weight
        b = layer.lora_B[adapter].weight
        assert isinstance(a, torch.nn.Parameter)
        assert isinstance(b, torch.nn.Parameter)
        assert a.shape == (rank, base.in_features)
        assert b.shape == (base.out_features, rank)
        assert a.requires_grad and b.requires_grad
        adapters[index, projection] = (a, b)

    adapter_parameters = tuple(p for pair in adapters.values() for p in pair)
    assert len({id(p) for p in adapter_parameters}) == 8
    assert head
    assert {id(p) for p in model.head.parameters()} == {id(p) for p in head}
    assert all(p.requires_grad for p in head)
    assert all(not p.requires_grad for p in original)
    expected = {id(p): head_lr for p in (*head, *adapter_parameters)}
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)

    model.train()
    assert all(not p.requires_grad for p in original)
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    _backward(model)
    _assert_gradients(head)
    for index in range(2):
        for projection in ('q_proj', 'v_proj'):
            _assert_gradients(adapters[index, projection])
    assert all(p.grad is None for p in original)


def _t03_serial_hook(*args, **kwargs):
    return None


def _t03_archive(model):
    from io import BytesIO

    stream = BytesIO()
    torch.save(
        (model, [vars(m) for m in model.modules()], vars(model.backbone.config)),
        stream,
    )
    return stream.getvalue()


def _t03_check_archive(model, monkeypatch, strategy, populated, **options):
    from torch.utils.hooks import RemovableHandle

    config = model.backbone.config
    modules = tuple(model.modules())
    handles = []
    if populated:
        model.head.register_buffer('t03_buffer', torch.arange(3), persistent=False)
        model.backbone.t03_extra = {'nested': [{'values': [1, 2]}]}
        for module in modules:
            for kind in (
                'forward_pre', 'forward', 'full_backward_pre', 'full_backward',
                'state_dict_pre', 'state_dict_post', 'load_state_dict_pre',
                'load_state_dict_post',
            ):
                register = getattr(module, f'register_{kind}_hook')
                handles.append(register(_t03_serial_hook))

    registries = [
        (m, key, reg, tuple(reg.items()))
        for m in modules
        for key, reg in vars(m).items()
        if 'hook' in key and isinstance(reg, dict)
    ]
    before = _t03_archive(model)
    params = _t03_parameter_state(model)
    targets = {
        id(obj) for obj in (*modules, config, *model.parameters(), *model.buffers())
    }
    registry_ids = {id(reg) for _, _, reg, _ in registries}
    events = []

    def watch(cls, key):
        original = getattr(cls, key)

        def record(obj, *args, **kwargs):
            if id(obj) in targets:
                events.append((type(obj).__name__, key, args[:1]))
            return original(obj, *args, **kwargs)

        monitor.setattr(cls, key, record)

    remove = RemovableHandle.remove

    def watch_remove(handle):
        if id(handle.hooks_dict_ref()) in registry_ids:
            events.append(('remove', handle.id))
        return remove(handle)

    with monkeypatch.context() as monitor:
        for cls in (torch.nn.Module, type(config), torch.Tensor, torch.nn.Parameter):
            for key in ('__setattr__', '__delattr__'):
                watch(cls, key)
        for key in dir(torch.nn.Module):
            if key.startswith(('register_', '_register_')) and key.endswith('_hook'):
                watch(torch.nn.Module, key)
        for method in ('register_buffer', 'register_parameter', 'add_module', 'register_module'):
            watch(torch.nn.Module, method)
        monitor.setattr(RemovableHandle, 'remove', watch_remove)
        parameter_events = _t03_watch_parameter_changes(model, monitor)
        _t03_assert_rejected_without_changes(
            model, monkeypatch, strategy,
            **{'head_lr': HEAD_LR, 'backbone_lr': BACKBONE_LR, **options},
        )

    assert not events, (strategy, options, events)
    assert not parameter_events, (strategy, options, parameter_events)
    assert model.backbone.config is config
    _t03_assert_parameter_state(model, params)
    for module, key, registry, entries in registries:
        assert getattr(module, key) is registry, key
        assert tuple(registry) == tuple(k for k, _ in entries), key
        for k, callback in entries:
            assert registry[k] is callback, (key, k)
    assert _t03_archive(model) == before, (strategy, options, populated)
    for handle in handles:
        registry = handle.hooks_dict_ref()
        assert id(registry) in registry_ids and handle.id in registry
        handle.remove()
        assert handle.id not in registry


def test_c3_missing_projection_archive(model, monkeypatch):
    """驗收標準 3：缺少投影時保留所有模組設定、張量及各類 hook。"""
    for populated in (False, True):
        for projection in ('q_proj', 'v_proj'):
            case = deepcopy(model)
            attention = next(
                m for m in case.backbone.modules() if projection in m._modules
            )
            delattr(attention, projection)
            _t03_check_archive(case, monkeypatch, 'lora', populated)


def test_c4_rejection_archive(model, monkeypatch):
    """驗收標準 4：非法設定及未知策略不得改寫模型或增刪 hook。"""
    for populated in (False, True):
        for strategy in ('linear_probe', 'full', 'lora'):
            for options in (
                {'backbone_lr': 0.0},
                {'backbone_lr': HEAD_LR},
                {'backbone_lr': 0.002, 'rank': 2, 'alpha': 4},
                {'rank': 0},
                {'alpha': 0},
            ):
                _t03_check_archive(
                    deepcopy(model), monkeypatch, strategy, populated, **options
                )
        _t03_check_archive(deepcopy(model), monkeypatch, 'unknown', populated)


def _t03_projection_sites(model):
    attentions = [
        (path, module)
        for path, module in model.backbone.named_modules()
        if {'q_proj', 'v_proj'} <= set(module._modules)
    ]
    assert len(attentions) == model.backbone.config.num_hidden_layers
    return [
        (path, attention, name, getattr(attention, name))
        for path, attention in attentions
        for name in ('q_proj', 'v_proj')
    ]


def _t03_verify_projection_sites(model, backbone, sites, rank, alpha):
    mounted = []
    parameters = []
    assert any(module is backbone for module in model.backbone.modules())
    for path, attention, name, base in sites:
        assert backbone.get_submodule(path) is attention, (path, name)
        layer = getattr(attention, name)
        assert attention._modules[name] is layer, (path, name)
        assert isinstance(layer, LoraLayer), (path, name)
        assert layer.get_base_layer() is base, (path, name)
        assert len(layer.lora_A) == 1
        assert set(layer.lora_A) == set(layer.lora_B)
        adapter = next(iter(layer.lora_A))
        assert layer.r[adapter] == rank
        assert layer.lora_alpha[adapter] == alpha
        assert layer.scaling[adapter] == alpha / rank
        a = layer.lora_A[adapter].weight
        b = layer.lora_B[adapter].weight
        assert isinstance(a, torch.nn.Parameter)
        assert isinstance(b, torch.nn.Parameter)
        assert a.shape == (rank, base.in_features)
        assert b.shape == (base.out_features, rank)
        assert a.requires_grad and b.requires_grad
        mounted.append(layer)
        parameters.extend((a, b))
    assert len({id(layer) for layer in mounted}) == len(sites)
    assert {id(m) for m in model.modules() if isinstance(m, LoraLayer)} == {
        id(layer) for layer in mounted
    }
    assert len({id(p) for p in parameters}) == 2 * len(sites)
    return tuple(mounted), tuple(parameters)


def _t03_site_cases():
    for head_lr, backbone_lr in LEARNING_RATES:
        for option in _T03_VALID_OPTIONS:
            yield head_lr, backbone_lr, option.values[0]
    yield HEAD_LR, 0.00000001, {'rank': 1}
    yield HEAD_LR, 0.000999, {'alpha': 1}
    yield 0.000002, 0.000001, {'rank': 1, 'alpha': 1}


@pytest.mark.parametrize('model', [1, 2], indirect=True)
@pytest.mark.parametrize('training', [True, False], ids=['train', 'eval'])
def test_c3_lora_original_attention_projection_identity(model, training):
    """驗收標準 3：逐層核對原注意力投影的實際掛載位置、模式、參數與梯度。"""
    cases = list(_t03_site_cases())
    for option in _T03_OPEN_INTERVAL_CASES:
        initial, backbone_lr, options = option.values
        if initial is training:
            cases.append((HEAD_LR, backbone_lr, options))
    for head_lr, backbone_lr, options in cases:
        case = deepcopy(model)
        case.train(training)
        backbone = case.backbone
        sites = _t03_projection_sites(case)
        assert len({id(base) for _, _, _, base in sites}) == len(sites)
        original = tuple(backbone.parameters())
        head = tuple(case.head.parameters())
        rank = options.get('rank', 8)
        alpha = options.get('alpha', 16)
        saved_state = _t03_state_before(case)
        optimizer = configure_strategy(
            case, 'lora', head_lr=head_lr, backbone_lr=backbone_lr, **options
        )
        _t03_immediate_contract(saved_state, optimizer, case, 'lora', head_lr=head_lr, backbone_lr=backbone_lr, **options)
        assert all(m.training is training for m in case.modules())
        layers, adapters = _t03_verify_projection_sites(
            case, backbone, sites, rank, alpha
        )
        expected = {id(p): head_lr for p in (*head, *adapters)}
        assert head and len(expected) == len(head) + len(adapters)
        assert {id(p) for p in case.head.parameters()} == {id(p) for p in head}
        assert all(not p.requires_grad for p in original)
        _assert_trainable(case, expected)
        _assert_optimizer(optimizer, expected)
        for mode in (not training, training):
            case.train(mode)
            assert all(m.training is mode for m in case.modules())
            current_layers, current_adapters = _t03_verify_projection_sites(
                case, backbone, sites, rank, alpha
            )
            assert tuple(map(id, current_layers)) == tuple(map(id, layers))
            assert tuple(map(id, current_adapters)) == tuple(map(id, adapters))
            assert all(not p.requires_grad for p in original)
            _assert_trainable(case, expected)
            _assert_optimizer(optimizer, expected)
            _backward(case)
            _assert_gradients(head)
            _assert_gradients(adapters)
            assert all(p.grad is None for p in original)


@pytest.mark.parametrize('model', [1, 2], indirect=True)
@pytest.mark.parametrize('populated', [False, True], ids=['empty', 'existing'])
def test_c3_missing_targets_complete_archive(model, monkeypatch, populated):
    """驗收標準 3：單層及多層缺少任一或兩個投影時，完整保留模型與設定。"""
    for index in range(model.backbone.config.num_hidden_layers):
        for missing in (('q_proj',), ('v_proj',), ('q_proj', 'v_proj')):
            for training in (True, False):
                for options in ({}, {'rank': 2, 'alpha': 4}):
                    case = deepcopy(model)
                    case.train(training)
                    sites = _t03_projection_sites(case)
                    attention = sites[2 * index][1]
                    for name in missing:
                        delattr(attention, name)
                    assert all(name not in attention._modules for name in missing)
                    _t03_check_archive(
                        case, monkeypatch, 'lora', populated, **options
                    )


def _t03_invalid_archive_options():
    for head_lr, backbone_lr in (
        (HEAD_LR, 0.0),
        (HEAD_LR, HEAD_LR),
        (HEAD_LR, 0.002),
        (HEAD_LR, -0.000001),
        (0.0, BACKBONE_LR),
        (-0.000001, BACKBONE_LR),
        (HEAD_LR, 0.001001),
        (0.002, 0.002),
        (0.0002, 0.0002),
        (0.0002, 0.0003),
    ):
        for options in ({}, {'rank': 8, 'alpha': 16}, {'rank': 2, 'alpha': 4}):
            yield {'head_lr': head_lr, 'backbone_lr': backbone_lr, **options}
    for key, other, defaults in (
        ('rank', 'alpha', (16, 4)),
        ('alpha', 'rank', (8, 2)),
    ):
        for value in (0, -1, 1.5, 2.5):
            yield {key: value}
            for valid in defaults:
                yield {key: value, other: valid}
    yield {'backbone_lr': 0.002, 'rank': 0, 'alpha': -1}


@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize('populated', [False, True], ids=['empty', 'existing'])
def test_c4_invalid_options_complete_archive(model, monkeypatch, strategy, populated):
    """驗收標準 4：非法學習率、低秩設定及多項非法組合均保留完整模型與設定。"""
    for training in (True, False):
        for options in _t03_invalid_archive_options():
            case = deepcopy(model)
            case.train(training)
            _t03_check_archive(case, monkeypatch, strategy, populated, **options)


@pytest.mark.parametrize('populated', [False, True], ids=['empty', 'existing'])
def test_c4_unknown_names_complete_archive(model, monkeypatch, populated):
    """驗收標準 4：未知策略及空字串在各種合法設定下均不得增刪模型屬性或修改設定。"""
    for strategy in ('unknown', 'partial', '', 'FULL', 'LoRA', ' linear_probe ', 'full ', ' lora'):
        for training in (True, False):
            for options in ({}, {'rank': 8, 'alpha': 16}, {'rank': 2, 'alpha': 4}):
                case = deepcopy(model)
                case.train(training)
                _t03_check_archive(case, monkeypatch, strategy, populated, **options)


def _t03_original_weight_snapshot(module):
    return [
        (owner, name, parameter, parameter.detach().clone())
        for owner in module.modules()
        for name, parameter in owner.named_parameters(recurse=False)
    ]


def _t03_assert_original_weights(module, snapshot, extra=()):
    owners = {id(owner) for owner in module.modules()}
    expected = {id(parameter) for _, _, parameter, _ in snapshot}
    assert expected.isdisjoint({id(parameter) for parameter in extra})
    expected.update(id(parameter) for parameter in extra)
    assert {id(parameter) for parameter in module.parameters()} == expected
    for owner, name, parameter, value in snapshot:
        assert id(owner) in owners, name
        assert owner.get_parameter(name) is parameter, name
        torch.testing.assert_close(parameter.detach(), value, rtol=0, atol=0)


def _t03_check_preserved_weights(model, strategy, training, options):
    model.train(training)
    backbone = model.backbone
    original_backbone = _t03_original_weight_snapshot(backbone)
    original_head = _t03_original_weight_snapshot(model.head)
    assert original_backbone and original_head
    sites = _t03_projection_sites(model) if strategy == 'lora' else ()
    initial_reference = deepcopy(model)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, strategy, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, strategy, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options)
    initial_adapters = None
    for after_train in (False, True):
        if after_train:
            model.train()
        mode = True if after_train else training
        adapters = ()
        if strategy == 'lora':
            layers, adapters = _t03_verify_projection_sites(
                model, backbone, sites, options.get('rank', 8), options.get('alpha', 16)
            )
            if initial_adapters is None:
                initial_adapters = adapters
            assert tuple(map(id, adapters)) == tuple(map(id, initial_adapters))
            for layer in layers:
                key = next(iter(layer.lora_A))
                assert layer.scaling[key] == options.get('alpha', 16) / options.get('rank', 8)
        else:
            assert model.backbone is backbone
        _t03_assert_original_weights(model.backbone, original_backbone, adapters)
        _t03_assert_original_weights(model.head, original_head)
        _t03_assert_original_weights(model, original_backbone + original_head, adapters)
        if strategy == 'linear_probe':
            assert all(not module.training for module in model.backbone.modules())
            if after_train:
                assert model.training
                assert all(module.training for module in model.head.modules())
        else:
            assert all(module.training is mode for module in model.modules())
        expected = {id(p): HEAD_LR for _, _, p, _ in original_head}
        expected.update({id(p): HEAD_LR for p in adapters})
        if strategy == 'full':
            expected.update({id(p): BACKBONE_LR for _, _, p, _ in original_backbone})
        _assert_trainable(model, expected)
        _assert_optimizer(optimizer, expected)
    if strategy == 'full':
        _t03_full_reference_gradients(model, initial_reference)
    else:
        model.train()
        _backward(model)
    if strategy == 'linear_probe':
        _t03_probe_path(model, initial_reference)


@pytest.mark.parametrize('model', [1, 2], indirect=True)
@pytest.mark.parametrize('training', [True, False], ids=['train', 'eval'])
def test_c1_linear_probe_preserves_original_backbone_and_weights(model, training):
    """驗收標準 1：設定及再次 train 後保留原始骨幹、參數身分與全部權重。"""
    _t03_check_preserved_weights(model, 'linear_probe', training, {})


@pytest.mark.parametrize('model', [1, 2], indirect=True)
@pytest.mark.parametrize('training', [True, False], ids=['train', 'eval'])
def test_c2_full_preserves_original_backbone_and_weights(model, training):
    """驗收標準 2：全參數解凍及再次 train 後維持原始骨幹與各參數權重。"""
    _t03_check_preserved_weights(model, 'full', training, {})


@pytest.mark.parametrize('model', [1, 2], indirect=True)
@pytest.mark.parametrize('training', [True, False], ids=['train', 'eval'])
@pytest.mark.parametrize('options', [{}, {'rank': 2, 'alpha': 4}], ids=['defaults', 'rank-2-alpha-4'])
def test_c3_lora_preserves_original_weights_and_scaling(model, training, options):
    """驗收標準 3：掛載及再次 train 後保留原參數與權重，核對實際縮放倍率。"""
    _t03_check_preserved_weights(model, 'lora', training, options)


def _t03_asymmetric_tensor(reference, offset, amplitude):
    index = torch.arange(
        reference.numel(), dtype=reference.dtype, device=reference.device
    ).reshape_as(reference)
    values = ((index * 37 + offset * 19) % 101 - 49.5) / 50.0
    return values * amplitude


def _t03_check_isolated_lora_paths(model, options, training=False):
    model.train(training)
    independent = deepcopy(model)
    backbone = model.backbone
    sites = _t03_projection_sites(model)
    pristine = [deepcopy(site[-1]) for site in sites]
    original = tuple(backbone.parameters())
    head = tuple(model.head.parameters())
    rank = options.get('rank', 8)
    alpha = options.get('alpha', 16)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, 'lora', head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, 'lora', head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options)
    if not training:
        assert all(not module.training for module in model.modules())
    assert all(module.training is training for module in model.modules())
    layers, adapters = _t03_verify_projection_sites(model, backbone, sites, rank, alpha)
    expected = {id(p): HEAD_LR for p in (*head, *adapters)}
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    branches = []
    for (path, _, name, _), layer in zip(sites, layers):
        key = next(iter(layer.lora_A))
        assert layer.scaling[key] == alpha / rank, (path, name)
        branches.append((path, name, layer.lora_A[key].weight, layer.lora_B[key].weight))
    assert len(branches) == 2 * backbone.config.num_hidden_layers
    pixels = _t03_asymmetric_tensor(torch.empty(2, 3, 28, 28), 42, 1.0)
    with torch.no_grad():
        for _, _, a, b in branches:
            a.zero_()
            b.zero_()
        untouched = independent(pixels).detach().clone()
        baseline = model(pixels).detach().clone()
        torch.testing.assert_close(baseline, untouched, rtol=1e-5, atol=1e-7)
    assert isinstance(baseline, torch.Tensor)
    assert torch.isfinite(baseline).all()
    for index, (path, name, a, b) in enumerate(branches):
        with torch.no_grad():
            a.copy_(_t03_asymmetric_tensor(a, 42 + 2 * index, 0.17))
            b.copy_(_t03_asymmetric_tensor(b, 43 + 2 * index, 0.13))
        _t03_projected_update(layers[index], pristine[index], a, b, alpha, rank)
        model.zero_grad(set_to_none=True)
        logits = model(pixels)
        assert isinstance(logits, torch.Tensor)
        assert logits.shape == baseline.shape
        assert torch.isfinite(logits).all(), (path, name)
        assert torch.any(logits.detach() != baseline), (path, name)
        coefficients = _t03_asymmetric_tensor(logits, 73 + index, 1.0)
        (logits * coefficients).sum().backward()
        _assert_effective_head(model)
        _assert_gradients(head)
        _assert_gradients((a, b))
        for label, parameter in (('A', a), ('B', b)):
            assert torch.isfinite(parameter.grad).all(), (path, name, label)
            assert torch.count_nonzero(parameter.grad).item() > 0, (path, name, label)
        assert all(parameter.grad is None for parameter in original)
        with torch.no_grad():
            a.zero_()
            b.zero_()
            restored = model(pixels)
        torch.testing.assert_close(restored, baseline, rtol=0, atol=0)
        torch.testing.assert_close(restored, untouched, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize('model', [1, 2], indirect=True)
@pytest.mark.parametrize('options', _T03_VALID_OPTIONS)
def test_c3_lora_each_projection_changes_logits_and_has_effective_gradients(model, options):
    """驗收標準 3：逐一啟用各層 q/v 低秩分支，確認分類輸出改變且 A/B 均收到非零梯度。"""
    _t03_check_isolated_lora_paths(model, options)


@pytest.mark.parametrize('model', [1, 2], indirect=True)
@pytest.mark.parametrize(
    'options',
    _T03_VALID_OPTIONS,
)
def test_c3_lora_isolated_effective_gradients_in_train_mode(model, options):
    """驗收標準 3：train 模式逐分支確認投影影響 logits 且 A/B 梯度有效。"""
    _t03_check_isolated_lora_paths(model, options, training=True)


def _t03_check_head_after_eval_to_train(model, strategy, options):
    model.eval()
    initial_original = tuple(model.backbone.parameters())
    reference = deepcopy(model) if strategy == 'full' else None
    head = tuple(model.head.named_parameters())
    backbone = model.backbone
    sites = _t03_projection_sites(model) if strategy == 'lora' else ()
    initial_reference = deepcopy(model)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, strategy, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options
    )
    _t03_immediate_contract(saved_state, optimizer, model, strategy, head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, **options)
    expected = {id(p): HEAD_LR for _, p in head}
    initial_adapters = ()
    if strategy == 'full':
        expected.update({id(p): BACKBONE_LR for p in initial_original})
    elif strategy == 'lora':
        _, initial_adapters = _t03_verify_projection_sites(
            model, backbone, sites, options.get('rank', 8), options.get('alpha', 16)
        )
        expected.update({id(p): HEAD_LR for p in initial_adapters})

    def assert_groups():
        assert {id(p) for p in model.head.parameters()} == {id(p) for _, p in head}
        assert all(p.requires_grad is (strategy == 'full') for p in initial_original)
        _assert_trainable(model, expected)
        _assert_optimizer(optimizer, expected)

    assert_groups()
    model.eval()
    assert_groups()
    model.train()
    assert_groups()
    if strategy == 'lora':
        assert all(not p.requires_grad for p in initial_original)
        _assert_optimizer(optimizer, {id(p): HEAD_LR for p in model.parameters() if p.requires_grad})
    assert model.training
    assert model.head.training
    if strategy == 'linear_probe':
        assert not model.backbone.training
    else:
        assert model.backbone.training
    if strategy == 'lora':
        layers, adapters = _t03_verify_projection_sites(
            model, backbone, sites, options.get('rank', 8), options.get('alpha', 16)
        )
        assert tuple(map(id, adapters)) == tuple(map(id, initial_adapters))
        assert len(layers) == 2 * backbone.config.num_hidden_layers
    pixels = _t03_asymmetric_tensor(torch.empty(2, 3, 28, 28), 42, 1.0)
    model.zero_grad(set_to_none=True)
    logits = model(pixels)
    assert isinstance(logits, torch.Tensor)
    assert torch.isfinite(logits).all()
    coefficients = _t03_asymmetric_tensor(logits, 73, 1.0)
    (logits * coefficients).sum().backward()
    assert_groups()
    if reference is not None:
        reference.train()
        reference.zero_grad(set_to_none=True)
        (reference(pixels) * coefficients).sum().backward()
        actual = dict(model.named_parameters())
        assert set(actual) == set(dict(reference.named_parameters()))
        nonzero = False
        for key, parameter in reference.named_parameters():
            if parameter.grad is None:
                assert actual[key].grad is None
                continue
            assert torch.isfinite(parameter.grad).all(), key
            if key.startswith('backbone.') and torch.count_nonzero(parameter.grad).item():
                nonzero = True
            torch.testing.assert_close(actual[key].grad, parameter.grad, rtol=1e-5, atol=1e-8)
        assert nonzero
    assert head
    _assert_gradients(tuple(parameter for _, parameter in head))
    for name, parameter in head:
        assert torch.isfinite(parameter.grad).all(), (strategy, name)
        assert torch.count_nonzero(parameter.grad).item() > 0, (strategy, name)
    if strategy == 'lora':
        _assert_gradients(adapters)
        assert all(p.grad is None for p in initial_original)
        for (path, _, name, _), layer in zip(sites, layers):
            key = next(iter(layer.lora_A))
            a = layer.lora_A[key].weight
            b = layer.lora_B[key].weight
            assert torch.isfinite(a.grad).all(), (path, name, 'A')
            assert torch.isfinite(b.grad).all(), (path, name, 'B')
            assert (
                torch.count_nonzero(a.grad).item() > 0
                or torch.count_nonzero(b.grad).item() > 0
            ), (path, name, '初始化後 A/B 梯度均為零')
    if strategy == 'linear_probe':
        _t03_probe_path(model, initial_reference)


@pytest.mark.parametrize('model', [1, 2], indirect=True)
def test_c1_linear_probe_effective_head_gradients_after_eval_to_train(model):
    """驗收標準 1：從 eval 切回 train 後分類頭權重與偏置均有有限非零梯度。"""
    _t03_check_head_after_eval_to_train(model, 'linear_probe', {})


@pytest.mark.parametrize('model', [1, 2], indirect=True)
def test_c2_full_effective_head_gradients_after_eval_to_train(model):
    """驗收標準 2：全量微調從 eval 切回 train 後分類頭各參數梯度有效。"""
    _t03_check_head_after_eval_to_train(model, 'full', {})


@pytest.mark.parametrize('model', [1, 2], indirect=True)
@pytest.mark.parametrize(
    'options',
    _T03_VALID_OPTIONS,
)
def test_c3_lora_initial_effective_gradients_after_eval_to_train(model, options):
    """驗收標準 3：從 eval 切回 train 後分類頭及各未改寫初始化的低秩分支均有有效梯度。"""
    _t03_check_head_after_eval_to_train(model, 'lora', options)


def _t03_watch_registry_writes(model):
    from collections import OrderedDict

    events = []
    watched = {}

    def observe(base, operation):
        original = getattr(base, operation)

        def recorded(self, *args, **kwargs):
            if id(self) in watched:
                events.append((*watched[id(self)], operation))
            return original(self, *args, **kwargs)

        return recorded

    operations = (
        '__setitem__', '__delitem__', '__ior__', 'clear', 'pop',
        'popitem', 'setdefault', 'update', 'move_to_end',
    )
    classes = {
        base: type(
            f'_T03Observed{base.__name__}',
            (base,),
            {name: observe(base, name) for name in operations if hasattr(base, name)},
        )
        for base in (dict, OrderedDict)
    }
    for path, module in tuple(model.named_modules()):
        for name, registry in tuple(vars(module).items()):
            if name not in ('_modules', '_parameters', '_buffers') and '_hooks' not in name:
                continue
            if not isinstance(registry, dict):
                continue
            base = OrderedDict if isinstance(registry, OrderedDict) else dict
            observed = classes[base](registry)
            object.__setattr__(module, name, observed)
            watched[id(observed)] = (path, name)
    return events


def _t03_assert_registry_rejection(model, strategy, populated, options):
    events = _t03_watch_registry_writes(model)
    if populated:
        for module in (model, model.backbone, model.head):
            module.register_forward_pre_hook(lambda module, args: None)
            module.register_forward_hook(lambda module, args, output: None)
            module.register_full_backward_hook(lambda module, grad_in, grad_out: None)
        events.clear()
    kwargs = {'head_lr': HEAD_LR, 'backbone_lr': BACKBONE_LR, **options}
    with pytest.MonkeyPatch.context() as monitor:
        writes = _monitor_changes(model, monitor)
        _t03_watch_temporary_behavior(model, monitor, writes)
        with _t03_no_writes(model, writes), pytest.raises(ValueError):
            configure_strategy(model, strategy, **kwargs)
        assert not writes, (strategy, kwargs, writes)
    assert not events, (strategy, kwargs, events)


@pytest.mark.parametrize('model', [1, 2], indirect=True)
@pytest.mark.parametrize('populated', [False, True], ids=['empty', 'existing'])
def test_c3_missing_projection_no_transient_registry_writes(model, populated):
    """驗收標準 3：缺少任一層的 q/v 投影時，註冊表不得先異動再復原。"""
    for index in range(model.backbone.config.num_hidden_layers):
        for missing in (('q_proj',), ('v_proj',), ('q_proj', 'v_proj')):
            for training in (True, False):
                for options in ({}, {'rank': 2, 'alpha': 4}):
                    case = deepcopy(model).train(training)
                    attention = _t03_projection_sites(case)[2 * index][1]
                    for name in missing:
                        delattr(attention, name)
                    _t03_assert_registry_rejection(case, 'lora', populated, options)


@pytest.mark.parametrize('populated', [False, True], ids=['empty', 'existing'])
@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora', 'unknown', 'partial', ''])
def test_c4_invalid_options_no_transient_registry_writes(model, strategy, populated):
    """驗收標準 4：非法參數或未知策略被拒絕前，不得暫時增刪或更新註冊表。"""
    for training in (True, False):
        if strategy in ('linear_probe', 'full', 'lora'):
            cases = _t03_invalid_archive_options()
        else:
            cases = ({}, {'rank': 8, 'alpha': 16}, {'rank': 2, 'alpha': 4})
        for options in cases:
            case = deepcopy(model).train(training)
            _t03_assert_registry_rejection(case, strategy, populated, options)


import math


_T03_NEXTAFTER_SCALES = [
    pytest.param(0.0002, False, id='small-eval'),
    pytest.param(0.1, True, id='large-train'),
]


def _t03_check_nextafter_success(model, strategy, head_lr, training, upper):
    backbone_lr = (
        math.nextafter(head_lr, 0.0) if upper else math.nextafter(0.0, head_lr)
    )
    model.train(training)
    backbone = model.backbone
    original = _t03_original_weight_snapshot(backbone)
    head = _t03_original_weight_snapshot(model.head)
    assert original and head
    sites = _t03_projection_sites(model) if strategy == 'lora' else ()
    initial_reference = deepcopy(model)
    saved_state = _t03_state_before(model)
    optimizer = configure_strategy(
        model, strategy, head_lr=head_lr, backbone_lr=backbone_lr
    )
    _t03_immediate_contract(saved_state, optimizer, model, strategy, head_lr=head_lr, backbone_lr=backbone_lr)
    adapters = ()
    if strategy == 'lora':
        layers, adapters = _t03_verify_projection_sites(model, backbone, sites, 8, 16)
        assert len(layers) == 2 * backbone.config.num_hidden_layers
    else:
        assert model.backbone is backbone
    expected = {id(p): head_lr for _, _, p, _ in head}
    expected.update({id(p): head_lr for p in adapters})
    if strategy == 'full':
        expected.update({id(p): backbone_lr for _, _, p, _ in original})
    for after_train in (False, True):
        if after_train:
            model.train()
        if strategy == 'linear_probe':
            assert all(not m.training for m in model.backbone.modules())
            if after_train:
                assert model.training
                assert all(m.training for m in model.head.modules())
        else:
            mode = True if after_train else training
            assert all(m.training is mode for m in model.modules())
        _t03_assert_original_weights(model.backbone, original, adapters)
        _t03_assert_original_weights(model.head, head)
        _t03_assert_original_weights(model, original + head, adapters)
        _assert_trainable(model, expected)
        _assert_optimizer(optimizer, expected)
    _backward(model)
    _assert_gradients(tuple(p for _, _, p, _ in head))
    if strategy == 'full':
        gradients = [p.grad for _, _, p, _ in original if p.grad is not None]
        assert gradients
        assert all(torch.isfinite(g).all() for g in gradients)
        assert any(torch.count_nonzero(g).item() > 0 for g in gradients)
    else:
        assert all(p.grad is None for _, _, p, _ in original)
    if strategy == 'lora':
        _assert_gradients(adapters)
        for (path, _, name, _), layer in zip(sites, layers):
            key = next(iter(layer.lora_A))
            a = layer.lora_A[key].weight.grad
            b = layer.lora_B[key].weight.grad
            assert torch.isfinite(a).all(), (path, name, 'A')
            assert torch.isfinite(b).all(), (path, name, 'B')
            assert (
                torch.count_nonzero(a).item() > 0
                or torch.count_nonzero(b).item() > 0
            ), (path, name, '初始化後 A/B 梯度均為零')
    if strategy == 'full':
        _t03_full_reference_gradients(model, initial_reference)
    else:
        model.train()
        _backward(model)
    if strategy == 'linear_probe':
        _t03_probe_path(model, initial_reference)


@pytest.mark.parametrize(('head_lr', 'training'), _T03_NEXTAFTER_SCALES)
@pytest.mark.parametrize('upper', [False, True], ids=['above-zero', 'below-head'])
def test_c1_linear_probe_nextafter_valid_rates(model, head_lr, training, upper):
    """驗收標準 1：linear_probe 接受不同尺度的最鄰近合法學習率，僅分類頭有有效梯度。"""
    _t03_check_nextafter_success(model, 'linear_probe', head_lr, training, upper)


@pytest.mark.parametrize(('head_lr', 'training'), _T03_NEXTAFTER_SCALES)
@pytest.mark.parametrize('upper', [False, True], ids=['above-zero', 'below-head'])
def test_c2_full_nextafter_valid_rates(model, head_lr, training, upper):
    """驗收標準 2：full 在不同尺度的開區間內緣保留模式、原始參數、精確分組與有效梯度。"""
    _t03_check_nextafter_success(model, 'full', head_lr, training, upper)


@pytest.mark.parametrize(('head_lr', 'training'), _T03_NEXTAFTER_SCALES)
@pytest.mark.parametrize('upper', [False, True], ids=['above-zero', 'below-head'])
def test_c3_lora_nextafter_valid_rates(model, head_lr, training, upper):
    """驗收標準 3：LoRA 在不同尺度的開區間內緣保留模式與掛載，分類頭及各投影均有有效梯度。"""
    _t03_check_nextafter_success(model, 'lora', head_lr, training, upper)


@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize(('head_lr', 'training'), _T03_NEXTAFTER_SCALES)
@pytest.mark.parametrize('upper', [False, True], ids=['below-zero', 'above-head'])
def test_c4_nextafter_invalid_rates_preserve_model(
    model, monkeypatch, strategy, head_lr, training, upper
):
    """驗收標準 4：三種策略拒絕最鄰近的越界學習率，保留模型、參數、既有 hook 與方法。"""
    backbone_lr = (
        math.nextafter(head_lr, math.inf) if upper else math.nextafter(0.0, -math.inf)
    )
    model.train(training)
    _t03_check_archive(
        model, monkeypatch, strategy, True,
        head_lr=head_lr, backbone_lr=backbone_lr,
    )


def _t03_full_reference_gradients(model, reference):
    """比對 full 與設定前獨立參考模型的輸出及逐參數梯度。"""
    assert reference is not model
    pixels = _t03_asymmetric_tensor(torch.empty(2, 3, 28, 28), 42, 1.0)
    reference.train()
    reference.zero_grad(set_to_none=True)
    expected_logits = reference(pixels.clone())
    assert isinstance(expected_logits, torch.Tensor)
    assert torch.isfinite(expected_logits).all()
    coefficients = _t03_asymmetric_tensor(expected_logits, 73, 1.0)
    (expected_logits * coefficients).sum().backward()
    _assert_effective_head(reference)

    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(pixels.clone())
    assert isinstance(logits, torch.Tensor)
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, expected_logits, rtol=1e-5, atol=1e-8)
    (logits * coefficients).sum().backward()
    _assert_effective_head(model)

    expected = dict(reference.named_parameters())
    actual = dict(model.named_parameters())
    assert set(actual) == set(expected)
    backbone_nonzero = False
    for name, parameter in expected.items():
        current = actual[name]
        assert current is not parameter, name
        assert (current.grad is None) == (parameter.grad is None), name
        if parameter.grad is None:
            continue
        _assert_gradients((parameter, current))
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.isfinite(current.grad).all(), name
        torch.testing.assert_close(
            current.grad, parameter.grad, rtol=1e-5, atol=1e-8
        )
        if name.startswith('backbone.') and torch.count_nonzero(parameter.grad).item() > 0:
            assert torch.count_nonzero(current.grad).item() > 0, name
            backbone_nonzero = True
    assert backbone_nonzero, '骨幹至少須有一個非零梯度'


def _t03_all_initial_branches(model):
    """檢查既有反向傳播產生的每對 LoRA 初始梯度。"""
    for path, layer in model.named_modules():
        if not isinstance(layer, LoraLayer):
            continue
        assert set(layer.lora_A) == set(layer.lora_B), path
        for key in layer.lora_A:
            a = layer.lora_A[key].weight
            b = layer.lora_B[key].weight
            _assert_gradients((a, b))
            assert torch.isfinite(a.grad).all(), (path, key, 'A')
            assert torch.isfinite(b.grad).all(), (path, key, 'B')
            assert (
                torch.count_nonzero(a.grad).item() > 0
                or torch.count_nonzero(b.grad).item() > 0
            ), (path, key, '初始化後 A/B 梯度均為零')


def _t03_probe_path(model, reference):
    """以設定前的獨立模型核對 linear probe 的影像路徑與分類頭梯度。"""
    assert model is not reference
    assert model.backbone is not reference.backbone
    assert model.head is not reference.head
    pixels = _t03_asymmetric_tensor(
        torch.empty(2, 3, 28, 28, device='cpu', dtype=torch.float32), 42, 1.0
    )
    modes = [(module, module.training) for root in (model, reference) for module in root.modules()]
    saved_grads = [(p, p.grad) for p in model.parameters()]
    try:
        with torch.enable_grad():
            for training in (False, True):
                reference.train(training)
                reference.backbone.eval()
                model.train(training)
                assert model.training is training
                assert model.head.training is training
                assert all(not m.training for m in model.backbone.modules())
                assert all(not p.requires_grad for p in model.backbone.parameters())
                assert all(p.requires_grad for p in model.head.parameters())
                model.zero_grad(set_to_none=True)
                expected_logits = reference(pixels.clone())
                assert isinstance(expected_logits, torch.Tensor)
                assert torch.isfinite(expected_logits).all()
                coefficients = _t03_asymmetric_tensor(expected_logits, 73, 1.0)
                expected_grads = torch.autograd.grad(
                    (expected_logits * coefficients).sum(),
                    (reference.head.weight, reference.head.bias),
                )
                logits = model(pixels.clone())
                assert isinstance(logits, torch.Tensor)
                assert torch.isfinite(logits).all()
                torch.testing.assert_close(
                    logits, expected_logits.detach(), rtol=1e-5, atol=1e-7
                )
                (logits * coefficients).sum().backward()
                for name, expected_grad in zip(('weight', 'bias'), expected_grads):
                    parameter = getattr(model.head, name)
                    assert parameter is not getattr(reference.head, name)
                    assert parameter.grad is not None, (training, name)
                    for grad in (expected_grad, parameter.grad):
                        assert torch.isfinite(grad).all(), (training, name)
                        assert torch.count_nonzero(grad).item() > 0, (training, name)
                    torch.testing.assert_close(
                        parameter.grad, expected_grad, rtol=1e-5, atol=1e-7
                    )
                assert all(p.grad is None for p in model.backbone.parameters())
                assert all(not p.requires_grad for p in model.backbone.parameters())
                assert all(not m.training for m in model.backbone.modules())
                assert model.head.training is training
    finally:
        for parameter, grad in saved_grads:
            parameter.grad = grad
        for module, training in modes:
            module.training = training


def _t03_projected_update(layer, pristine, a, b, alpha, rank):
    """以獨立線性運算核對 LoRA 投影的實際縮放及 A/B 梯度。"""
    assert isinstance(layer, LoraLayer)
    assert pristine is not layer
    assert a.requires_grad and b.requires_grad
    weight = pristine.weight.detach().clone()
    bias = None if pristine.bias is None else pristine.bias.detach().clone()
    x = _t03_asymmetric_tensor(
        torch.empty(2, 5, weight.shape[1], device='cpu', dtype=torch.float32),
        57,
        0.83,
    )
    with torch.enable_grad():
        ref_a = a.detach().clone().requires_grad_(True)
        ref_b = b.detach().clone().requires_grad_(True)
        base = torch.nn.functional.linear(x, weight, bias)
        low_rank = torch.nn.functional.linear(x, ref_a)
        update = torch.nn.functional.linear(low_rank, ref_b)
        expected = base + (alpha / rank) * update
        assert torch.isfinite(expected).all()
        assert torch.count_nonzero(update).item() > 0
        coefficients = _t03_asymmetric_tensor(expected, 89, 0.91)
        expected_grads = torch.autograd.grad(
            (expected * coefficients).sum(), (ref_a, ref_b)
        )
        actual = layer(x.clone())
        assert isinstance(actual, torch.Tensor)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(
            actual, expected.detach(), rtol=1e-5, atol=1e-7
        )
        actual_grads = torch.autograd.grad(
            (actual * coefficients).sum(), (a, b)
        )
        for name, actual_grad, expected_grad in zip(
            ('A', 'B'), actual_grads, expected_grads
        ):
            for grad in (actual_grad, expected_grad):
                assert torch.isfinite(grad).all(), name
                assert torch.count_nonzero(grad).item() > 0, name
            torch.testing.assert_close(
                actual_grad, expected_grad, rtol=1e-5, atol=1e-7
            )


def _t03_state_before(model):
    """保存策略設定前的模式、原始參數、權重及注意力投影。"""
    backbone = model.backbone
    head = model.head
    backbone_weights = _t03_original_weight_snapshot(backbone)
    head_weights = _t03_original_weight_snapshot(head)
    assert backbone_weights and head_weights
    return (
        model.training, head.training,
        backbone,
        head,
        backbone_weights,
        head_weights,
        _t03_projection_sites(model),
    )


def _t03_immediate_contract(
    saved_state, optimizer, model, strategy, *, head_lr, backbone_lr, rank=8, alpha=16
):
    """在任何模式切換或前向運算之前驗證策略設定結果。"""
    training, head_training, backbone, head, original_backbone, original_head, sites = saved_state
    assert strategy in {'linear_probe', 'full', 'lora'}
    assert model.head is head
    adapters = ()
    if strategy == 'lora':
        layers, adapters = _t03_verify_projection_sites(
            model, backbone, sites, rank, alpha
        )
        assert len(layers) == len(sites)
        assert len(adapters) == 2 * len(sites)
        for layer in layers:
            adapter = next(iter(layer.lora_A))
            assert layer.r[adapter] == rank
            assert layer.lora_alpha[adapter] == alpha
            assert layer.scaling[adapter] == alpha / rank
    else:
        assert model.backbone is backbone
        assert not any(isinstance(module, LoraLayer) for module in model.modules())
        for path, attention, name, base in sites:
            assert backbone.get_submodule(path) is attention, (path, name)
            assert getattr(attention, name) is base, (path, name)
            assert attention._modules[name] is base, (path, name)

    _t03_assert_original_weights(model.backbone, original_backbone, adapters)
    _t03_assert_original_weights(model.head, original_head)
    _t03_assert_original_weights(model, original_backbone + original_head, adapters)

    if strategy == 'linear_probe':
        assert model.training is training
        assert model.head.training is head_training
        # 模型和分類頭初始模式可能不同，以下逐層檢查使用分類頭自己的原始模式。
        training = head_training
        assert all(module.training is training for module in model.head.modules())
        assert all(module.training is False for module in model.backbone.modules())
    else:
        assert all(module.training is training for module in model.modules())

    expected = {id(parameter): head_lr for _, _, parameter, _ in original_head}
    assert all(parameter.requires_grad for _, _, parameter, _ in original_head)
    if strategy == 'full':
        assert all(parameter.requires_grad for _, _, parameter, _ in original_backbone)
        expected.update(
            {id(parameter): backbone_lr for _, _, parameter, _ in original_backbone}
        )
    else:
        assert all(
            not parameter.requires_grad for _, _, parameter, _ in original_backbone
        )
    if strategy == 'lora':
        assert all(parameter.requires_grad for parameter in adapters)
        expected.update({id(parameter): head_lr for parameter in adapters})

    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)
    for group in optimizer.param_groups:
        assert group['weight_decay'] == 0
        assert group['lr'] in (
            (head_lr, backbone_lr) if strategy == 'full' else (head_lr,)
        )
        for parameter in group['params']:
            assert parameter.requires_grad
            assert group['lr'] == expected[id(parameter)]


@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize(('rank', 'alpha'), [(2, 2), (3, 5), (16, 32)])
def test_c4_accept_positive_rank_and_alpha(model, strategy, rank, alpha):
    """驗收標準 4：三種策略均接受非二次冪及高於預設的正整數設定。"""
    options = dict(head_lr=HEAD_LR, backbone_lr=BACKBONE_LR, rank=rank, alpha=alpha)
    before = _t03_state_before(model)
    optimizer = configure_strategy(model, strategy, **options)
    _t03_immediate_contract(before, optimizer, model, strategy, **options)
    if strategy == 'lora':
        _backward(model)
        _assert_gradients(model.head.parameters())


def _t03_watch_temporary_behavior(model, monitor, events):
    """疊加監控方法與 hook 的暫時異動，保留既有監控並由 monitor 還原。"""
    from torch.utils.hooks import RemovableHandle

    modules = {id(module): path for path, module in model.named_modules()}
    parameters = {id(parameter): path for path, parameter in model.named_parameters()}
    registries = {}
    for path, owner in (*model.named_modules(), *model.named_parameters()):
        for name, registry in vars(owner).items():
            if '_hooks' in name and isinstance(registry, dict):
                registries[id(registry)] = (path, name)
        if isinstance(owner, torch.nn.Parameter):
            for name in ('_backward_hooks', '_post_accumulate_grad_hooks'):
                registry = getattr(owner, name, None)
                if isinstance(registry, dict):
                    registries[id(registry)] = (path, name)

    def watch_attributes(cls, owners):
        previous_setattr = cls.__setattr__
        previous_delattr = cls.__delattr__

        def is_behavior(owner, name):
            return (
                name in {'train', 'eval', 'forward', '__call__', '_call_impl'}
                or '_hooks' in name
                or name == '_is_full_backward_hook'
                or callable(vars(owner).get(name))
                or callable(getattr(type(owner), name, None))
            )

        def record_setattr(owner, name, value):
            if id(owner) in owners and (
                is_behavior(owner, name) or callable(value)
            ):
                events.append((owners[id(owner)], 'setattr', name))
            return previous_setattr(owner, name, value)

        def record_delattr(owner, name):
            if id(owner) in owners and is_behavior(owner, name):
                events.append((owners[id(owner)], 'delattr', name))
            return previous_delattr(owner, name)

        monitor.setattr(cls, '__setattr__', record_setattr)
        monitor.setattr(cls, '__delattr__', record_delattr)

    def watch_registration(cls, owners, name):
        previous = getattr(cls, name)

        def record_registration(owner, *args, **kwargs):
            if id(owner) in owners:
                events.append((owners[id(owner)], name))
            handle = previous(owner, *args, **kwargs)
            if id(owner) in owners and isinstance(handle, RemovableHandle):
                registry = handle.hooks_dict_ref()
                if registry is not None:
                    registries[id(registry)] = (owners[id(owner)], name)
            return handle

        monitor.setattr(cls, name, record_registration)

    watch_attributes(torch.nn.Module, modules)
    watch_attributes(torch.nn.Parameter, parameters)
    for cls, owners in (
        (torch.nn.Module, modules),
        (torch.nn.Parameter, parameters),
    ):
        for name in dir(cls):
            if (
                name.startswith(('register_', '_register_'))
                and name.endswith('_hook')
                and callable(getattr(cls, name, None))
            ):
                watch_registration(cls, owners, name)

    previous_remove = RemovableHandle.remove

    def record_remove(handle):
        registry = handle.hooks_dict_ref()
        if (
            registry is not None
            and id(registry) in registries
            and handle.id in registry
        ):
            events.append((*registries[id(registry)], 'remove', handle.id))
        return previous_remove(handle)

    monitor.setattr(RemovableHandle, 'remove', record_remove)


@pytest.mark.parametrize(
    ('model_training', 'head_training'),
    [(True, False), (False, True)],
    ids=['train-model-eval-head', 'eval-model-train-head'],
)
def test_c1_linear_probe_preserves_independent_head_mode(
    model, model_training, head_training
):
    """驗收標準 1：分別保留模型與分類頭的初始模式，訓練時骨幹仍凍結。"""
    model.train(model_training)
    model.head.train(head_training)
    saved_state = _t03_state_before(model)
    options = {'head_lr': HEAD_LR, 'backbone_lr': BACKBONE_LR}
    optimizer = configure_strategy(model, 'linear_probe', **options)
    _t03_immediate_contract(
        saved_state, optimizer, model, 'linear_probe', **options
    )
    assert model.training is model_training
    assert model.head.training is head_training
    assert all(m.training is False for m in model.backbone.modules())
    expected = {id(p): HEAD_LR for p in model.head.parameters()}
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)

    model.train()
    assert model.training is True
    assert all(m.training is True for m in model.head.modules())
    assert all(m.training is False for m in model.backbone.modules())
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)


@_t03_contextmanager
def _t03_no_writes(model, events):
    """在拒絕期間記錄屬性字典、巢狀容器與共享張量儲存空間的寫入。"""
    from torch.utils._python_dispatch import TorchDispatchMode

    owners = {}
    tensors = {}
    storage_names = {}
    storage_refs = []
    originals = []
    observed_containers = {}
    container_names = {}

    def remember_owner(owner, path):
        owners.setdefault(id(owner), (owner, path))

    for path, module in model.named_modules():
        remember_owner(module, path or 'model')
        config = vars(module).get('config')
        if config is not None and hasattr(config, '__dict__'):
            remember_owner(config, f'{path}.config')
    remember_owner(model.backbone.config, 'backbone.config')

    for path, tensor in (*model.named_parameters(), *model.named_buffers()):
        remember_owner(tensor, path)
        tensors.setdefault(id(tensor), (tensor, path))
        if tensor.is_leaf or tensor.retains_grad:
            grad = tensor.grad
            if grad is not None:
                tensors.setdefault(id(grad), (grad, f'{path}.grad'))

    for tensor, path in tensors.values():
        storage = tensor.untyped_storage()
        storage_refs.append(storage)
        storage_names.setdefault(storage._cdata, path)

    def observe_operation(base, operation):
        original = getattr(base, operation)

        def record(container, *args, **kwargs):
            name = container_names.get(id(container))
            if name is not None:
                events.append((name, operation))
            return original(container, *args, **kwargs)

        return record

    dict_operations = (
        '__init__', '__setitem__', '__delitem__', '__ior__',
        'clear', 'pop', 'popitem', 'setdefault', 'update',
    )
    list_operations = (
        '__init__', '__setitem__', '__delitem__', '__iadd__', '__imul__',
        'append', 'clear', 'extend', 'insert', 'pop', 'remove',
        'reverse', 'sort',
    )
    observed_dict = type(
        '_T03TemporaryAttributeDict',
        (dict,),
        {name: observe_operation(dict, name) for name in dict_operations},
    )
    observed_list = type(
        '_T03TemporaryNestedList',
        (list,),
        {name: observe_operation(list, name) for name in list_operations},
    )

    def wrap_nested(value, path):
        if not isinstance(value, (dict, list)):
            return value
        identity = id(value)
        if identity in observed_containers:
            return observed_containers[identity]
        if isinstance(value, dict):
            wrapped = observed_dict()
            observed_containers[identity] = wrapped
            for key, item in value.items():
                dict.__setitem__(wrapped, key, wrap_nested(item, f'{path}[{key!r}]'))
        else:
            wrapped = observed_list()
            observed_containers[identity] = wrapped
            for index, item in enumerate(value):
                list.append(wrapped, wrap_nested(item, f'{path}[{index}]'))
        container_names[id(wrapped)] = path
        return wrapped

    def tensor_arguments(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensor_arguments(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensor_arguments(item)

    class StorageWriteMonitor(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            for index, argument in enumerate(func._schema.arguments):
                alias = argument.alias_info
                if alias is None or not alias.is_write:
                    continue
                if index < len(args):
                    value = args[index]
                elif argument.name in kwargs:
                    value = kwargs[argument.name]
                else:
                    continue
                for tensor in tensor_arguments(value):
                    if tensor.layout != torch.strided:
                        continue
                    storage_id = tensor.untyped_storage()._cdata
                    if storage_id in storage_names:
                        events.append((
                            storage_names[storage_id], str(func), argument.name,
                        ))
            return func(*args, **kwargs)

    try:
        for owner, path in owners.values():
            original = vars(owner)
            wrapped = observed_dict(original)
            if 't03_extra' in original:
                dict.__setitem__(
                    wrapped, 't03_extra',
                    wrap_nested(original['t03_extra'], f'{path}.t03_extra'),
                )
            originals.append((owner, original))
            object.__setattr__(owner, '__dict__', wrapped)
            container_names[id(wrapped)] = f'{path}.__dict__'
        with StorageWriteMonitor():
            yield
    finally:
        for owner, original in reversed(originals):
            object.__setattr__(owner, '__dict__', original)
