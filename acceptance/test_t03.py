import pytest
import torch
from peft.tuners.lora import LoraLayer
from transformers import Dinov2Config, Dinov2Model

from chestxraylab.lora import configure_strategy
from chestxraylab.models import ChestXrayClassifier


HEAD_LR = 0.001
BACKBONE_LR = 0.0001


@pytest.fixture
def model():
    config = Dinov2Config(
        image_size=28,
        patch_size=14,
        num_channels=3,
        hidden_size=16,
        num_hidden_layers=1,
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
        'backbone_frozen': model.backbone_frozen,
        'state': {name: value.detach().clone() for name, value in model.state_dict().items()},
    }


def test_c1_linear_probe_freezes_backbone_and_updates_only_head(model):
    """驗收標準 1：linear_probe 維持骨幹為 eval，僅以 head_lr 更新分類頭。"""
    optimizer = configure_strategy(
        model, 'linear_probe', head_lr=HEAD_LR, backbone_lr=BACKBONE_LR
    )
    model.train()

    assert model.backbone.training is False
    assert all(not module.training for module in model.backbone.modules())
    assert model.head.training is True
    assert all(not p.requires_grad for p in model.backbone.parameters())
    expected = {id(p): HEAD_LR for p in model.head.parameters()}
    assert expected
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)


def test_c2_full_trains_every_parameter_with_distinct_learning_rates(model):
    """驗收標準 2：full 全參數可訓練，AdamW 依頭與骨幹設定學習率且無重複。"""
    expected = {id(p): 0.001 for p in model.head.parameters()}
    expected.update({id(p): 0.0001 for p in model.backbone.parameters()})

    optimizer = configure_strategy(
        model, 'full', head_lr=0.001, backbone_lr=0.0001
    )

    assert all(p.requires_grad for p in model.parameters())
    _assert_trainable(model, expected)
    _assert_optimizer(optimizer, expected)


def test_c3_lora_targets_configuration_optimizer_and_gradients(model):
    """驗收標準 3：LoRA 僅掛載 q_proj、v_proj，核對設定、參數與反向梯度。"""
    original = tuple(model.backbone.parameters())
    targets = {
        name.rsplit('.', 1)[-1]: module
        for name, module in model.backbone.named_modules()
        if name.rsplit('.', 1)[-1] in {'q_proj', 'v_proj'}
    }
    optimizer = configure_strategy(
        model,
        'lora',
        head_lr=HEAD_LR,
        backbone_lr=BACKBONE_LR,
        rank=2,
        alpha=4,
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
        assert layer.r[adapter] == 2
        assert layer.lora_alpha[adapter] == 4
        a = layer.lora_A[adapter].weight
        b = layer.lora_B[adapter].weight
        assert a.shape[0] == 2
        assert b.shape[1] == 2
        adapters.extend((a, b))

    head = tuple(model.head.parameters())
    assert head
    assert len({id(p) for p in adapters}) == 4
    assert all(not p.requires_grad for p in original)
    expected = {id(p): HEAD_LR for p in (*head, *adapters)}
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


@pytest.mark.parametrize(
    ('strategy', 'backbone_lr', 'rank', 'alpha'),
    [
        pytest.param('unknown', BACKBONE_LR, 2, 4, id='unknown-strategy'),
        pytest.param('lora', 0.0, 2, 4, id='zero-backbone-lr'),
        pytest.param('lora', HEAD_LR, 2, 4, id='equal-learning-rates'),
        pytest.param('lora', 0.002, 2, 4, id='larger-backbone-lr'),
        pytest.param('lora', BACKBONE_LR, 0, 4, id='zero-rank'),
        pytest.param('lora', BACKBONE_LR, 2, 0, id='zero-alpha'),
    ],
)
def test_c4_invalid_arguments_leave_model_unchanged(
    model, strategy, backbone_lr, rank, alpha
):
    """驗收標準 4：未知策略或無效超參數在改動模型前拋出 ValueError。"""
    before = _snapshot(model)

    with pytest.raises(ValueError):
        configure_strategy(
            model,
            strategy,
            head_lr=HEAD_LR,
            backbone_lr=backbone_lr,
            rank=rank,
            alpha=alpha,
        )

    after = _snapshot(model)
    assert after['modules'] == before['modules']
    assert after['parameters'] == before['parameters']
    assert after['backbone_frozen'] == before['backbone_frozen']
    assert after['state'].keys() == before['state'].keys()
    for name, value in before['state'].items():
        assert torch.equal(after['state'][name], value), name
