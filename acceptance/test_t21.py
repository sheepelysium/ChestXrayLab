import builtins
import io
import os
import re
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from chestxraylab import models
from chestxraylab.intervention_report import render


@pytest.fixture
def effects():
    rows = {
        'median': {
            'drop': (0.1234, 0.0112, 0.2345),
            'matched': (0.0345, -0.0456, 0.1456),
            'random': (0.0567, -0.0678, 0.1789),
            'flip': (0.2500, 0.1250, 0.3750),
        },
        'linear': {
            'drop': (-0.1123, -0.2123, -0.0123),
            'matched': (-0.1357, -0.2468, -0.0246),
            'random': (-0.0876, -0.1987, 0.0235),
            'flip': (0.0625, 0.0000, 0.1875),
        },
    }
    return {
        method: {
            metric: dict(estimate=estimate, low=low, high=high, valid=1739)
            for metric, (estimate, low, high) in metrics.items()
        }
        for method, metrics in rows.items()
    }


@pytest.fixture
def localization():
    return {
        'hit_rate': 0.4321,
        'mean_energy': 0.0765,
        'mean_enrichment': 2.3456,
        'valid': 37,
        'zero_maps': 6,
    }


def _report(effects, localization, *, split='val', patients=17, images=43):
    result = render(
        effects, localization, split=split, patients=patients, images=images
    )
    assert isinstance(result, str)
    assert result.strip()
    return result.replace('−', '-')


def _number(value):
    if isinstance(value, int):
        return rf'(?<![\d.]){value}(?![\d.])'
    digits = re.escape(f'{value:.4f}')
    return rf'(?<![\d.\-]){digits}0*(?!\d)'


def _plain(text):
    return re.sub(r'[`*_]', '', text).lower()


def _has_label_value(text, label, value):
    number = _number(value)
    pattern = rf'(?:{label})[^\d\n]{{0,20}}{number}|{number}[^\d\n]{{0,12}}(?:{label})'
    assert re.search(pattern, _plain(text)), (label, value, text)


@pytest.mark.parametrize('split,patients,images', [('train', 13, 41), ('val', 17, 43)])
def test_c1_markdown_identity_and_counts(effects, localization, split, patients, images):
    """驗收標準 1：繁體中文 Markdown 列明主模型、切分、病人數與影像數。"""
    report = _report(
        effects, localization, split=split, patients=patients, images=images
    )
    assert re.search(r'(?m)^\s*(?:#{1,6}\s+|[-*+]\s+|\|)|\*\*[^\n]+\*\*|(?m:^[=-]{3,}\s*$)', report)
    assert re.search(r'RAD-DINO[^\n]{0,30}(?<!\d)518(?!\d)', report, re.I)
    disclosure = '預訓練看過全部 NIH 影像（含 val 與 test）'
    body = _plain(report.replace(disclosure, ''))
    assert re.search(rf'(?<![a-z]){split}(?![a-z])', body)
    _has_label_value(body, r'病人|患者|patients?', patients)
    _has_label_value(body, r'影像|圖片|images?', images)
    assert re.search(r'影像|預訓練|對照|區間|數量', report)


def test_c1_all_effects_and_precision(effects, localization):
    """驗收標準 1：兩種方法各四項效果均列估計、上下界與有效次數，實數至少四位小數。"""
    report = _report(effects, localization)
    plain = _plain(report)
    for label in (r'median|中位數', r'linear|線性', r'drop|原始下降|原圖下降',
                  r'matched|匹配', r'random|隨機', r'flip|翻轉'):
        assert re.search(label, plain), label
    for label in (r'estimate|估計|估值', r'low|下界|下限|區間|信賴',
                  r'high|上界|上限|區間|信賴', r'valid|有效'):
        assert re.search(label, plain), label
    for metrics in effects.values():
        for row in metrics.values():
            for field in ('estimate', 'low', 'high'):
                assert re.search(_number(row[field]), report), (field, row)
    assert len(re.findall(_number(1739), report)) >= 8


@pytest.mark.parametrize('method', ['median', 'linear'])
@pytest.mark.parametrize('metric', ['drop', 'matched', 'random', 'flip'])
def test_c1_effect_row_responds_to_input(effects, localization, method, metric):
    """驗收標準 1：每種方法的每一項數值都來自對應的彙總輸入。"""
    original = effects[method][metric].copy()
    effects[method][metric] = dict(estimate=0.5043, low=0.4032, high=0.6054, valid=1739)
    report = _report(effects, localization)
    for field in ('estimate', 'low', 'high'):
        assert re.search(_number(effects[method][metric][field]), report)
        assert not re.search(_number(original[field]), report)
    assert len(re.findall(_number(1739), report)) >= 8


def test_c1_localization_fields(effects, localization):
    """驗收標準 1：定位三項實數及有效數、零熱圖數全部列出。"""
    report = _report(effects, localization)
    plain = _plain(report)
    labels = {
        'hit_rate': r'hitrate|命中率',
        'mean_energy': r'meanenergy|能量',
        'mean_enrichment': r'meanenrichment|富集|濃縮',
        'valid': r'valid|有效',
        'zero_maps': r'zeromaps|零圖|零熱圖|全零|零值|零能量',
    }
    for field, label in labels.items():
        assert re.search(label, plain), field
        assert re.search(_number(localization[field]), report), field


@pytest.mark.parametrize('missing', [
    ('hit_rate',), ('mean_energy',), ('mean_enrichment',),
    ('hit_rate', 'mean_energy', 'mean_enrichment'),
])
def test_c1_unestimable_localization(effects, localization, missing):
    """驗收標準 1：定位實數為 None 時逐欄顯示無法估計，其他數值保留。"""
    previous = localization.copy()
    for field in missing:
        localization[field] = None
    report = _report(effects, localization)
    assert report.count('無法估計') >= len(missing)
    assert not re.search(r'\bNone\b', report)
    for field, value in previous.items():
        if field in missing:
            assert not re.search(_number(value), report)
        else:
            assert re.search(_number(value), report)


def test_c1_no_extra_fields_or_input_dump(effects, localization):
    """驗收標準 1：不得傾印輸入，也不得輸出各層額外欄位或其內容。"""
    effects['extra_method_71'] = 'private_method_71'
    effects['median']['extra_metric_72'] = 'private_metric_72'
    effects['linear']['matched']['extra_field_73'] = 'private_value_73'
    localization['extra_location_74'] = 'private_location_74'
    report = _report(effects, localization)
    for marker in ('extra_method_71', 'private_method_71', 'extra_metric_72',
                   'private_metric_72', 'extra_field_73', 'private_value_73',
                   'extra_location_74', 'private_location_74'):
        assert marker not in report
    assert not re.search(r'''["'](?:median|linear|estimate|hit_rate)["']\s*:''', report)
    assert re.search(_number(-0.1357), report)
    assert re.search(_number(2.3456), report)


def test_c2_direction_and_disclosures(effects, localization):
    """驗收標準 2：說明正差方向、探索性、共定位、修補痕跡、用途及預訓練重疊。"""
    report = _report(effects, localization)
    assert '預訓練看過全部 NIH 影像（含 val 與 test）' in report
    text = re.sub(r'[\s`*_]', '', report)
    assert '探索' in text
    assert re.search(r'病灶.{0,12}(?:共定位|重疊|同位置|同一位置)|共定位.{0,12}病灶', text)
    assert re.search(r'(?:修補|填補|遮蔽|插值).{0,12}(?:痕跡|偽影|假影)', text)
    assert re.search(r'非醫療用途|不(?:可|得|供|作|用於).{0,8}醫療', text)
    positive = r'(?:正差|正值|差值?為正|大於零|大於0|>0|＞0)'
    control = r'(?:匹配對照|配對對照|匹配控制)'
    tube = r'(?:遮管|遮胸管|遮蔽胸管|胸管遮蔽|遮住胸管|遮擋胸管)'
    direction = rf'(?:{control}.{{0,15}}(?:高於|大於|高過|>|＞).{{0,10}}{tube}|{tube}.{{0,15}}(?:低於|小於|低過|<|＜).{{0,10}}{control})'
    assert re.search(rf'{positive}.{{0,35}}{direction}|{direction}.{{0,35}}{positive}', text)


@pytest.mark.parametrize('estimate,low,high', [
    (0.0213, -0.1042, 0.1678), (-0.1782, -0.2931, -0.0614),
])
def test_c2_crossing_zero_and_negative(effects, localization, estimate, low, high):
    """驗收標準 2：跨零及負差均照實出報告，不宣稱已證明因果。"""
    for method in effects.values():
        method['matched'].update(estimate=estimate, low=low, high=high)
    report = _report(effects, localization)
    for value in (estimate, low, high):
        assert len(re.findall(_number(value), report)) >= 2
    assert '探索' in report
    for clause in re.split(r'[。！？；\n]', report):
        if re.search(r'(?:證明|證實|確認|確立|判定).{0,12}因果|胸管導致模型', clause):
            assert re.search(r'不|未|無法|不能|不可|不足|避免|禁止', clause), clause


@pytest.mark.parametrize('split', ['test', 'excluded', '', 'VAL', 'train ', None, 1])
def test_c3_invalid_split(effects, localization, split):
    """驗收標準 3：拒絕 train、val 以外的切分。"""
    with pytest.raises(ValueError):
        render(effects, localization, split=split, patients=17, images=43)


@pytest.mark.parametrize('field', ['patients', 'images'])
@pytest.mark.parametrize('invalid', [0, -1, True, False, 1.0, '1', None, np.int64(1)])
def test_c3_positive_python_integers(effects, localization, field, invalid):
    """驗收標準 3：兩種計數均須為 Python 正整數，拒絕布林及其他型別。"""
    counts = dict(patients=1, images=1)
    counts[field] = invalid
    with pytest.raises(ValueError):
        render(effects, localization, split='train', **counts)


def test_c3_patients_cannot_exceed_images(effects, localization):
    """驗收標準 3：病人數大於影像數時拋出 ValueError。"""
    with pytest.raises(ValueError):
        render(effects, localization, split='val', patients=44, images=43)


@pytest.mark.parametrize('split', ['train', 'val'])
def test_c3_minimum_equal_counts(effects, localization, split):
    """驗收標準 3：train 與 val 均接受病人及影像數同為一的邊界。"""
    localization.update(valid=1, zero_maps=0, hit_rate=1.0)
    report = _report(effects, localization, split=split, patients=1, images=1)
    assert split in report.lower()
    assert re.search(_number(1.0), report)


def test_c3_memory_only(effects, localization, monkeypatch):
    """驗收標準 3：格式化期間不讀寫檔案、不建構或載入模型。"""
    blocked = Mock(side_effect=AssertionError('報告格式化不得存取檔案或模型'))
    with monkeypatch.context() as patch:
        for owner, name in (
            (builtins, 'open'), (io, 'open'), (os, 'open'),
            (Path, 'open'), (Path, 'read_text'), (Path, 'read_bytes'),
            (Path, 'write_text'), (Path, 'write_bytes'),
            (torch, 'load'), (torch, 'save'),
            (torch.nn.Module, '__init__'), (torch.nn.Module, '__call__'),
            (models, 'build_linear_probe'), (models, 'load_normalization'),
        ):
            patch.setattr(owner, name, blocked)
        result = render(effects, localization, split='val', patients=17, images=43)
    blocked.assert_not_called()
    assert isinstance(result, str)
    assert 'RAD-DINO' in result
    assert re.search(_number(2.3456), result)

def test_c1_bound_columns(effects, localization):
    for i, row in enumerate(r for m in effects.values() for r in m.values()):
        row["valid"] = 1500 + i
    for missing in ((), ("hit_rate",), ("mean_energy",), ("mean_enrichment",),
                    ("hit_rate", "mean_energy", "mean_enrichment")):
        loc = dict(localization)
        for key in missing:
            loc[key] = None
        if len(missing) == 3:
            loc.update(valid=0, zero_maps=43)
        lines = _report(effects, loc).splitlines()
        rows = [[v.strip() for v in line.strip()[1:-1].split("|")]
                for line in lines if line.strip().startswith("|") and line.strip().endswith("|")]
        for header, expected in [
            (["method","metric","estimate","low","high","valid"],
             [[m,k,*[format(r[f], ".4f") for f in ("estimate","low","high")],str(r["valid"])]
              for m in ("median","linear") for k,r in effects[m].items()]),
            (list(loc), [["無法估計" if x is None else str(x) if type(x) is int else format(x,".4f")
                          for x in loc.values()]])
        ]:
            assert rows.count(header) == 1
            start = rows.index(header) + 2
            assert sorted(rows[start:start+len(expected)]) == sorted(expected)


def test_c2_matched_evidence_and_limits(effects, localization):
    for x, lo, hi, label in [
        (0.12,0.01,0.3,"支持額外依賴"), (0.1,0,0.3,"證據不足"),
        (-0.1,-0.2,0,"證據不足"), (-0.1,-0.3,-0.01,"反向差異"),
        (0,-0.1,0.1,"證據不足")]:
        for method, other in [("median","linear"),("linear","median")]:
            effects[method]["matched"].update(estimate=x,low=lo,high=hi)
            effects[other]["matched"].update(estimate=-0.2,low=-0.3,high=-0.1)
            report = _report(effects, localization)
            lines = report.splitlines()
            assert f"{method} matched：{label}" in lines
            assert f"{other} matched：反向差異" in lines
            assert ("填補方向不穩定" in report) == (x > 0)
            assert "病例選擇與時間變化可能影響結果，缺乏外部驗證，不能推論泛化能力或偽陽性率。" in report

def test_c1_independent_snapshot(effects, localization):
    from copy import deepcopy
    keys = ["hit_rate","mean_energy","mean_enrichment","valid","zero_maps"]
    for i, row in enumerate(r for m in effects.values() for r in m.values()):
        row["valid"] = 1500 + i
    for missing in ((), ("hit_rate",), ("mean_energy",), ("mean_enrichment",),
                    ("hit_rate", "mean_energy", "mean_enrichment")):
        loc = dict(localization)
        for key in missing:
            loc[key] = None
        if len(missing) == 3:
            loc.update(valid=0, zero_maps=43)
        source, position = deepcopy(effects), deepcopy(loc)
        lines = _report(source, position).splitlines()
        assert source == effects and position == loc
        rows = [[v.strip() for v in line.strip()[1:-1].split("|")]
                for line in lines if line.strip().startswith("|") and line.strip().endswith("|")]
        for header, expected in [
            (["method","metric","estimate","low","high","valid"],
             [[m,k,*[format(r[f], ".4f") for f in ("estimate","low","high")],str(r["valid"])]
              for m in ("median","linear") for k,r in effects[m].items()]),
            (keys, [["無法估計" if x is None else str(x) if type(x) is int else format(x,".4f")
                          for x in (loc[key] for key in keys)]])
        ]:
            assert rows.count(header) == 1
            start = rows.index(header) + 2
            assert sorted(rows[start:start+len(expected)]) == sorted(expected)

def test_c2_direction_and_consistent_claims(effects, localization):
    from copy import deepcopy
    cases = {
        1: (0.12, 0.01, 0.3, "支持額外依賴"),
        0: (0., -0.1, 0.1, "證據不足"),
        -1: (-0.12, -0.3, -0.01, "反向差異"),
    }
    for a, b in [(1,1),(1,0),(0,1),(0,0),(-1,-1),(1,-1),(-1,1),(0,-1),(-1,0)]:
        data = deepcopy(effects)
        expected = []
        for method, sign in [("median",a),("linear",b)]:
            x,lo,hi,label = cases[sign]
            data[method]["matched"].update(estimate=x,low=lo,high=hi)
            expected.append(f"{method} matched：{label}")
        report = _report(data, deepcopy(localization))
        assert sorted(line.strip() for line in report.splitlines() if "matched：" in line) == sorted(expected)
        assert report.count("填補方向不穩定") == int((a,b) in [(1,-1),(-1,1)])
        assert "病例選擇與時間變化可能影響結果，缺乏外部驗證，不能推論泛化能力或偽陽性率。" in report
        assert not re.search(r"(?:已證明|證實了|確立了).{0,15}因果|(?<!不)(?<!無)(?<!未)(?:可|能|可以|足以)推論.{0,12}(?:泛化能力|偽陽性率)", report)
        tables = [line.strip() for line in report.splitlines() if line.strip().startswith("|")]
        assert len(tables) == 13
        assert all(line.endswith("|") for line in tables)
        assert sum(bool(re.fullmatch(r"[| :\-]+", line)) for line in tables) == 2

def test_c2_each_table_disclosure(effects, localization):
    localization.update(hit_rate=0., mean_energy=0., mean_enrichment=0.)
    for split in ("train", "val"):
        lines = [s.strip() for s in _report(effects, localization, split=split).splitlines() if s.strip()]
        for key, width in [("method",6), ("hit_rate",5)]:
            i, = [j for j,s in enumerate(lines) if s.startswith("|") and s.split("|")[1].strip()==key]
            assert i > 0 and "預訓練看過全部 NIH 影像（含 val 與 test）" in lines[i-1]
            cells = lines[i+1][1:-1].split("|")
            assert len(cells) == width and all(re.fullmatch(r":?-+:?", c.strip()) for c in cells)
            if key == "hit_rate":
                assert [c.strip() for c in lines[i+2].split("|")[1:4]] == ["0.0000"] * 3
    with pytest.raises(ValueError):
        _report(effects, localization, split="validation")

def test_c1_independent_counts(effects, localization):
    for split in ("train", "val"):
        for patients, images in [(1,1),(11,42),(12,42),(12,44),(23,69),(24,69),(23,70),(24,70)]:
            report = _report(effects, localization, split=split, patients=patients, images=images)
            body = _plain(report.replace("預訓練看過全部 NIH 影像（含 val 與 test）", ""))
            _has_label_value(body, r'病人|患者|patients?', patients)
            _has_label_value(body, r'影像|圖片|images?', images)
            assert split in body.lower()
