import base64
import json
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

from chestxraylab.probe_report import write_report


PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk'
    '+A8AAQUBAScY42YAAAAASUVORK5CYII='
)
ROOT_FIELDS = (
    'config', 'strategy', 'trainable_parameters', 'total_parameters',
    'train_images', 'val_images', 'best_epoch', 'best_val_macro_auroc', 'history',
)
CONFIG_FIELDS = ('backbone', 'seed', 'limit')
EPOCH_FIELDS = (
    'epoch', 'train_loss', 'val_loss', 'val_macro_auroc', 'epoch_seconds',
    'gpu_peak_gb',
)
NUMERIC_FIELDS = (
    'config.seed', 'trainable_parameters', 'total_parameters', 'train_images',
    'val_images', 'best_epoch', 'best_val_macro_auroc',
    *(f'history.0.{field}' for field in EPOCH_FIELDS),
    *(f'history.1.{field}' for field in EPOCH_FIELDS),
)


def _history():
    return {
        'config': {'backbone': 'facebook/dinov2-base', 'seed': 42, 'limit': None},
        'strategy': 'linear_probe',
        'trainable_parameters': 10766,
        'total_parameters': 86591234,
        'train_images': 77706,
        'val_images': 8783,
        'best_epoch': 2,
        'best_val_macro_auroc': 0.71,
        'history': [
            {
                'epoch': 1, 'train_loss': 0.48, 'val_loss': 0.53,
                'val_macro_auroc': 0.65, 'epoch_seconds': 123.5,
                'gpu_peak_gb': 4.25,
            },
            {
                'epoch': 2, 'train_loss': 0.36, 'val_loss': 0.41,
                'val_macro_auroc': 0.71, 'epoch_seconds': 117.5,
                'gpu_peak_gb': 5.75,
            },
        ],
    }


def _prepare(tmp_path, data, curves=True):
    run = tmp_path / 'reports' / 'runs' / 'linear_probe'
    run.mkdir(parents=True)
    output = tmp_path / 'reports' / 'M2_summary.md'
    (run / 'history.json').write_text(
        json.dumps(data, ensure_ascii=False), encoding='utf-8'
    )
    if curves:
        (run / 'curves.png').write_bytes(PNG)
    return run, output


def _report(tmp_path, data):
    run, output = _prepare(tmp_path, data)
    write_report(run, output)
    assert output.is_file()
    text = output.read_text(encoding='utf-8')
    assert isinstance(text, str) and text.strip()
    return text


def _plain(text):
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    return re.sub(r'[`*_]', ' ', text).lower()


def _numbers(text):
    return [float(v) for v in re.findall(r'(?<![\d.])\d+(?:\.\d+)?(?!\d)', text)]


def _field(data, path):
    *parents, key = path.split('.')
    for part in parents:
        data = data[int(part)] if isinstance(data, list) else data[part]
    return data, key


def _reject(tmp_path, data, curves=True):
    run, output = _prepare(tmp_path, data, curves)
    previous = '既有正式報告\n原始內容不可覆寫。\n'.encode('utf-8')
    output.write_bytes(previous)
    with pytest.raises(ValueError) as exc:
        write_report(run, output)
    assert str(exc.value).strip(), 'ValueError 應說明拒絕產生報告的原因'
    assert output.read_bytes() == previous
    return str(exc.value).lower()


@pytest.mark.parametrize(
    ('scores', 'best_epoch', 'best_score'),
    [((0.65, 0.71), 2, 0.71), ((0.71, 0.71), 1, 0.71), ((0.76, 0.65), 1, 0.76)],
)
def test_c1_summary_and_first_maximum(tmp_path, scores, best_epoch, best_score):
    '''驗收標準 1：呈現正式設定、參數、樣本數及最佳驗證結果，同分取首輪。'''
    data = _history()
    for row, score in zip(data['history'], scores, strict=True):
        row['val_macro_auroc'] = score
    data['best_epoch'] = best_epoch
    data['best_val_macro_auroc'] = best_score
    text = _plain(_report(tmp_path, data))
    assert 'facebook/dinov2-base' in text
    assert re.search(r'凍結|冻结|frozen|freeze|只訓練分類頭|僅訓練分類頭', text)
    assert re.search(r'種子|seed', text)
    assert re.search(r'可訓練|trainable', text)
    assert re.search(r'總參數|參數總|全部參數|總計|total|總數', text)
    assert re.search(r'train|訓練', text)
    assert re.search(r'val|驗證', text)
    numbers = _numbers(text)
    for expected in (42, 10766, 86591234, 77706, 8783):
        assert expected in numbers
    assert re.search(r'macro\s*[- ]?\s*auroc|宏平均\s*auroc', text)
    lines = text.splitlines()
    best_lines = [line for line in lines if re.search(r'最佳|最好|best', line)]
    assert best_lines, '應明確標示最佳結果'
    best_numbers = _numbers('\n'.join(best_lines))
    if not best_numbers:
        for i, line in enumerate(lines):
            if re.search(r'最佳|最好|best', line):
                best_numbers.extend(_numbers('\n'.join(lines[i + 1:i + 4])))
    assert best_epoch in best_numbers
    assert best_score in best_numbers


def test_c1_values_come_from_history(tmp_path):
    '''驗收標準 1：模型名稱與參數量應隨合成 history 的內容改變。'''
    data = _history()
    data['config']['backbone'] = 'synthetic/probe-backbone'
    data['trainable_parameters'] = 12345
    data['total_parameters'] = 98765432
    text = _plain(_report(tmp_path, data))
    assert 'synthetic/probe-backbone' in text
    numbers = _numbers(text)
    assert 12345 in numbers
    assert 98765432 in numbers


@pytest.mark.parametrize('count', [1, 2])
def test_c2_epoch_metrics_and_relative_curve(tmp_path, count):
    '''驗收標準 2：單輪及雙輪均逐輪呈現損失、驗證 AUROC、秒數、GPU 峰值與相對曲線連結。'''
    data = _history()
    if count == 1:
        data['history'] = data['history'][:1]
        data['best_epoch'] = 1
        data['best_val_macro_auroc'] = 0.65
    run, output = _prepare(tmp_path, data)
    nested = output.parent / 'summaries'
    nested.mkdir()
    output = nested / output.name
    write_report(run, output)
    raw = output.read_text(encoding='utf-8')
    assert isinstance(raw, str) and raw.strip()
    text = _plain(raw)
    assert re.search(r'epoch|輪', text)
    assert re.search(r'train|訓練', text)
    assert re.search(r'val|驗證', text)
    assert re.search(r'loss|損失', text)
    assert re.search(r'macro\s*[- ]?\s*auroc|宏平均\s*auroc', text)
    assert re.search(r'秒|seconds?|\bs\b|\bsec\b', text)
    assert 'gpu' in text and 'gib' in text
    expected = [
        (1, 0.48, 0.53, 0.65, 123.5, 4.25),
        (2, 0.36, 0.41, 0.71, 117.5, 5.75),
    ][:count]
    lines = text.splitlines()
    positions = []
    for epoch, train_loss, val_loss, score, seconds, peak in expected:
        required = {epoch, train_loss, val_loss, score, seconds, peak}
        anchors = [i for i, line in enumerate(lines) if train_loss in _numbers(line)]
        assert anchors, f'缺少第 {epoch} 輪訓練 loss'
        found = False
        for i in anchors:
            values = _numbers(lines[i])
            if required.issubset(values):
                positions.append(i)
                found = True
                break
            for start in range(max(0, i - 7), i + 1):
                block = '\n'.join(lines[start:i + 8])
                values = _numbers(block)
                other_losses = {row[1] for row in expected if row[0] != epoch}
                if required.issubset(values) and other_losses.isdisjoint(values):
                    positions.append(i)
                    found = True
                    break
            if found:
                break
        assert found, f'第 {epoch} 輪的指標未完整對應'
    assert positions == sorted(positions)
    links = re.findall(r'\]\(\s*<?([^>\s)]+)', raw)
    links += re.findall(r'^\s*\[[^\]]+\]:\s*<?([^>\s]+)', raw, re.MULTILINE)
    assert any(
        not Path(unquote(link)).is_absolute()
        and (output.parent / unquote(link)).resolve() == (run / 'curves.png').resolve()
        for link in links
    ), '曲線連結應從報告所在目錄解析至該次執行的 curves.png'


@pytest.mark.parametrize(
    'path',
    [
        *ROOT_FIELDS,
        *(f'config.{key}' for key in CONFIG_FIELDS),
        *(f'history.{index}.{key}' for index in (0, 1) for key in EPOCH_FIELDS),
    ],
)
def test_c3_missing_required_field(tmp_path, path):
    '''驗收標準 3：缺少任一必要欄位時提示原因並保留舊報告。'''
    data = _history()
    parent, key = _field(data, path)
    del parent[key]
    message = _reject(tmp_path, data)
    assert key in message or re.search(r'缺|必要|必填|missing|required|不足|不完整', message)


@pytest.mark.parametrize('path', NUMERIC_FIELDS)
@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')])
def test_c3_nonfinite_numbers(tmp_path, path, value):
    '''驗收標準 3：必要數字出現 NaN 或正負無窮大時提示原因並保留舊報告。'''
    data = _history()
    parent, key = _field(data, path)
    parent[key] = value
    message = _reject(tmp_path, data)
    assert key in message or re.search(
        r'有限|數字|數值|整數|浮點|非數|finite|nan|inf|number|numeric|integer|float|json|格式|型別|類型',
        message,
    )


@pytest.mark.parametrize(
    ('path', 'value', 'reason'),
    [
        ('history', [], r'history|空|紀錄|記錄|輪|epoch|empty'),
        ('best_epoch', 1, r'best|最佳|epoch|輪|不符|一致|矛盾'),
        ('best_epoch', 3, r'best|最佳|epoch|輪|不符|一致|矛盾'),
        ('best_val_macro_auroc', 0.65, r'best|最佳|分數|auroc|不符|一致|矛盾'),
        ('config.seed', 43, r'seed|種子|42'),
        ('config.limit', 100, r'limit|限制|受限|完整|全量|樣本'),
        ('train_images', 77705, r'train|訓練|張數|數量|77,?706'),
        ('val_images', 8782, r'val|驗證|張數|數量|8,?783'),
        ('strategy', 'full_finetune', r'strategy|策略|linear[ _-]?probe|凍結'),
    ],
)
def test_c3_invalid_run(tmp_path, path, value, reason):
    '''驗收標準 3：拒絕空紀錄、矛盾的最佳結果及不符合正式條件的執行，保留舊報告。'''
    data = _history()
    parent, key = _field(data, path)
    parent[key] = value
    assert re.search(reason, _reject(tmp_path, data))


def test_c3_consistent_but_not_maximum(tmp_path):
    '''驗收標準 3：即使輪次與分數彼此吻合，仍須拒絕非最高分的最佳紀錄。'''
    data = _history()
    data['best_epoch'] = 1
    data['best_val_macro_auroc'] = 0.65
    assert re.search(r'最佳|best|最高|最大|auroc|不符|一致|矛盾', _reject(tmp_path, data))


def test_c3_later_tied_epoch(tmp_path):
    '''驗收標準 3：同分卻將後一輪記為最佳時提示原因並保留舊報告。'''
    data = _history()
    data['history'][0]['val_macro_auroc'] = 0.71
    assert re.search(r'最佳|best|同分|首輪|epoch|輪|不符|一致|矛盾', _reject(tmp_path, data))


def test_c3_missing_curve(tmp_path):
    '''驗收標準 3：缺少曲線圖時提示原因並保留舊報告。'''
    assert re.search(r'curve|曲線|圖片|圖檔|png', _reject(tmp_path, _history(), curves=False))


def test_c4_nonmedical_validation_only(tmp_path):
    '''驗收標準 4：標記非醫療用途，不列出 test 成績或臨床推論。'''
    data = _history()
    data['test_macro_auroc'] = 0.9347
    data['clinical_inference'] = '此模型可直接診斷肺炎'
    text = _report(tmp_path, data)
    assert '非醫療用途' in text
    plain = _plain(text)
    assert 0.9347 not in _numbers(plain)
    assert '此模型可直接診斷肺炎' not in plain
    assert not re.search(
        r'(?:\btest\b|測試集|測試成績)[^\n]{0,50}(?:auroc|auprc|分數|成績|準確率|accuracy|f1)'
        r'[^\n\d]{0,20}\d+(?:\.\d+)?',
        plain,
    )
    assert not re.search(
        r'(?<!不)(?<!非)(?<!無)(?<!未)(?:可直接|能直接|可用於|適用於|足以|能夠)(?:臨床)?(?:診斷|確診|治療|篩檢)'
        r'|(?:患者|病人)(?:罹患|確診|患有)|建議(?:患者|病人)(?:接受|服用)',
        plain,
    )
