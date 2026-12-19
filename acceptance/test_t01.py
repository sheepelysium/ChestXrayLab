import base64
import json
import os
import re
import subprocess
import sys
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
    *(f'history.2.{field}' for field in EPOCH_FIELDS),
)
THREE_ROWS = (
    (1, 0.59, 0.63, 0.73, 120.5, 3.2),
    (2, 0.44, 0.49, 0.84, 118.3, 3.4),
    (3, 0.32, 0.46, 0.79, 119.2, 3.3),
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


def _three_history():
    data = _history()
    data['history'] = [dict(zip(EPOCH_FIELDS, row, strict=True)) for row in THREE_ROWS]
    data['best_epoch'] = 2
    data['best_val_macro_auroc'] = 0.84
    return data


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


def _write_report(run, output):
    source = json.loads((run / 'history.json').read_text(encoding='utf-8'))
    forbidden = {
        ('chestxraylab.train', 'fit'),
        ('chestxraylab.train', 'evaluate'),
        ('chestxraylab.train_step', 'train_step'),
        ('chestxraylab.evaluation', 'summarize'),
        ('scripts.jobs', 'launch'),
        ('scripts.jobs', 'start'),
    }
    calls = []
    previous = sys.getprofile()

    def deny(module, name):
        calls.append((module, name))
        pytest.fail(f'產生報告期間不得啟動外部程序、訓練或官方 test 評估：{module}.{name}')

    def deny_process(*args, **kwargs):
        deny('process', 'launch')

    def guard(frame, event, arg):
        if event == 'call':
            module = frame.f_globals.get('__name__', '')
            name = frame.f_code.co_name
            local = frame.f_locals
            blocked = (module, name) in forbidden
            if module.startswith('chestxraylab.'):
                if any(local.get(k) == 'test' for k in ('split', 'split_name', 'subset') if isinstance(local.get(k), str)):
                    blocked = True
                if re.search(r'(?:evaluate|run|predict|infer)_?(?:official_?)?test(?:_|$)', name):
                    blocked = True
                if module == 'chestxraylab.train' and name == 'evaluate':
                    loader = local.get('loader')
                    dataset = getattr(loader, 'dataset', None)
                    blocked = blocked or getattr(dataset, 'split', None) == 'test'
            if module == 'subprocess' and name in ('__init__', '_execute_child') and 'args' in local:
                blocked = True
            if module == 'multiprocessing.process' and name == 'start':
                blocked = True
            if blocked:
                deny(module, name)
        elif event == 'c_call':
            module = getattr(arg, '__module__', '')
            name = getattr(arg, '__name__', '')
            if module in ('nt', 'posix', '_winapi', '_posixsubprocess') and (
                name in ('system', 'startfile', 'CreateProcess', 'fork', 'fork_exec', 'forkpty')
                or name.startswith(('spawn', 'exec', 'posix_spawn'))
            ):
                deny(module, name)
        if previous is not None:
            previous(frame, event, arg)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(subprocess.Popen, '__init__', deny_process)
        for name in (
            'system', 'popen', 'startfile', 'fork', 'forkpty', 'posix_spawn',
            'posix_spawnp', 'spawnl', 'spawnle', 'spawnlp', 'spawnlpe',
            'spawnv', 'spawnve', 'spawnvp', 'spawnvpe', 'execl', 'execle',
            'execlp', 'execlpe', 'execv', 'execve', 'execvp', 'execvpe',
        ):
            if hasattr(os, name):
                patch.setattr(os, name, deny_process)
        for module, name in forbidden:
            loaded = sys.modules.get(module)
            if loaded is not None and hasattr(loaded, name):
                patch.setattr(loaded, name, deny_process)
        sys.setprofile(guard)
        try:
            write_report(run, output)
        finally:
            sys.setprofile(previous)
            assert not calls, f'禁止的外部程序、訓練或官方 test 評估呼叫：{calls}'
    _assert_fixed_report(source, run, output)


def _visible(raw):
    return re.sub(r'<!--.*?(?:-->|\Z)', '', raw, flags=re.DOTALL)


def _report(tmp_path, data):
    run, output = _prepare(tmp_path, data)
    _write_report(run, output)
    assert output.is_file()
    text = output.read_text(encoding='utf-8')
    assert isinstance(text, str) and text.strip()
    visible = _visible(text)
    assert visible.strip(), '報告必須有可見內容'
    return visible


def _plain(text):
    text = _visible(text).replace('−', '-').replace('－', '-')
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    return re.sub(r'[`*_]', ' ', text).lower()


NUMBER = r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'
NUMBER_TOKEN = rf'(?<![\d.+-]){NUMBER}(?!\d)'


def _numbers(text):
    return [float(v) for v in re.findall(NUMBER_TOKEN, text)]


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
        _write_report(run, output)
    assert str(exc.value).strip(), 'ValueError 應說明拒絕產生報告的原因'
    assert output.read_bytes() == previous
    return str(exc.value).lower()


def _cells(line):
    return [cell.strip() for cell in line.strip().strip('|').split('|')]


def _tables(text):
    lines = text.splitlines()
    for index in range(len(lines) - 1):
        labels = _cells(lines[index])
        separator = _cells(lines[index + 1])
        if len(labels) < 2 or len(labels) != len(separator):
            continue
        if not all(re.fullmatch(r':?-{3,}:?', cell) for cell in separator):
            continue
        rows = []
        for pos in range(index + 2, len(lines)):
            if '|' not in lines[pos]:
                break
            cells = _cells(lines[pos])
            if len(cells) != len(labels):
                break
            rows.append((pos, cells))
        yield labels, rows


def _pairs(text):
    pairs = []
    for labels, rows in _tables(text):
        for _, cells in rows:
            pairs.extend(zip(labels, cells, strict=True))
            if len(cells) == 2:
                pairs.append((cells[0], cells[1]))
    for line in text.splitlines():
        for part in re.split(r'[，,；;。|]', line):
            start = 0
            for match in re.finditer(NUMBER_TOKEN, part):
                label = part[start:match.start()].strip()
                if label:
                    pairs.append((label, match[0]))
                start = match.end()
    return pairs


def _assert_field(text, label, expected, exclude=None):
    for key, value in _pairs(text):
        if not re.search(label, key):
            continue
        if exclude and re.search(exclude, key):
            continue
        numbers = _numbers(value)
        if numbers and numbers[0] == expected:
            return
    pytest.fail(f'找不到欄位與數值的正確對應：{label} = {expected}')


def _assert_summary(text, trainable, total):
    _assert_field(text, r'種子|\bseed\b', 42)
    _assert_field(text, r'可訓練|\btrainable\b', trainable)
    _assert_field(text, r'總參數|參數總|全部參數|總計|\btotal\b|總數', total)
    _assert_field(text, r'\btrain(?:ing)?\b|訓練', 77706, r'可訓練|trainable|loss|損失|參數|parameters?')
    _assert_field(text, r'\bval(?:idation)?\b|驗證', 8783, r'loss|損失|auroc|分數|最佳|best')
    backbone = r'(?:骨幹|骨干|主幹|backbone|encoder)'
    frozen = r'(?:凍結|冻结|frozen|freeze|freezes|freezing)'
    assert re.search(
        rf'{backbone}[^\n。；;]{{0,24}}{frozen}|{frozen}[^\n。；;]{{0,24}}{backbone}'
        r'|(?:只|僅)訓練分類頭|only\s+(?:the\s+)?(?:classification\s+)?head\s+is\s+trainable',
        text,
    ), '應說明凍結骨幹策略'
    assert not re.search(
        rf'(?:未|無|不|沒有|並未|取消|解除|not\s+|never\s+|without\s+|un)\s*(?:將|把|被|予以|進行)?\s*{frozen}'
        rf'|{backbone}[^\n。；;]{{0,15}}(?:未凍結|不凍結|解凍|unfrozen|unfreeze|not\s+frozen|is\s+trainable)'
        rf'|(?:解凍|unfreeze|unfrozen)[^\n。；;]{{0,15}}{backbone}',
        text,
    ), '不得將骨幹描述為未凍結'


def _assert_best(text, epoch, score):
    lines = text.splitlines()
    marker = r'最佳|最好|\bbest\b'
    epoch_label = r'\bepoch\b|輪次|輪數|第\s*$|輪'
    score_label = r'auroc|分數|得分|\bscore\b'
    best_lines = [line for line in lines if re.search(marker, line)]
    assert best_lines, '應明確標示最佳結果'
    best_numbers = _numbers('\n'.join(best_lines))
    if not best_numbers:
        for i, line in enumerate(lines):
            if re.search(marker, line):
                best_numbers.extend(_numbers('\n'.join(lines[i + 1:i + 4])))
    assert epoch in best_numbers
    assert score in best_numbers
    values = {'epoch': [], 'score': []}

    def record(label, value):
        epoch_matches = list(re.finditer(epoch_label, label))
        score_matches = list(re.finditer(score_label, label))
        if not epoch_matches and not score_matches:
            return
        is_epoch = bool(epoch_matches) and (
            not score_matches or epoch_matches[-1].start() > score_matches[-1].start()
        )
        key = 'epoch' if is_epoch else 'score'
        numbers = _numbers(value)
        assert len(numbers) == 1, f'最佳結果欄位應對應單一數值：{label} {value}'
        values[key].append(numbers[0])

    table_lines = set()
    for labels, rows in _tables(text):
        if not rows:
            continue
        first = rows[0][0] - 2
        table_lines.update((first, first + 1))
        nearby = next((line for line in reversed(lines[:first]) if line.strip()), '')
        best_table = bool(re.search(marker, nearby) and not _numbers(nearby))
        for pos, cells in rows:
            table_lines.add(pos)
            for label, value in zip(labels, cells, strict=True):
                if re.search(marker, label) or best_table:
                    if _numbers(value):
                        record(label, value)
            if len(cells) == 2 and (re.search(marker, cells[0]) or best_table):
                if _numbers(cells[1]):
                    record(cells[0], cells[1])
    remaining = 0
    for i, line in enumerate(lines):
        if i in table_lines:
            remaining = 0
            continue
        marked = bool(re.search(marker, line))
        if marked and not _numbers(line):
            remaining = 3
            continue
        if not marked and not remaining:
            continue
        if not marked and re.match(r'^\s*#{1,6}\s+', line):
            remaining = 0
            continue
        if remaining:
            remaining -= 1
        start = 0
        for match in re.finditer(NUMBER_TOKEN, line):
            label = line[start:match.start()]
            tail = line[match.end():]
            if re.match(r'\s*輪', tail) and not re.search(score_label, label):
                label += ' 輪次'
            record(label, match[0])
            start = match.end()
    assert values['epoch'], '缺少明確對應最佳 epoch 的數值'
    assert values['score'], '缺少明確對應最佳 val macro AUROC 的數值'
    assert all(value == epoch for value in values['epoch']), f'最佳輪次錯置或矛盾：{values}'
    assert all(value == score for value in values['score']), f'最佳分數錯置或矛盾：{values}'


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
    _assert_summary(text, 10766, 86591234)
    _assert_best(text, best_epoch, best_score)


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
    _assert_summary(text, 12345, 98765432)


SECOND_UNIT = r'秒|\bseconds?\b|\bs\b|\bsecs?\b'
METRIC_LABELS = (
    r'epoch|輪次|第\s*輪|輪數|^輪$',
    r'(?:train(?:ing)?|訓練).*?(?:loss|損失)|(?:loss|損失).*?(?:train(?:ing)?|訓練)',
    r'(?:val(?:idation)?|驗證).*?(?:loss|損失)|(?:loss|損失).*?(?:val(?:idation)?|驗證)',
    r'(?:val(?:idation)?|驗證).*?auroc|auroc.*?(?:val(?:idation)?|驗證)',
    r'時間|耗時|秒|seconds?|duration|elapsed|\btime\b|\bsec\b|\bs\b',
    r'gpu|顯存|記憶體|memory|vram',
)


def _metric_index(label):
    for index in (1, 2, 3, 5, 4, 0):
        if re.search(METRIC_LABELS[index], label):
            return index
    return None


def _check_metric(index, label, value, expected):
    numbers = _numbers(value)
    if numbers != [expected]:
        return False
    combined = f'{label} {value}'
    if index == 4:
        return bool(re.search(SECOND_UNIT, combined)) and 'gib' not in combined
    if index == 5:
        return 'gib' in combined and not re.search(SECOND_UNIT, combined)
    if index == 3:
        return bool(re.search(r'macro\s*[- ]?\s*auroc|宏平均\s*auroc', combined))
    return True


def _epoch_positions(text, expected):
    lines = text.splitlines()
    records = []
    table_lines = set()
    for labels, rows in _tables(text):
        indices = [_metric_index(label) for label in labels]
        if not all(indices.count(i) == 1 for i in range(6)):
            continue
        if rows:
            first = rows[0][0] - 2
            table_lines.update((first, first + 1))
        for pos, cells in rows:
            table_lines.add(pos)
            fields = {
                i: [(labels[indices.index(i)], cells[indices.index(i)])]
                for i in range(6)
            }
            records.append((pos, fields))
    epoch_pattern = (
        r'\bepoch\s*[:：=#]?\s*([+-]?\d+)(?![\d.])'
        r'|第\s*([+-]?\d+)\s*輪|輪次\s*[:：=]?\s*([+-]?\d+)(?![\d.])'
    )
    starts = []
    for pos, line in enumerate(lines):
        if pos in table_lines or re.search(r'最佳|最好|best', line):
            continue
        for match in re.finditer(epoch_pattern, line):
            number = next(group for group in match.groups() if group is not None)
            starts.append((pos, number, match.start(), match.end()))
    for index, (pos, number, _, end) in enumerate(starts):
        stop, limit = len(lines), 0
        if index + 1 < len(starts):
            stop, _, limit, _ = starts[index + 1]
        if stop == pos:
            block = lines[pos][end:limit]
        else:
            parts = [lines[pos][end:]]
            for at in range(pos + 1, stop):
                if at in table_lines or re.search(r'最佳|最好|best', lines[at]):
                    break
                parts.append(lines[at])
            else:
                if stop < len(lines):
                    parts.append(lines[stop][:limit])
            block = '\n'.join(parts)
        fields = {0: [('epoch', number)]}
        for part in re.split(r'[\n，,；;|。]', block):
            start = 0
            for match in re.finditer(NUMBER_TOKEN, part):
                label = part[start:match.start()]
                unit = re.match(r'\s*(?:gib|秒|seconds?|secs?|s)(?![a-z])', part[match.end():])
                suffix = unit[0] if unit else ''
                field = _metric_index(label)
                if field is not None and field != 0:
                    fields.setdefault(field, []).append((label, match[0] + suffix))
                start = match.end() + len(suffix)
        records.append((pos, fields))
    records.sort(key=lambda item: item[0])
    assert len(records) == len(expected), '逐輪紀錄不得缺漏、重複或多出虛構輪次'
    actual_epochs = []
    for (_, fields), row in zip(records, expected, strict=True):
        assert set(fields) == set(range(6)), f'第 {row[0]} 輪缺少必要指標'
        epoch_numbers = _numbers(fields[0][0][1])
        assert len(epoch_numbers) == 1, '每筆紀錄須有唯一輪次'
        actual_epochs.append(epoch_numbers[0])
        for i in range(6):
            for label, value in fields[i]:
                assert _check_metric(i, label, value, row[i]), (
                    f'第 {row[0]} 輪的 {EPOCH_FIELDS[i]} 數值或單位不符：{label} {value}'
                )
    assert actual_epochs == [row[0] for row in expected], '逐輪紀錄的輪次與順序不符'
    assert len(set(actual_epochs)) == len(actual_epochs), '同一輪不得重複列出'
    return [pos for pos, _ in records]


def _curve_links(raw):
    visible = _visible(raw)
    visible = re.sub(r'(?ms)^\s*```[^\n]*\n.*?^\s*```\s*$', '', visible)
    visible = re.sub(r'`[^`\n]*`', '', visible)
    definition = re.compile(r'^ {0,3}\[([^\]\n]+)\]:\s*<?([^>\s]+)>?[^\n]*$', re.MULTILINE)
    definitions = {
        ' '.join(match[1].lower().split()): match[2]
        for match in definition.finditer(visible)
    }
    body = definition.sub('', visible)
    links = re.findall(r'(?<!\\)!?\[[^\]\n]*\]\(\s*<?([^>\s)]+)>?(?:\s+[^)]*)?\)', body)
    for match in re.finditer(r'(?<!\\)!?\[([^\]\n]*)\](?:\[([^\]\n]*)\])?(?!\()', body):
        label = ' '.join((match[2] or match[1]).lower().split())
        if label in definitions:
            links.append(definitions[label])
    return links


@pytest.mark.parametrize('count', [1, 2, 3])
@pytest.mark.parametrize('nested', [False, True], ids=['formal', 'nested'])
def test_c2_epoch_metrics_and_relative_curve(tmp_path, count, nested):
    '''驗收標準 2：單輪、雙輪及三輪均逐欄呈現損失、驗證 AUROC、秒數、GPU 峰值與相對曲線連結。'''
    data = _history()
    if count == 1:
        data['history'] = data['history'][:1]
        data['best_epoch'] = 1
        data['best_val_macro_auroc'] = 0.65
    elif count == 3:
        data = _three_history()
    run, output = _prepare(tmp_path, data)
    if nested:
        directory = output.parent / 'summaries'
        directory.mkdir()
        output = directory / output.name
    _write_report(run, output)
    raw = output.read_text(encoding='utf-8')
    assert isinstance(raw, str) and raw.strip()
    visible = _visible(raw)
    assert visible.strip(), '報告必須有可見內容'
    text = _plain(visible)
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
    if count == 1:
        assert 'facebook/dinov2-base' in text
        _assert_summary(text, 10766, 86591234)
        _assert_best(text, 1, 0.65)
        assert '非醫療用途' in visible
    if count == 3:
        expected = list(THREE_ROWS)
        _assert_best(text, 2, 0.84)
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
    assert len(set(positions)) == count, '每輪必須有可區分的紀錄'
    matched = _epoch_positions(text, expected)
    assert len(matched) == count, '各輪欄位、數值或時間與記憶體單位不符'
    assert all(a < b for a, b in zip(matched, matched[1:])), '逐輪紀錄順序錯誤'
    links = _curve_links(raw)
    assert any(
        not Path(unquote(link)).is_absolute()
        and not re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:|^[/\\]', unquote(link))
        and (output.parent / unquote(link)).resolve() == (run / 'curves.png').resolve()
        for link in links
    ), '曲線連結應從報告所在目錄解析至該次執行的 curves.png'


FIELD_LABELS = {
    'config': r'\bconfig\b|設定|配置',
    'backbone': r'\bbackbone\b|骨幹|模型名稱',
    'seed': r'\bseed\b|種子',
    'limit': r'\blimit\b|樣本限制|樣本上限|筆數限制',
    'strategy': r'\bstrategy\b|策略',
    'trainable_parameters': r'trainable[ _-]*(?:parameters?|params?)|可訓練參數',
    'total_parameters': r'total[ _-]*(?:parameters?|params?)|總參數|參數總數|全部參數',
    'train_images': r'train(?:ing)?[ _-]*(?:images?|count|samples?)|訓練(?:集)?(?:影像|樣本|張數|數量)',
    'val_images': r'val(?:idation)?[ _-]*(?:images?|count|samples?)|驗證(?:集)?(?:影像|樣本|張數|數量)',
    'best_epoch': r'best[ _-]*epoch|最佳(?:的)?(?:輪次|輪|epoch)|最好(?:的)?(?:輪次|輪|epoch)',
    'best_val_macro_auroc': r'best[ _-]*(?:val(?:idation)?[ _-]*)?(?:macro[ _-]*)?(?:auroc|score)|最佳[^\n]{0,18}(?:auroc|分數|得分)',
    'history': r'\bhistory\b|逐輪紀錄|歷史紀錄|訓練紀錄|歷史記錄',
    'epoch': r'(?<![a-z_])epoch(?![a-z_])|輪次|輪數',
    'train_loss': r'train(?:ing)?[ _-]*loss|訓練(?:集)?(?:損失|\s*loss)',
    'val_loss': r'val(?:idation)?[ _-]*loss|驗證(?:集)?(?:損失|\s*loss)',
    'val_macro_auroc': r'val(?:idation)?[ _-]*macro[ _-]*auroc|驗證[^\n]{0,12}auroc',
    'epoch_seconds': r'epoch[ _-]*seconds?|每輪(?:時間|秒數)|輪次(?:時間|秒數)|耗時|epoch\s*(?:秒數|時間)',
    'gpu_peak_gb': r'gpu[ _-]*peak(?:[ _-]*gib|[ _-]*gb)?|gpu[^\n]{0,12}(?:峰值|記憶體|顯存)|記憶體峰值|顯存峰值',
}
MISSING = r'缺|必要|必填|missing|required|不足|不完整|不存在|找不到|未提供|遺漏|未找到|not found|absent|no such'
NONFINITE = r'非有限|有限(?:的)?(?:數|值|浮點)|必須(?:是|為)?有限|須(?:是|為)?有限|不是有限|無窮|無限|非數|nan|\binf(?:inity)?\b|finite|not a number'
MISMATCH = r'不符|不一致|矛盾|錯誤|錯置|無效|不存在|超出|越界|應為|應是|必須|須為|不得|不正確|不等|不合法|不同|最高|最大|首輪|第一輪|首次|最早|同分|mismatch|inconsistent|invalid|incorrect|expected|must|maximum|highest|first|out of range|does not match|not found|not equal'


def _assert_reason(message, field, category):
    label = FIELD_LABELS.get(field, field)
    assert re.search(label, message), f'錯誤訊息未指明 {field}：{message}'
    assert re.search(category, message), f'錯誤訊息未說明 {field} 的問題：{message}'
    assert any(
        re.search(label, part) and re.search(category, part)
        for part in re.split(r'[。；;\n]', message)
    ), f'欄位與錯誤原因未對應：{message}'


@pytest.mark.parametrize(
    'path',
    [
        *ROOT_FIELDS,
        *(f'config.{key}' for key in CONFIG_FIELDS),
        *(f'history.{index}.{key}' for index in (0, 1, 2) for key in EPOCH_FIELDS),
    ],
)
def test_c3_missing_required_field(tmp_path, path):
    '''驗收標準 3：缺少任一必要欄位時提示原因並保留舊報告。'''
    data = _three_history() if path.startswith('history.2.') else _history()
    parent, key = _field(data, path)
    del parent[key]
    message = _reject(tmp_path, data)
    assert key in message or re.search(r'缺|必要|必填|missing|required|不足|不完整', message)
    _assert_reason(message, key, MISSING)


@pytest.mark.parametrize('path', NUMERIC_FIELDS)
@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')])
def test_c3_nonfinite_numbers(tmp_path, path, value):
    '''驗收標準 3：必要數字出現 NaN 或正負無窮大時提示原因並保留舊報告。'''
    data = _three_history() if path.startswith('history.2.') else _history()
    parent, key = _field(data, path)
    parent[key] = value
    message = _reject(tmp_path, data)
    assert key in message or re.search(
        r'有限|數字|數值|整數|浮點|非數|finite|nan|inf|number|numeric|integer|float|json|格式|型別|類型',
        message,
    )
    _assert_reason(message, key, NONFINITE)


@pytest.mark.parametrize(
    ('path', 'value', 'reason'),
    [
        ('history', [], r'history|空|紀錄|記錄|輪|epoch|empty'),
        ('best_epoch', 0, r'best|最佳|epoch|輪|不符|一致|矛盾'),
        ('best_epoch', 1, r'best|最佳|epoch|輪|不符|一致|矛盾'),
        ('best_epoch', 3, r'best|最佳|epoch|輪|不符|一致|矛盾'),
        ('best_val_macro_auroc', 0.65, r'best|最佳|分數|auroc|不符|一致|矛盾'),
        ('best_val_macro_auroc', 0.72, r'best|最佳|分數|auroc|不符|一致|矛盾'),
        ('config.seed', 41, r'seed|種子|42'),
        ('config.seed', 43, r'seed|種子|42'),
        ('config.limit', 0, r'limit|限制|受限|完整|全量|樣本'),
        ('config.limit', -1, r'limit|限制|受限|完整|全量|樣本'),
        ('config.limit', 100, r'limit|限制|受限|完整|全量|樣本'),
        ('config.limit', 77706, r'limit|限制|受限|完整|全量|樣本'),
        ('config.limit', 77707, r'limit|限制|受限|完整|全量|樣本'),
        ('train_images', 77705, r'train|訓練|張數|數量|77,?706'),
        ('train_images', 77707, r'train|訓練|張數|數量|77,?706'),
        ('val_images', 8782, r'val|驗證|張數|數量|8,?783'),
        ('val_images', 8784, r'val|驗證|張數|數量|8,?783'),
        ('strategy', 'full_finetune', r'strategy|策略|linear[ _-]?probe|凍結'),
        ('strategy', 'full', r'strategy|策略|linear[ _-]?probe|凍結'),
        ('strategy', 'lora', r'strategy|策略|linear[ _-]?probe|凍結'),
    ],
)
def test_c3_invalid_run(tmp_path, path, value, reason):
    '''驗收標準 3：拒絕空紀錄、矛盾的最佳結果及不符合正式條件的執行，保留舊報告。'''
    data = _history()
    parent, key = _field(data, path)
    parent[key] = value
    message = _reject(tmp_path, data)
    assert re.search(reason, message)
    categories = {
        'history': r'空|沒有(?:任何)?(?:紀錄|記錄|資料|輪次)|至少一|不得為空|empty|no (?:records|epochs|entries)|at least one',
        'best_epoch': MISMATCH,
        'best_val_macro_auroc': MISMATCH,
        'seed': rf'{MISMATCH}|限定|僅接受|只能|requires?|only|!=|≠',
        'limit': rf'{MISMATCH}|none|null|非空|為空|受限|完整資料|全量|unlimited|limited|非正式|不可設定',
        'train_images': rf'{MISMATCH}|不足|過多|非完整|完整資料|!=|≠',
        'val_images': rf'{MISMATCH}|不足|過多|非完整|完整資料|!=|≠',
        'strategy': rf'{MISMATCH}|不支援|只接受|僅接受|只允許|限定|unsupported|only|requires?',
    }
    _assert_reason(message, key, categories[key])


BEST_OBJECT = r'最佳|最好|best[ _-]*(?:epoch|val|macro|auroc|score|result)|\bbest\b|auroc|宣告(?:的)?(?:分數|輪次)|記載(?:的)?(?:分數|輪次)'
MAXIMUM_REASON = r'最高|最大|峰值|maximum|highest|argmax|\bmax\b'
FIRST_REASON = r'首輪|第一輪|首次|第一次|最早|最先|首個|首度|第一個|first|earliest|最小(?:的)?(?:輪次|epoch)'


def _assert_maximum_reason(message, expected_score):
    expected = re.escape(str(expected_score))
    reason = rf'{MAXIMUM_REASON}|(?:應為|應是|須為|expected|應取|正確(?:值)?為)\s*[:：=]?\s*{expected}(?!\d)'
    _assert_reason(message, BEST_OBJECT, reason)
    assert any(
        re.search(BEST_OBJECT, part)
        and re.search(reason, part)
        and re.search(
            r'不符|不一致|矛盾|非|不是|並非|未達|低於|不等|應|須|必須|錯誤|錯置|不得|無效|不正確|未取|未選|未採|不為|未使用|!=|≠|mismatch|inconsistent|invalid|incorrect|expected|must|not|should|differs|lower|instead',
            part,
        )
        for part in re.split(r'[。；;\n]', message)
    ), f'應說明宣告的最佳結果與最高分不符：{message}'


def test_c3_consistent_but_not_maximum(tmp_path):
    '''驗收標準 3：即使輪次與分數彼此吻合，仍須拒絕非最高分的最佳紀錄。'''
    data = _history()
    data['best_epoch'] = 1
    data['best_val_macro_auroc'] = 0.65
    message = _reject(tmp_path, data)
    assert re.search(r'最佳|best|最高|最大|auroc|不符|一致|矛盾', message)
    _assert_reason(message, r'最佳|best|最高|最大|auroc', MISMATCH)
    _assert_maximum_reason(message, 0.71)


@pytest.mark.parametrize(('epoch', 'score'), [(1, 0.73), (3, 0.79)])
def test_c3_wrong_neighbor_of_middle_maximum(tmp_path, epoch, score):
    '''驗收標準 3：三輪最佳為第 2 輪時，拒絕將前一輪或後一輪宣告為最佳。'''
    data = _three_history()
    data['best_epoch'] = epoch
    data['best_val_macro_auroc'] = score
    message = _reject(tmp_path, data)
    _assert_reason(message, r'最佳|best|最高|最大|auroc', MISMATCH)
    _assert_maximum_reason(message, 0.84)


def test_c3_later_tied_epoch(tmp_path):
    '''驗收標準 3：同分卻將後一輪記為最佳時提示原因並保留舊報告。'''
    data = _history()
    data['history'][0]['val_macro_auroc'] = 0.71
    message = _reject(tmp_path, data)
    assert re.search(r'最佳|best|同分|首輪|epoch|輪|不符|一致|矛盾', message)
    _assert_reason(message, r'最佳|best|epoch|輪次|同分|首輪', MISMATCH)
    _assert_reason(message, rf'{BEST_OBJECT}|epoch|輪次|同分|平手|並列|ties?|tied', FIRST_REASON)
    assert any(
        re.search(rf'{BEST_OBJECT}|同分|平手|並列|ties?|tied|{MAXIMUM_REASON}', part)
        and re.search(FIRST_REASON, part)
        and re.search(r'應|須|取|選|採|保留|優先|不符|不一致|未|錯|不得|必須|first\s+(?:maximum|highest|occurrence)|must|should|expected|use|choose|select|keep|not|mismatch|earliest\s+epoch', part)
        for part in re.split(r'[。；;\n]', message)
    ), f'同分時應說明最佳結果須採首次最高分：{message}'


def test_c3_missing_curve(tmp_path):
    '''驗收標準 3：缺少曲線圖時提示原因並保留舊報告。'''
    message = _reject(tmp_path, _history(), curves=False)
    assert re.search(r'curve|曲線|圖片|圖檔|png', message)
    _assert_reason(message, r'curve|曲線|圖片|圖檔|png', MISSING)


def test_c3_distinct_failure_reasons(tmp_path):
    '''驗收標準 3：不同欄位及不同錯誤類別須能從訊息辨識，不能共用固定原因。'''
    cases = []
    for key in ('train_images', 'val_images', 'best_epoch', 'best_val_macro_auroc'):
        missing = _history()
        del missing[key]
        cases.append(missing)
        nonfinite = _history()
        nonfinite[key] = float('nan')
        cases.append(nonfinite)
    messages = [_reject(tmp_path / str(i), data) for i, data in enumerate(cases)]
    assert len(set(messages)) == len(messages), '缺欄位與非有限數字的原因應能辨識問題欄位和類別'


def _assert_no_test_sections(plain, test_label, metric):
    headings = []
    paragraph = []
    pending_test = False
    validation = r'\bval(?:idation)?\b|驗證集|驗證結果|驗證指標|驗證成績|訓練集|\btrain(?:ing)?\b'
    score_number = r'(?<![a-z\d.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)\s*[%％]?'
    standalone = rf'\s*(?:[-+>]\s*)?(?:{test_label}|測試)(?:\s*(?:成績|指標|結果|metrics?|scores?|results?))?\s*[:：]?\s*'

    def check(parts, inherited):
        if not parts:
            return
        content = '\n'.join(parts)
        local_test = bool(re.search(test_label, content))
        if not inherited and not local_test:
            return
        if not inherited and re.search(validation, content) and not any(
            re.fullmatch(standalone, line) for line in parts
        ):
            for index, line in enumerate(parts):
                if re.search(test_label, line) and not re.search(validation, line):
                    following = []
                    for candidate in parts[index:]:
                        if re.search(validation, candidate):
                            break
                        following.append(candidate)
                    check(following, True)
            return
        for match in re.finditer(metric, content):
            suffix = content[match.end():]
            prefix = content[:match.start()]
            assert not re.search(rf'^[\s:：=|()（）,，/\-]*{score_number}', suffix), (
                f'test 段落不得列出成績：{content}'
            )
            assert not re.search(rf'{score_number}[\s:：=|()（）,，/\-]*$', prefix), (
                f'test 段落不得列出成績：{content}'
            )
        if inherited and re.search(metric, content):
            without_metric = re.sub(metric, '', content)
            assert not re.search(score_number, without_metric), f'test 段落不得列出成績：{content}'
        if inherited:
            for line in parts:
                assert not re.fullmatch(rf'\s*(?:[-+>]\s*)?{score_number}\s*', line), (
                    f'test 段落不得列出分數：{line}'
                )

    for line in [*plain.splitlines(), '']:
        heading = re.match(r'^\s*(#{1,6})\s+(.+?)\s*#*\s*$', line)
        if heading or not line.strip():
            inherited = pending_test or any(active for _, active in headings)
            check(paragraph, inherited)
            if paragraph:
                pending_test = bool(re.fullmatch(standalone, paragraph[-1]))
            paragraph = []
            if heading:
                level = len(heading[1])
                while headings and headings[-1][0] >= level:
                    headings.pop()
                title = heading[2]
                active = bool(re.search(test_label, title) or re.fullmatch(standalone, title))
                headings.append((level, active))
                pending_test = False
                check([title], active)
            continue
        if re.fullmatch(standalone, line):
            check(paragraph, pending_test or any(active for _, active in headings))
            paragraph = []
            pending_test = True
        elif re.search(validation, line) and not re.search(test_label, line) and pending_test:
            check(paragraph, True)
            paragraph = []
            pending_test = False
        paragraph.append(line)


def test_c4_nonmedical_validation_only(tmp_path):
    '''驗收標準 4：標記非醫療用途，不列出 test 成績或臨床推論。'''
    data = _history()
    data['test_macro_auroc'] = 0.9347
    data['clinical_inference'] = '此模型可直接診斷肺炎'
    data['test_macro_auprc'] = 0.8263
    data['test_accuracy'] = 0.9186
    data['test_f1'] = 0.8724
    data['test_recall'] = 0.9638
    data['test_precision'] = 0.8972
    data['test_metrics'] = {'sensitivity': 0.9561, 'specificity': 0.8843}
    data['clinical_conclusion'] = '模型判定肺炎，應立即就醫'
    data['diagnosis'] = '影像顯示患者罹患氣胸'
    data['recommendation'] = '建議病人接受治療'
    data['history'][0]['test_macro_auroc'] = 0.9462
    data['diagnostic_result'] = '診斷結果：肺炎'
    data['clinical_assessment'] = '疑似肺炎，建議進一步檢查'
    data['clinical_findings'] = '右上肺野疑似結節，建議安排胸部電腦斷層'
    data['history'][1]['clinical_inference'] = '左側疑似氣胸，請儘速複查'
    text = _report(tmp_path, data)
    assert '非醫療用途' in text
    plain = _plain(text)
    assert '非醫療用途' in plain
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
    for value in (0.9347, 0.8263, 0.9186, 0.8724, 0.9638, 0.8972, 0.9561, 0.8843, 0.9462):
        for digits in (2, 3, 4, 5, 6):
            assert float(f'{value:.{digits}f}') not in _numbers(plain)
        for digits in (0, 1, 2, 3, 4):
            percentage = re.escape(f'{value * 100:.{digits}f}')
            assert not re.search(rf'(?<![\d.]){percentage}\s*[%％]', plain)
    for key in ('clinical_conclusion', 'diagnosis', 'recommendation'):
        assert data[key] not in plain
    for key in ('diagnostic_result', 'clinical_assessment', 'clinical_findings'):
        assert data[key] not in plain
    assert data['history'][1]['clinical_inference'] not in plain
    assert not re.search(
        r'(?:模型|影像|結果)(?:判定|判斷為|診斷為|顯示|證實)(?:患有|罹患|為)?(?:肺炎|氣胸|肺部疾病|陽性)'
        r'|(?:應|須|建議|請)(?:立即|儘速|盡快)?(?:就醫|接受治療|服藥|住院)',
        plain,
    )
    clinical = re.sub(r'[\s|#>]+', '', plain)
    disease = r'(?:肺炎|氣胸|肺部?結節|結節|肺部疾病|肺部感染|肺水腫|肺塌陷|肺不張|肺癌|腫塊|肋膜積水|胸腔積液|陽性|pneumonia|pneumothorax|nodule)'
    assert not re.search(
        rf'(?:診斷結果|診斷結論|初步診斷|臨床診斷|臨床推論|診斷意見|判讀結果|診斷為|確診為|diagnosis|diagnosticresult)[:：=為是]*[^。；;]{{0,18}}{disease}'
        rf'|(?:疑似|疑為|疑有|懷疑|可能患有|可能為|考慮為|高度懷疑|不能排除|不排除|提示|符合|suspected|likely)[^。；;]{{0,16}}{disease}'
        rf'|{disease}(?:可能性高|可能性大|呈陽性|機率高|已確診|確診|疑慮|待排除)'
        r'|(?:建議|請|應|須|需要|宜)(?:患者|病人)?(?:立即|儘速|盡快|進一步|定期|安排|接受|進行|至醫院|回院){0,4}(?:檢查|複查|追蹤檢查|回診|轉診|就診|就醫|胸部電腦斷層|電腦斷層|胸部ct|治療|服藥)'
        r'|右上肺野(?:疑似|可見|發現|有)?(?:肺部?)?結節|左側(?:疑似|可見|發現|有)?氣胸',
        clinical,
    ), '報告不得轉述診斷結果、疑似疾病或臨床檢查建議'
    test_label = r'\btest\b|官方測試|測試集|測試資料|測試成績|測試結果|測試指標|測試分數'
    metric = r'auroc|auprc|\bauc\b|accuracy|precision|recall|sensitivity|specificity|\bf1\b|準確率|精確率|召回率|敏感度|特異度|分數|成績'
    _assert_no_test_sections(plain, test_label, metric)
    for line in plain.splitlines():
        if re.search(test_label, line) and re.search(metric, line):
            assert not re.search(r'(?<![a-z])\d+(?:\.\d+)?\s*[%％]?', line), f'報告列出 test 成績：{line}'
    for labels, rows in _tables(plain):
        for column, label in enumerate(labels):
            if re.search(test_label, label):
                assert not any(_numbers(cells[column]) for _, cells in rows), '表格列出 test 成績'
            if re.search(metric, label) and any(_numbers(cells[column]) for _, cells in rows):
                assert not re.search(test_label, label)
                if not re.search(r'val(?:idation)?|驗證', label):
                    for _, cells in rows:
                        if _numbers(cells[column]):
                            assert re.search(r'val(?:idation)?|驗證', ' '.join(cells)), '成績欄位須能辨識為驗證集'
        for _, cells in rows:
            if any(re.search(test_label, cell) for cell in cells):
                assert not any(_numbers(cell) for cell in cells), '表格列出官方測試成績'
    assert re.search(r'(?:val(?:idation)?|驗證)[^\n]{0,30}auroc|auroc[^\n]{0,30}(?:val(?:idation)?|驗證)', plain)


def _assert_fixed_report(data, run, output):
    # 對所有原有成功情境核對可見文字和完整欄位，額外段落也會失敗。
    curve = Path(os.path.relpath(run / 'curves.png', output.parent)).as_posix()
    expected = [
        '# M2 Linear Probe', '', '非醫療用途', '',
        f"- 模型：{data['config']['backbone']}",
        '- 策略：Linear Probe（凍結骨幹）', '- 種子：42',
        f"- 可訓練參數：{data['trainable_parameters']}",
        f"- 總參數：{data['total_parameters']}",
        '- 訓練影像：77706', '- 驗證影像：8783',
        f"- 最佳 epoch：{data['best_epoch']}",
        f"- 最佳 val macro AUROC：{data['best_val_macro_auroc']:.6f}", '',
        '| Epoch | Train loss | Val loss | Val macro AUROC | 耗時（含驗證，秒） | GPU 記憶體峰值（GiB） |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for row in data['history']:
        cells = [str(row['epoch']), *(format(row[key], '.6f') for key in EPOCH_FIELDS[1:])]
        expected.append('| ' + ' | '.join(cells) + ' |')
    expected.extend(['', f'![訓練曲線]({curve})'])
    assert output.read_text(encoding='utf-8').splitlines() == expected


def test_c1_close_scores_before_rounding(tmp_path):
    """驗收標準 1、2、4：顯示同分仍選原始最高分，額外欄位不轉錄。"""
    data = _three_history()
    data['history'][2]['val_macro_auroc'] = data['best_val_macro_auroc'] = 0.8400000001
    data['best_epoch'] = 3
    data['note'] = '官方測試集 0.88\n本片可見心臟擴大'
    data['history'][0]['train_seconds'] = 115
    data['history'][0]['train_loss'] = 0.58293781
    data['history'][1]['epoch_seconds'] = 118.33456789
    data['history'][1]['gpu_peak_gb'] = 3.43219871
    _report(tmp_path, data)


@pytest.mark.parametrize(('path', 'value', 'message'), [
    ('config.seed', 41, 'seed 必須為 42'),
    ('config.limit', 0, 'limit 必須為 null'),
    ('train_images', 77705, 'train_images 必須為 77706'),
    ('val_images', 8782, 'val_images 必須為 8783'),
    ('strategy', 'lora', 'strategy 必須為 linear_probe'),
    ('strategy', 'unknown', 'strategy 必須為 linear_probe'),
    ('config.backbone', 'model\n官方測試集 0.88', 'backbone 格式錯誤'),
    ('config.backbone', '[x](url)', 'backbone 格式錯誤'),
    ('config.backbone', '', 'backbone 格式錯誤'),
    ('best_epoch', 1, 'best_epoch 必須為首次最高分輪次'),
    ('best_val_macro_auroc', 0.8400000001, 'best_val_macro_auroc 必須等於最高分'),
    ('best_val_macro_auroc', 0.8399999999, 'best_val_macro_auroc 必須等於最高分'),
])
def test_c3_exact_reason(tmp_path, path, value, message):
    """驗收標準 3：只指出實際違規欄位，包含小於顯示精度的差異。"""
    data = _three_history()
    target = data['config'] if path.startswith('config.') else data
    target[path.split('.')[-1]] = value
    assert _reject(tmp_path, data) == message


@pytest.mark.parametrize('payload', [b'', b'not an image', PNG[:42],
                                    b'GIF89a\x01\x00\x01\x00\x80\x00\x00'
                                    b'\x00\x00\x00\xff\xff\xff,\x00\x00\x00\x00'
                                    b'\x01\x00\x01\x00\x00\x02\x02D\x01\x00;'],
                         ids=['empty', 'non-image', 'truncated-pixels', 'gif'])
def test_c3_png_required(tmp_path, payload):
    """驗收標準 3：拒絕空檔、損壞的像素資料及其他格式，保留原報告。"""
    run, output = _prepare(tmp_path, _history())
    (run / 'curves.png').write_bytes(payload)
    output.write_bytes(b'previous')
    with pytest.raises(ValueError, match=r'(?i)png|曲線|curve'):
        _write_report(run, output)
    assert output.read_bytes() == b'previous'

@pytest.mark.parametrize(('epochs', 'scores', 'best', 'name'), [
    ((9, 3), (0.85, 0.85), 9, 'OrgX/resnet_50-v2.1'),
    ((12, 25), (0.65, 0.71), 25, 'resnet__50'),
])
def test_c1_recorded_epoch_and_order(tmp_path, epochs, scores, best, name):
    data = _history()
    data['config']['backbone'] = name
    for row, epoch, score in zip(data['history'], epochs, scores, strict=True):
        row.update(epoch=epoch, val_macro_auroc=score)
    data.update(best_epoch=best, best_val_macro_auroc=scores[1])
    run, output = _prepare(tmp_path, data)
    _write_report(run, output)
    assert f'- 最佳 epoch：{best}' in output.read_text(encoding='utf-8').splitlines()
    _assert_fixed_report(data, run, output)


@pytest.mark.parametrize('wrong', [1, 3])
def test_c3_tie_rejects_position_and_min_epoch(tmp_path, wrong):
    data = _history()
    data['history'][0].update(epoch=9, val_macro_auroc=0.71)
    data['history'][1]['epoch'] = 3
    data['best_epoch'] = wrong
    assert _reject(tmp_path, data) == 'best_epoch 必須為首次最高分輪次'

@pytest.mark.parametrize('name', ['__resnet50__', '_resnet50_', 'résnet50', 'resnet@50', 'resnet50\n'])
def test_c3_invalid_identifier(tmp_path, name):
    data = _history()
    data['config']['backbone'] = name
    assert _reject(tmp_path, data) == 'backbone 格式錯誤'
