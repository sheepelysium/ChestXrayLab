def summarize(targets, scores):
    """計算逐類 AUROC、AUPRC、盛行率及 macro 指標。"""
    raise NotImplementedError


def validation_thresholds(targets, scores):
    """計算驗證集各類固定敏感度閾值及對應指標。"""
    raise NotImplementedError
