"""Translate report files survive a transient share refusal on open (Dominic 2616563, 2026-12-11: EAGAIN on
``Translated_Prune_Graph.tsv`` stopped the whole Translate)."""
from __future__ import annotations

import builtins
import errno
import json
import os

from nornir_imageregistration.translate_report import TranslateReport, load_graph


def test_report_and_graph_writes_retry_a_transient_refusal(tmp_path, monkeypatch) -> None:
    real_open = builtins.open
    refused: list[str] = []

    def flaky_open(path, mode='r', *args, **kwargs):
        if 'w' in mode and str(path) not in refused:
            refused.append(str(path))
            raise BlockingIOError(errno.EAGAIN, 'Resource temporarily unavailable', str(path))
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', flaky_open)
    report = TranslateReport(review_reasons=['x'])
    report_path = os.path.join(tmp_path, 'r.json')
    graph_path = os.path.join(tmp_path, 'g.tsv')
    report.save(report_path)
    report.save_graph(graph_path)
    monkeypatch.setattr(builtins, 'open', real_open)

    assert refused == [report_path, graph_path]
    with open(report_path, encoding='utf-8') as f:
        assert json.load(f)['review_reasons'] == ['x']
    assert load_graph(graph_path) == []
