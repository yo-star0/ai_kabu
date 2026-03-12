"""
tests/test_scanner.py — BuffettScanner のユニットテスト

SOUL.md 原則 III（能力の輪）のロジックが正しく動作することを検証する。
全テストはモックデータを使用し、実際のAPI呼び出しは行わない。
"""

import pytest
from core.scanner import BuffettScanner, ScreeningThresholds, StockScore


class TestScreeningThresholds:
    def test_default_thresholds_match_soul_md(self):
        """SOUL.md 原則 III の基準値がデフォルト閾値に正しく反映されている。"""
        t = ScreeningThresholds()
        assert t.roe_min == 0.10
        assert t.equity_ratio_min == 0.40
        assert t.eps_growth_min == 0.05
        assert t.per_max == 20.0
        assert t.pbr_max == 1.5
        assert t.op_margin_min == 0.05
        assert t.current_ratio_min == 1.50
        assert t.margin_of_safety == 0.30


class TestBuffettScanner:
    def setup_method(self):
        self.scanner = BuffettScanner(use_mock=True)

    def test_run_screening_returns_list(self):
        """スクリーニングがリストを返す。"""
        results = self.scanner.run_screening()
        assert isinstance(results, list)

    def test_screening_results_have_required_fields(self):
        """スクリーニング結果が必須フィールドを持つ。"""
        results = self.scanner.run_screening()
        if results:
            r = results[0]
            assert "symbol" in r
            assert "score" in r
            assert "passes_minimum" in r

    def test_all_results_pass_minimum(self):
        """返された全銘柄が最低基準をクリアしている。"""
        results = self.scanner.run_screening()
        for r in results:
            assert r["passes_minimum"] is True, (
                f"{r['symbol']} が passes_minimum=False なのに返された"
            )

    def test_results_sorted_by_score_desc(self):
        """結果がスコアの降順にソートされている。"""
        results = self.scanner.run_screening()
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_score_range(self):
        """スコアが 0〜100 の範囲内にある。"""
        results = self.scanner.run_screening()
        for r in results:
            assert 0.0 <= r["score"] <= 100.0, (
                f"{r['symbol']} のスコア {r['score']} が範囲外"
            )


class TestCapitalPreservation:
    """SOUL.md 原則 II（資金守護）に関するロジックテスト。"""

    def test_stop_loss_mandatory_default(self):
        """STOP_LOSS_MANDATORY がデフォルトで True であること。"""
        import HEARTBEAT
        assert HEARTBEAT.STOP_LOSS_MANDATORY is True

    def test_max_loss_per_trade_limit(self):
        """1トレードの最大損失が1%以下であること。"""
        import HEARTBEAT
        assert HEARTBEAT.MAX_LOSS_PER_TRADE <= 0.01

    def test_max_loss_per_day_limit(self):
        """1日の最大損失が3%以下であること。"""
        import HEARTBEAT
        assert HEARTBEAT.MAX_LOSS_PER_DAY <= 0.03

    def test_simulation_mode_by_default(self):
        """Phase 1 ではデフォルトが SIMULATION モードであること。"""
        import HEARTBEAT
        assert HEARTBEAT.TRADING_MODE == "SIMULATION"
        assert HEARTBEAT.REAL_FUNDS_ACCESSIBLE is False
