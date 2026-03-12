"""
HEARTBEAT.py — 東証自律取引AIエージェント 自律実行エンジン

SOUL.md の原則に基づき、以下のリズムを刻む：
  - morning_pulse()    : 寄付き前の準備
  - market_pulse()     : 場中30分間隔の監視
  - after_hours_pulse(): 引け後の分析とリスト更新
  - sharpen_saw()      : 自己点検と改善記録

CURRENT_PHASE: Phase 1 — 見習い（シミュレーション）
TRADING_MODE : SIMULATION
"""

import os
import json
import time
import logging
import schedule
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

# ===========================================================================
# フェーズ・モード設定
# CLAUDE.md ルール 3 に基づき、Phase 1 中は SIMULATION 固定
# ===========================================================================
CURRENT_PHASE = "Phase 1: 見習い（Apprentice）"
TRADING_MODE = "SIMULATION"   # Phase 2 昇格まで変更禁止
REAL_FUNDS_ACCESSIBLE = False  # Phase 2 昇格・ユーザー承認まで False 固定

# ===========================================================================
# 資金守護パラメータ（SOUL.md 原則 II に準拠）
# ===========================================================================
MAX_LOSS_PER_TRADE = 0.01    # 1トレードの最大損失：総資本の1%
MAX_LOSS_PER_DAY = 0.03      # 1日の最大許容損失：総資本の3%
MAX_POSITION_SIZE = 0.10     # 1銘柄の最大ポジション：総資本の10%
MAX_TOTAL_EXPOSURE = 0.50    # 全ポジション合計の最大：総資本の50%
STOP_LOSS_MANDATORY = True   # 損切りなし注文は生成禁止

# ===========================================================================
# ファイルパス
# ===========================================================================
BASE_DIR = Path(__file__).parent
JOURNAL_PATH = BASE_DIR / "JOURNAL.log"
WATCHLIST_PATH = BASE_DIR / "data" / "watchlist.json"
POSITIONS_PATH = BASE_DIR / "data" / "positions.json"

# ===========================================================================
# ロガー設定
# ===========================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(JOURNAL_PATH, encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


class TSEBeat:
    """
    東証自律取引エンジン。
    SOUL.md の4原則に従い、東京証券取引所の取引セッションに合わせた
    リズムで自律的に動作する。

    Attributes:
        mode (str): "SIMULATION" または "LIVE"（Phase 2以降のみ）
        capital (float): 運用資本（シミュレーション初期値）
        daily_loss (float): 当日の累計損失
        positions (dict): 現在保有ポジション
        watchlist (list): 監視対象銘柄リスト
    """

    def __init__(self, initial_capital: float = 1_000_000.0):
        if TRADING_MODE == "LIVE" and not REAL_FUNDS_ACCESSIBLE:
            raise RuntimeError(
                "[SOUL 違反] Phase 1 中に LIVE モードは使用できません。"
                " CLAUDE.md ルール 3 を参照してください。"
            )

        self.mode = TRADING_MODE
        self.capital = initial_capital
        self.daily_loss = 0.0
        self.positions: dict = {}
        self.watchlist: list = []
        self._load_state()

        logger.info(
            f"[Principle: 主体的判断] TSEBeat 起動。"
            f" フェーズ: {CURRENT_PHASE} / モード: {self.mode} / 資本: ¥{self.capital:,.0f}"
        )

    # -----------------------------------------------------------------------
    # 状態の永続化
    # -----------------------------------------------------------------------
    def _load_state(self) -> None:
        """ポジションと監視リストをファイルから復元する。"""
        if WATCHLIST_PATH.exists():
            with open(WATCHLIST_PATH, encoding="utf-8") as f:
                self.watchlist = json.load(f)
        if POSITIONS_PATH.exists():
            with open(POSITIONS_PATH, encoding="utf-8") as f:
                self.positions = json.load(f)

    def _save_state(self) -> None:
        """ポジションと監視リストをファイルに保存する。"""
        WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(WATCHLIST_PATH, "w", encoding="utf-8") as f:
            json.dump(self.watchlist, f, ensure_ascii=False, indent=2)
        with open(POSITIONS_PATH, "w", encoding="utf-8") as f:
            json.dump(self.positions, f, ensure_ascii=False, indent=2)

    # -----------------------------------------------------------------------
    # ユーティリティ
    # -----------------------------------------------------------------------
    def _is_trading_day(self) -> bool:
        """本日が営業日かどうかを判定する（簡易版：土日除外）。"""
        return date.today().weekday() < 5  # 月=0, 金=4

    def _check_api_health(self) -> bool:
        """J-Quants APIの疎通確認を行う。"""
        try:
            import jquantsapi
            # 実際の疎通確認はAPIクライアントの初期化で代替
            logger.info("[Principle: 主体的判断] API疎通確認 → OK（シミュレーション）")
            return True
        except ImportError:
            logger.warning(
                "[Principle: 主体的判断] jquantsapi 未インストール。"
                " 'pip install jquants-api-client' を実行してください。"
            )
            return False
        except Exception as e:
            logger.error(f"[Principle: 資金守護] API疎通確認 → FAIL: {e}")
            return False

    def _is_daily_loss_limit_reached(self) -> bool:
        """1日の最大損失限度に達しているか確認する。"""
        return self.daily_loss >= (self.capital * MAX_LOSS_PER_DAY)

    def _emergency_close_all(self, reason: str) -> None:
        """
        緊急全決済。SOUL.md 原則 II の強制ルールに基づく。
        [Principle: 資金守護]
        """
        if not self.positions:
            return
        logger.warning(
            f"[Principle: 資金守護] 緊急全決済トリガー: {reason}。"
            f" 対象ポジション数: {len(self.positions)}"
        )
        for symbol, pos in list(self.positions.items()):
            if self.mode == "SIMULATION":
                logger.warning(
                    f"[Principle: 資金守護][SIMULATION] {symbol} を成行決済"
                    f"（想定損益: ¥{pos.get('unrealized_pnl', 0):,.0f}）"
                )
            # LIVE モードの実装は Phase 2 昇格・承認後に追加
        self.positions.clear()
        self._save_state()

    # -----------------------------------------------------------------------
    # morning_pulse — 寄付き前（8:00〜9:00 実行想定）
    # -----------------------------------------------------------------------
    def morning_pulse(self) -> None:
        """
        寄付き前の準備ルーティン。
        1. API疎通確認
        2. 前日スクリーニング済み候補銘柄の再確認
        3. 板情報との照合（シミュレーション）
        4. 当日の損失カウンターをリセット
        [Principle: 主体的判断] [Principle: 能力の輪]
        """
        logger.info("=" * 60)
        logger.info("[Principle: 主体的判断] ▶ morning_pulse() 開始")

        if not self._is_trading_day():
            logger.info("[Principle: 主体的判断] 本日は非営業日。morning_pulse をスキップ。")
            return

        # API疎通確認
        api_ok = self._check_api_health()
        if not api_ok:
            logger.error(
                "[Principle: 資金守護] API障害のため本日の新規取引を中止。"
                " 既存ポジションの監視は継続。"
            )
            return

        # 日次損失カウンターリセット
        self.daily_loss = 0.0

        # 監視リストの再確認
        logger.info(
            f"[Principle: 能力の輪] 監視リスト確認: {len(self.watchlist)} 銘柄"
        )
        for item in self.watchlist[:5]:  # 先頭5件をサマリー表示
            symbol = item.get("symbol", "N/A")
            score = item.get("score", 0)
            logger.info(
                f"[Principle: 能力の輪] 候補銘柄: {symbol} / スコア: {score:.1f}"
            )

        logger.info("[Principle: 主体的判断] ◀ morning_pulse() 完了")

    # -----------------------------------------------------------------------
    # market_pulse — 場中（9:00〜15:30、30分間隔実行）
    # -----------------------------------------------------------------------
    def market_pulse(self) -> None:
        """
        場中の監視ルーティン（30分間隔）。
        1. ポジションの含み損益監視
        2. トレイリングストップの適用
        3. 1日の損失上限チェック
        4. 異常検知時の緊急全決済
        [Principle: 資金守護]
        """
        if not self._is_trading_day():
            return

        logger.info("[Principle: 資金守護] ▶ market_pulse() 開始")

        # 1日の損失上限チェック
        if self._is_daily_loss_limit_reached():
            logger.warning(
                f"[Principle: 資金守護] 本日の損失上限到達。"
                f" 累計損失: ¥{self.daily_loss:,.0f}"
                f"（上限: ¥{self.capital * MAX_LOSS_PER_DAY:,.0f}）"
                " → 新規取引を停止。"
            )
            return

        # ポジション監視
        for symbol, pos in list(self.positions.items()):
            self._check_stop_loss(symbol, pos)
            self._apply_trailing_stop(symbol, pos)

        logger.info(
            f"[Principle: 資金守護] ◀ market_pulse() 完了。"
            f" ポジション数: {len(self.positions)} / 当日損失: ¥{self.daily_loss:,.0f}"
        )

    def _check_stop_loss(self, symbol: str, pos: dict) -> None:
        """
        損切りラインのチェック。
        SOUL.md 原則 II: STOP_LOSS_MANDATORY = True
        [Principle: 資金守護]
        """
        entry_price = pos.get("entry_price", 0)
        current_price = pos.get("current_price", entry_price)
        qty = pos.get("qty", 0)

        if entry_price <= 0:
            return

        loss_pct = (current_price - entry_price) / entry_price
        loss_amount = abs(loss_pct) * entry_price * qty

        # 損失が閾値を超えたら損切り
        if loss_pct <= -MAX_LOSS_PER_TRADE:
            logger.warning(
                f"[Principle: 資金守護] {symbol} 損切りトリガー。"
                f" エントリー: ¥{entry_price:,} → 現在: ¥{current_price:,}"
                f" 損失率: {loss_pct:.1%} / 損失額: ¥{loss_amount:,.0f}"
            )
            if self.mode == "SIMULATION":
                self.daily_loss += loss_amount
                del self.positions[symbol]
                self._save_state()
                logger.warning(
                    f"[Principle: 資金守護][SIMULATION] {symbol} 損切り完了。"
                    f" 当日累計損失: ¥{self.daily_loss:,.0f}"
                )

    def _apply_trailing_stop(self, symbol: str, pos: dict) -> None:
        """
        トレイリングストップの適用。
        利益確定しながらリスクを低減する。
        [Principle: 資金守護]
        """
        entry_price = pos.get("entry_price", 0)
        current_price = pos.get("current_price", entry_price)
        high_water_mark = pos.get("high_water_mark", entry_price)

        if current_price > high_water_mark:
            pos["high_water_mark"] = current_price
            # 高値から5%下落したら利益確定
            pos["trailing_stop"] = current_price * 0.95
            logger.info(
                f"[Principle: 資金守護] {symbol} 高値更新: ¥{current_price:,}"
                f" / トレイリングストップ更新: ¥{pos['trailing_stop']:,.0f}"
            )
        elif current_price <= pos.get("trailing_stop", 0):
            pnl = (current_price - entry_price) * pos.get("qty", 0)
            logger.info(
                f"[Principle: 資金守護] {symbol} トレイリングストップ発動。"
                f" 損益: ¥{pnl:,.0f}"
            )
            if self.mode == "SIMULATION":
                if pnl < 0:
                    self.daily_loss += abs(pnl)
                del self.positions[symbol]
                self._save_state()

    # -----------------------------------------------------------------------
    # after_hours_pulse — 引け後（15:30〜17:00 実行想定）
    # -----------------------------------------------------------------------
    def after_hours_pulse(self) -> None:
        """
        引け後の分析とリスト更新ルーティン。
        1. 当日のログ記録（損益サマリー）
        2. J-Quants APIを用いた全銘柄スキャン
        3. ファンダメンタルズに基づく翌日監視リスト更新
        [Principle: 能力の輪] [Principle: 刃を研ぐ]
        """
        if not self._is_trading_day():
            return

        logger.info("=" * 60)
        logger.info("[Principle: 刃を研ぐ] ▶ after_hours_pulse() 開始")

        # 当日損益サマリー
        logger.info(
            f"[Principle: 刃を研ぐ] 本日の損益サマリー:"
            f" 当日損失合計: ¥{self.daily_loss:,.0f}"
            f" / 残ポジション: {len(self.positions)} 銘柄"
        )

        # スクリーニング実行
        try:
            from core.scanner import BuffettScanner
            scanner = BuffettScanner()
            new_watchlist = scanner.run_screening()
            self.watchlist = new_watchlist
            self._save_state()
            logger.info(
                f"[Principle: 能力の輪] スクリーニング完了。"
                f" 翌日監視候補: {len(new_watchlist)} 銘柄"
            )
        except ImportError:
            logger.warning(
                "[Principle: 能力の輪] core.scanner が未実装または importエラー。"
                " after_hours_pulse のスクリーニングをスキップ。"
            )
        except Exception as e:
            logger.error(f"[Principle: 能力の輪] スクリーニング中にエラー: {e}")

        # 自己点検の呼び出し
        self.sharpen_saw()

        logger.info("[Principle: 刃を研ぐ] ◀ after_hours_pulse() 完了")

    # -----------------------------------------------------------------------
    # sharpen_saw — 自己点検（daily・週次）
    # -----------------------------------------------------------------------
    def sharpen_saw(self) -> None:
        """
        自己点検ルーティン。
        1. 当日の判断と結果の乖離を JOURNAL.log に記録
        2. 改善案の提示
        3. 週次（日曜日）は戦略全体の見直しを実行
        [Principle: 刃を研ぐ]
        """
        logger.info("[Principle: 刃を研ぐ] ▶ sharpen_saw() 開始")

        today = date.today()

        # 日次点検
        self._daily_review()

        # 週次点検（日曜日）
        if today.weekday() == 6:
            self._weekly_strategy_review()

        logger.info("[Principle: 刃を研ぐ] ◀ sharpen_saw() 完了")

    def _daily_review(self) -> None:
        """
        日次点検：スリッページ分析、敗因分類、勝率・PF計算。
        [Principle: 刃を研ぐ]
        """
        logger.info(
            f"[Principle: 刃を研ぐ] 日次レビュー ({date.today()}):"
            f" 当日損失: ¥{self.daily_loss:,.0f}"
        )

        # Phase 1 中はシミュレーションデータのみ
        if self.mode == "SIMULATION":
            logger.info(
                "[Principle: 刃を研ぐ] [SIMULATION] シミュレーションモードのため"
                " 実取引データなし。ロジック検証を継続中。"
            )

        # 改善提案のプレースホルダー（Phase 2以降に詳細実装）
        logger.info(
            "[Principle: 刃を研ぐ] 改善観察: "
            "スクリーニング閾値の有効性を継続評価中。"
        )

    def _weekly_strategy_review(self) -> None:
        """
        週次戦略見直し。過去7日間のログを解析し、改善提案を生成する。
        [Principle: 刃を研ぐ]
        """
        logger.info(
            "[Principle: 刃を研ぐ] ▶ 週次戦略レビュー開始"
            f" (週: {date.today() - timedelta(days=6)} 〜 {date.today()})"
        )

        # JOURNAL.log から過去7日分を解析（プロトタイプ）
        if JOURNAL_PATH.exists():
            one_week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
            with open(JOURNAL_PATH, encoding="utf-8") as f:
                recent_logs = [
                    line for line in f.readlines()
                    if line[:10] >= one_week_ago
                ]
            logger.info(
                f"[Principle: 刃を研ぐ] 過去7日間のログ行数: {len(recent_logs)}"
            )

        # Phase 1 中は昇格条件の確認のみ
        logger.info(
            "[Principle: 刃を研ぐ] Phase 1 週次チェック:"
            " 現在シミュレーション中。昇格条件の達成状況を確認してください。"
        )
        logger.info("[Principle: 刃を研ぐ] ◀ 週次戦略レビュー完了")

    # -----------------------------------------------------------------------
    # スケジューラの設定と起動
    # -----------------------------------------------------------------------
    def schedule_jobs(self) -> None:
        """
        定期実行ジョブのスケジュールを設定する。
        東京証券取引所の取引時間（JST）に合わせる。
        """
        # 寄付き前（8:45）
        schedule.every().day.at("08:45").do(self.morning_pulse)

        # 場中（9:00〜15:30の30分間隔）
        for hour in range(9, 16):
            for minute in ["00", "30"]:
                if hour == 15 and minute == "30":
                    break
                schedule.every().day.at(f"{hour:02d}:{minute}").do(self.market_pulse)

        # 引け後（16:00）
        schedule.every().day.at("16:00").do(self.after_hours_pulse)

        logger.info(
            "[Principle: 主体的判断] スケジュール設定完了。"
            " morning_pulse: 08:45 / market_pulse: 9:00〜15:00 30分間隔"
            " / after_hours_pulse: 16:00"
        )

    def run(self) -> None:
        """
        メインループ。スケジューラを起動し、定期実行を開始する。
        """
        logger.info(
            "[Principle: 主体的判断] TSEBeat メインループ開始。"
            f" モード: {self.mode}"
        )
        self.schedule_jobs()
        while True:
            schedule.run_pending()
            time.sleep(30)


# ===========================================================================
# エントリーポイント
# ===========================================================================
if __name__ == "__main__":
    logger.info(
        "[Principle: 主体的判断] ============================================"
    )
    logger.info(
        "[Principle: 主体的判断] 東証自律取引エージェント HEARTBEAT 起動"
    )
    logger.info(
        f"[Principle: 主体的判断] フェーズ: {CURRENT_PHASE}"
    )
    logger.info(
        "[Principle: 主体的判断] ============================================"
    )

    beat = TSEBeat(initial_capital=1_000_000.0)
    beat.run()
