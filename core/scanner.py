"""
core/scanner.py — バフェット流ファンダメンタルズスクリーニングエンジン

SOUL.md 原則 III（能力の輪）に基づき、J-Quants API から取得した
財務データを用いて「財務的に健全で割安な銘柄」を抽出する。

スクリーニング基準（SOUL.md 原則 III より）：
  - ROE（自己資本利益率）     : 最低 ≥ 10% / 優良 ≥ 15%
  - 自己資本比率              : 最低 ≥ 40% / 優良 ≥ 60%
  - EPS成長率（3年平均）      : 最低 ≥ 5%  / 優良 ≥ 10%
  - PER（株価収益率）         : 最低 ≤ 20倍 / 優良 ≤ 15倍
  - PBR（株価純資産倍率）     : 最低 ≤ 1.5倍 / 優良 ≤ 1.0倍
  - 営業利益率               : 最低 ≥ 5%  / 優良 ≥ 10%
  - 流動比率                 : 最低 ≥ 150% / 優良 ≥ 200%
  - 安全域（Margin of Safety）: 理論株価の 30%以上の乖離
"""

import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import date, timedelta
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


# ===========================================================================
# スクリーニング閾値（SOUL.md 原則 III に準拠）
# ===========================================================================
@dataclass
class ScreeningThresholds:
    """スクリーニング閾値の定義。変更にはユーザー承認が必要（CLAUDE.md ルール 4-2）。"""

    # ROE（自己資本利益率）
    roe_min: float = 0.10        # 最低10%
    roe_good: float = 0.15       # 優良15%

    # 自己資本比率
    equity_ratio_min: float = 0.40   # 最低40%
    equity_ratio_good: float = 0.60  # 優良60%

    # EPS成長率（3年平均）
    eps_growth_min: float = 0.05     # 最低5%
    eps_growth_good: float = 0.10    # 優良10%

    # PER（株価収益率）
    per_max: float = 20.0        # 最大20倍
    per_good: float = 15.0       # 優良15倍以下

    # PBR（株価純資産倍率）
    pbr_max: float = 1.5         # 最大1.5倍
    pbr_good: float = 1.0        # 優良1.0倍以下

    # 営業利益率
    op_margin_min: float = 0.05  # 最低5%
    op_margin_good: float = 0.10 # 優良10%

    # 流動比率
    current_ratio_min: float = 1.50   # 最低150%
    current_ratio_good: float = 2.00  # 優良200%

    # 安全域（Margin of Safety）
    margin_of_safety: float = 0.30   # 理論株価の30%以上の乖離

    # 能力の輪：基本要件
    min_market_cap: float = 10_000_000_000  # 時価総額100億円以上
    min_listed_years: int = 3               # 上場から3年以上


@dataclass
class StockScore:
    """スクリーニング結果の銘柄スコア。"""

    symbol: str
    name: str = ""
    sector: str = ""

    # 財務指標
    roe: Optional[float] = None
    equity_ratio: Optional[float] = None
    eps_growth_3y: Optional[float] = None
    per: Optional[float] = None
    pbr: Optional[float] = None
    op_margin: Optional[float] = None
    current_ratio: Optional[float] = None
    market_cap: Optional[float] = None

    # 評価
    score: float = 0.0           # 総合スコア（0〜100点）
    passes_minimum: bool = False  # 最低基準クリア
    margin_of_safety_pct: Optional[float] = None  # 安全域（%）
    intrinsic_value: Optional[float] = None       # 理論株価（DCF簡易版）
    current_price: Optional[float] = None         # 現在価格
    disqualification_reason: str = ""             # 失格理由

    def to_dict(self) -> dict:
        return asdict(self)


class BuffettScanner:
    """
    バフェット流ファンダメンタルズスクリーニングエンジン。

    J-Quants API を使用して東証全銘柄のファンダメンタルズデータを取得し、
    SOUL.md 原則 III の基準でフィルタリングする。

    [Principle: 能力の輪] データが取得できない銘柄は全て除外する。
    """

    def __init__(
        self,
        thresholds: Optional[ScreeningThresholds] = None,
        use_mock: bool = False,
    ):
        """
        Args:
            thresholds: スクリーニング閾値（省略時はSOUL.md標準値）
            use_mock: True の場合、APIを呼ばずモックデータを使用
                      （テスト・シミュレーション用）
        """
        self.thresholds = thresholds or ScreeningThresholds()
        self.use_mock = use_mock
        self._client = None

        logger.info(
            "[Principle: 能力の輪] BuffettScanner 初期化完了。"
            f" use_mock={use_mock}"
        )

    def _get_client(self):
        """J-Quants API クライアントを初期化して返す。"""
        if self._client is not None:
            return self._client

        if self.use_mock:
            return None

        try:
            import jquantsapi
            refresh_token = os.environ.get("JQUANTS_REFRESH_TOKEN")
            if not refresh_token:
                raise ValueError(
                    "JQUANTS_REFRESH_TOKEN が設定されていません。"
                    " .env ファイルを確認してください。"
                )
            self._client = jquantsapi.Client(refresh_token=refresh_token)
            logger.info(
                "[Principle: 能力の輪] J-Quants APIクライアント初期化完了"
            )
            return self._client
        except ImportError:
            raise RuntimeError(
                "jquants-api-client が未インストールです。"
                " 'pip install jquants-api-client' を実行してください。"
            )

    # -----------------------------------------------------------------------
    # データ取得レイヤー
    # -----------------------------------------------------------------------
    def _fetch_listed_stocks(self) -> pd.DataFrame:
        """
        東証上場銘柄リストを取得する。
        [Principle: 能力の輪] J-Quants でデータが取得できない銘柄は除外。
        """
        if self.use_mock:
            return self._mock_listed_stocks()

        client = self._get_client()
        df = client.get_list_of_listed_info()
        logger.info(
            f"[Principle: 能力の輪] 上場銘柄リスト取得: {len(df)} 銘柄"
        )
        return df

    def _fetch_financial_statements(self, symbol: str) -> pd.DataFrame:
        """
        指定銘柄の財務諸表データを取得する。
        [Principle: 能力の輪] データが不完全な場合は None を返す。
        """
        if self.use_mock:
            return self._mock_financial_statements(symbol)

        try:
            client = self._get_client()
            df = client.get_statements_data(code=symbol)
            return df
        except Exception as e:
            logger.debug(
                f"[Principle: 能力の輪] {symbol} 財務データ取得失敗: {e}"
            )
            return pd.DataFrame()

    def _fetch_price_data(self, symbol: str, days: int = 30) -> pd.DataFrame:
        """指定銘柄の株価データを取得する。"""
        if self.use_mock:
            return self._mock_price_data(symbol)

        try:
            client = self._get_client()
            date_from = (date.today() - timedelta(days=days)).strftime("%Y-%m-%d")
            date_to = date.today().strftime("%Y-%m-%d")
            df = client.get_price_data(
                code=symbol,
                date_gte=date_from,
                date_lte=date_to,
            )
            return df
        except Exception as e:
            logger.debug(
                f"[Principle: 能力の輪] {symbol} 株価データ取得失敗: {e}"
            )
            return pd.DataFrame()

    # -----------------------------------------------------------------------
    # スクリーニングロジック
    # -----------------------------------------------------------------------
    def _compute_fundamentals(
        self, symbol: str, fin_df: pd.DataFrame, price_df: pd.DataFrame
    ) -> StockScore:
        """
        財務データから各指標を算出し、StockScore を生成する。
        [Principle: 能力の輪] 算出できない指標がある場合は失格とする。
        """
        score = StockScore(symbol=symbol)

        if fin_df.empty or price_df.empty:
            score.disqualification_reason = "財務データまたは株価データが取得できない"
            logger.debug(
                f"[Principle: 能力の輪] {symbol} 除外: {score.disqualification_reason}"
            )
            return score

        try:
            # 最新期・前期・前々期の財務データを取得
            fin_df_sorted = fin_df.sort_values(
                "DisclosedDate", ascending=False
            ).head(3)

            if len(fin_df_sorted) < 3:
                score.disqualification_reason = (
                    f"財務データが3期分未満（{len(fin_df_sorted)}期分のみ）"
                )
                return score

            latest = fin_df_sorted.iloc[0]
            prev = fin_df_sorted.iloc[1]
            prev2 = fin_df_sorted.iloc[2]

            # --- ROE（自己資本利益率）---
            net_income = latest.get("NetIncome", np.nan)
            equity = latest.get("Equity", np.nan)
            if pd.notna(net_income) and pd.notna(equity) and equity > 0:
                score.roe = net_income / equity

            # --- 自己資本比率 ---
            total_assets = latest.get("TotalAssets", np.nan)
            if pd.notna(equity) and pd.notna(total_assets) and total_assets > 0:
                score.equity_ratio = equity / total_assets

            # --- EPS成長率（3年平均） ---
            eps_latest = latest.get("EarningsPerShare", np.nan)
            eps_prev = prev.get("EarningsPerShare", np.nan)
            eps_prev2 = prev2.get("EarningsPerShare", np.nan)
            if (pd.notna(eps_latest) and pd.notna(eps_prev) and pd.notna(eps_prev2)
                    and eps_prev2 > 0 and eps_prev > 0):
                growth_1 = (eps_latest - eps_prev) / abs(eps_prev)
                growth_2 = (eps_prev - eps_prev2) / abs(eps_prev2)
                score.eps_growth_3y = (growth_1 + growth_2) / 2

            # --- 現在株価 ---
            if not price_df.empty:
                score.current_price = float(price_df["Close"].iloc[-1])

            # --- PER（株価収益率）---
            if pd.notna(eps_latest) and score.current_price and eps_latest > 0:
                score.per = score.current_price / eps_latest

            # --- PBR（株価純資産倍率）---
            bps = latest.get("BookValuePerShare", np.nan)
            if pd.notna(bps) and score.current_price and bps > 0:
                score.pbr = score.current_price / bps

            # --- 営業利益率 ---
            op_income = latest.get("OperatingIncome", np.nan)
            net_sales = latest.get("NetSales", np.nan)
            if pd.notna(op_income) and pd.notna(net_sales) and net_sales > 0:
                score.op_margin = op_income / net_sales

            # --- 流動比率 ---
            current_assets = latest.get("CurrentAssets", np.nan)
            current_liabilities = latest.get("CurrentLiabilities", np.nan)
            if (pd.notna(current_assets) and pd.notna(current_liabilities)
                    and current_liabilities > 0):
                score.current_ratio = current_assets / current_liabilities

            # --- 理論株価（DDM簡易版：EPS × 適正PER） ---
            # バフェット流の保守的な簡易DCF代替
            if pd.notna(eps_latest) and eps_latest > 0:
                # 成長率考慮の適正PER（PEGレシオ的アプローチ）
                expected_growth = score.eps_growth_3y or 0.05
                fair_per = min(15.0, max(8.0, (1 + expected_growth) * 10))
                score.intrinsic_value = eps_latest * fair_per

            # --- 安全域（Margin of Safety）---
            if score.intrinsic_value and score.current_price and score.intrinsic_value > 0:
                score.margin_of_safety_pct = (
                    (score.intrinsic_value - score.current_price) / score.intrinsic_value
                )

        except Exception as e:
            score.disqualification_reason = f"指標算出エラー: {e}"
            logger.warning(
                f"[Principle: 能力の輪] {symbol} 指標算出エラー: {e}"
            )

        return score

    def _evaluate_score(self, stock: StockScore) -> StockScore:
        """
        指標をSOUL.mdの基準と照合し、総合スコアを算出する。
        最低基準を全てクリアした場合のみ passes_minimum = True。
        [Principle: 能力の輪] [Principle: 安全域]
        """
        t = self.thresholds
        points = 0.0
        max_points = 0.0
        disqualifiers = []

        def score_metric(
            value: Optional[float],
            min_val: float,
            good_val: float,
            weight: float,
            higher_is_better: bool = True,
        ) -> tuple[float, bool]:
            """指標を採点する。(獲得ポイント, 最低基準クリア) を返す。"""
            nonlocal max_points
            max_points += weight
            if value is None:
                return 0.0, False
            passes = value >= min_val if higher_is_better else value <= min_val
            if not passes:
                return 0.0, False
            # 優良基準を超えていれば満点、最低基準だけなら半分
            is_good = value >= good_val if higher_is_better else value <= good_val
            return weight if is_good else weight * 0.5, True

        # ROE
        pts, ok = score_metric(stock.roe, t.roe_min, t.roe_good, 20.0)
        points += pts
        if not ok:
            disqualifiers.append(
                f"ROE={stock.roe:.1%}" if stock.roe is not None else "ROE=N/A"
            )

        # 自己資本比率
        pts, ok = score_metric(
            stock.equity_ratio, t.equity_ratio_min, t.equity_ratio_good, 20.0
        )
        points += pts
        if not ok:
            disqualifiers.append(
                f"自己資本比率={stock.equity_ratio:.1%}"
                if stock.equity_ratio is not None else "自己資本比率=N/A"
            )

        # EPS成長率
        pts, ok = score_metric(
            stock.eps_growth_3y, t.eps_growth_min, t.eps_growth_good, 15.0
        )
        points += pts
        if not ok:
            disqualifiers.append(
                f"EPS成長率={stock.eps_growth_3y:.1%}"
                if stock.eps_growth_3y is not None else "EPS成長率=N/A"
            )

        # PER（小さいほど良い）
        pts, ok = score_metric(
            stock.per, t.per_max, t.per_good, 15.0, higher_is_better=False
        )
        points += pts
        if not ok:
            disqualifiers.append(
                f"PER={stock.per:.1f}倍" if stock.per is not None else "PER=N/A"
            )

        # PBR（小さいほど良い）
        pts, ok = score_metric(
            stock.pbr, t.pbr_max, t.pbr_good, 10.0, higher_is_better=False
        )
        points += pts
        if not ok:
            disqualifiers.append(
                f"PBR={stock.pbr:.2f}倍" if stock.pbr is not None else "PBR=N/A"
            )

        # 営業利益率
        pts, ok = score_metric(
            stock.op_margin, t.op_margin_min, t.op_margin_good, 10.0
        )
        points += pts
        if not ok:
            disqualifiers.append(
                f"営業利益率={stock.op_margin:.1%}"
                if stock.op_margin is not None else "営業利益率=N/A"
            )

        # 流動比率
        pts, ok = score_metric(
            stock.current_ratio, t.current_ratio_min, t.current_ratio_good, 10.0
        )
        points += pts
        if not ok:
            disqualifiers.append(
                f"流動比率={stock.current_ratio:.0%}"
                if stock.current_ratio is not None else "流動比率=N/A"
            )

        # 安全域チェック（加点のみ、失格要件ではない）
        if (stock.margin_of_safety_pct is not None
                and stock.margin_of_safety_pct >= t.margin_of_safety):
            points += 10.0
            max_points += 10.0
            logger.debug(
                f"[Principle: 安全域] {stock.symbol}: "
                f"安全域 {stock.margin_of_safety_pct:.1%} ≥ 30% → ボーナス加点"
            )

        # 総合スコア計算
        stock.score = (points / max_points * 100) if max_points > 0 else 0.0
        stock.passes_minimum = len(disqualifiers) == 0

        if not stock.passes_minimum:
            stock.disqualification_reason = " / ".join(disqualifiers)

        return stock

    def run_screening(self, max_symbols: Optional[int] = None) -> list[dict]:
        """
        フルスクリーニングを実行し、基準を満たした銘柄のリストを返す。

        Args:
            max_symbols: 処理する銘柄数の上限（None=全件、テスト用に制限可能）

        Returns:
            list[dict]: StockScore の辞書リスト（スコア順）
        """
        logger.info("[Principle: 能力の輪] ▶ スクリーニング開始")

        # 上場銘柄リスト取得
        listed_df = self._fetch_listed_stocks()
        if listed_df.empty:
            logger.error("[Principle: 能力の輪] 上場銘柄リストの取得に失敗")
            return []

        # 能力の輪：基本要件フィルタ
        symbols = listed_df["Code"].tolist()
        if max_symbols:
            symbols = symbols[:max_symbols]

        logger.info(
            f"[Principle: 能力の輪] スクリーニング対象: {len(symbols)} 銘柄"
        )

        results: list[StockScore] = []
        disqualified_count = 0

        for i, symbol in enumerate(symbols):
            if i % 100 == 0 and i > 0:
                logger.info(
                    f"[Principle: 能力の輪] 進捗: {i}/{len(symbols)} 銘柄処理済み"
                )

            # 財務・株価データ取得
            fin_df = self._fetch_financial_statements(symbol)
            price_df = self._fetch_price_data(symbol)

            # 指標算出
            stock_score = self._compute_fundamentals(symbol, fin_df, price_df)

            # 名称・セクター付与
            row = listed_df[listed_df["Code"] == symbol]
            if not row.empty:
                stock_score.name = row.iloc[0].get("CompanyName", "")
                stock_score.sector = row.iloc[0].get("Sector17CodeName", "")

            # スコア評価
            stock_score = self._evaluate_score(stock_score)

            if stock_score.passes_minimum:
                results.append(stock_score)
                logger.info(
                    f"[Principle: 能力の輪] 合格: {symbol} {stock_score.name}"
                    f" / スコア: {stock_score.score:.1f}"
                    f" / ROE: {stock_score.roe:.1%}"
                    f" / PBR: {stock_score.pbr:.2f}"
                    f" / 安全域: {stock_score.margin_of_safety_pct:.1%}"
                    if stock_score.margin_of_safety_pct else
                    f"[Principle: 能力の輪] 合格: {symbol} {stock_score.name}"
                    f" / スコア: {stock_score.score:.1f}"
                )
            else:
                disqualified_count += 1

        # スコア順にソート
        results.sort(key=lambda x: x.score, reverse=True)

        logger.info(
            f"[Principle: 能力の輪] スクリーニング完了。"
            f" 合格: {len(results)} 銘柄 / 不合格: {disqualified_count} 銘柄"
        )

        if results:
            logger.info(
                f"[Principle: 能力の輪] トップ候補: "
                + ", ".join([f"{s.symbol}({s.score:.0f}点)" for s in results[:5]])
            )

        return [s.to_dict() for s in results]

    # -----------------------------------------------------------------------
    # モックデータ（テスト・シミュレーション用）
    # -----------------------------------------------------------------------
    def _mock_listed_stocks(self) -> pd.DataFrame:
        """テスト用モック上場銘柄リスト。"""
        data = [
            {"Code": "7203", "CompanyName": "トヨタ自動車", "Sector17CodeName": "輸送用機器"},
            {"Code": "6758", "CompanyName": "ソニーグループ", "Sector17CodeName": "電気機器"},
            {"Code": "8306", "CompanyName": "三菱UFJフィナンシャルG", "Sector17CodeName": "銀行業"},
            {"Code": "4502", "CompanyName": "武田薬品工業", "Sector17CodeName": "医薬品"},
            {"Code": "9984", "CompanyName": "ソフトバンクグループ", "Sector17CodeName": "情報通信"},
            {"Code": "6954", "CompanyName": "ファナック", "Sector17CodeName": "電気機器"},
            {"Code": "4063", "CompanyName": "信越化学工業", "Sector17CodeName": "化学"},
            {"Code": "8035", "CompanyName": "東京エレクトロン", "Sector17CodeName": "電気機器"},
        ]
        return pd.DataFrame(data)

    def _mock_financial_statements(self, symbol: str) -> pd.DataFrame:
        """テスト用モック財務データ。銘柄によって意図的に合否が異なるようにする。"""
        import random
        rng = random.Random(hash(symbol) % (2**32))

        records = []
        for i, disclosed_date in enumerate(["2024-05-10", "2023-05-12", "2022-05-11"]):
            eps_base = rng.uniform(50, 800)
            growth = 1.0 + rng.uniform(-0.05, 0.20) * (i + 1)
            eps = eps_base * growth

            net_sales = rng.uniform(100_000, 10_000_000) * 1_000_000
            op_income_ratio = rng.uniform(0.03, 0.25)
            equity_ratio = rng.uniform(0.20, 0.80)
            total_assets = net_sales * rng.uniform(0.5, 2.0)
            equity = total_assets * equity_ratio

            records.append({
                "DisclosedDate": disclosed_date,
                "NetSales": net_sales,
                "OperatingIncome": net_sales * op_income_ratio,
                "NetIncome": net_sales * op_income_ratio * 0.7,
                "TotalAssets": total_assets,
                "Equity": equity,
                "CurrentAssets": total_assets * rng.uniform(0.3, 0.6),
                "CurrentLiabilities": total_assets * rng.uniform(0.1, 0.3),
                "EarningsPerShare": eps,
                "BookValuePerShare": equity / (rng.uniform(100, 1000) * 1_000_000),
            })

        return pd.DataFrame(records)

    def _mock_price_data(self, symbol: str) -> pd.DataFrame:
        """テスト用モック株価データ。"""
        import random
        rng = random.Random(hash(symbol + "price") % (2**32))
        price = rng.uniform(500, 15000)
        dates = pd.date_range(end=date.today(), periods=30, freq="B")
        prices = [price * (1 + rng.uniform(-0.03, 0.03)) for _ in dates]
        return pd.DataFrame({"Date": dates, "Close": prices})


# ===========================================================================
# CLI / デバッグ実行
# ===========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    logger.info("[Principle: 能力の輪] scanner.py デバッグ実行（モックデータ使用）")
    scanner = BuffettScanner(use_mock=True)
    results = scanner.run_screening()

    print("\n" + "=" * 60)
    print("バフェット流スクリーニング結果（モックデータ）")
    print("=" * 60)
    for i, r in enumerate(results, 1):
        print(
            f"{i:2d}. {r['symbol']} {r['name']:20s}"
            f" | スコア: {r['score']:5.1f}"
            f" | ROE: {r['roe']:.1%}" if r['roe'] else
            f"{i:2d}. {r['symbol']} {r['name']:20s}"
            f" | スコア: {r['score']:5.1f}"
        )
    print(f"\n合格銘柄数: {len(results)}")
