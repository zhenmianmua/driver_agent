"""模型决策服务：依赖 `simkit.ports.SimulationApiPort`，由评测进程注入具体环境。"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from datetime import datetime
from typing import Any

from simkit.ports import SimulationApiPort
from agent.rule_engine import (
    RuleEngine,
    action_overlaps_restricted_hours,
    extract_constraints_hardcoded,
    get_day_of_month,
    get_hour_of_day,
    get_simulation_epoch,
    set_simulation_epoch,
    is_valid_china_coord,
    _minutes_until_restriction_end,
    _parse_daily_rest,
    _extract_city_blacklist,
    _GUANGDONG_CITIES,
    _NATIONAL_CITIES,
    _CN_DIGIT_MAP,
)

SIMULATION_TOTAL_MINUTES = 31 * 24 * 60  # 44640 分钟
COST_PER_KM_ESTIMATE = 1.5  # 成本估算（元/km），匹配 drivers.json 中实际 cost_per_km
TOKEN_LIMIT = 5_000_000  # 每司机 Token 上限


def _p50(values: list[float]) -> float:
    """返回列表的中位数。"""
    if not values:
        return 0.0
    s = sorted(values)
    return s[len(s) // 2]


def _p85(values: list[float]) -> float:
    """返回列表的 p85 分位数。"""
    if not values:
        return 0.0
    s = sorted(values)
    return s[int(len(s) * 0.85)]


class CargoStatsEstimator:
    """滚动估算货源数据的分布特征，用于动态归一化打分和自适应阈值。

    冷启动：首次 feed() 若样本量 >= 30，立即启用动态基准。
    后续每次 feed() 滚动更新，窗口大小 200 条。
    """

    def __init__(self, window_size: int = 200) -> None:
        self._window = window_size
        self.prices: list[float] = []
        self.pickup_kms: list[float] = []
        self.hourly_rates: list[float] = []
        self.net_profits: list[float] = []

    def feed(self, scored_items: list[dict[str, Any]]) -> None:
        """从已打分排序的货源列表中提取统计信息。"""
        for s in scored_items:
            cargo = s.get("cargo", {})
            self.prices.append(cargo.get("price", 0))
            self.pickup_kms.append(s.get("pickup_km", 0))
            self.hourly_rates.append(max(0, s.get("hourly_rate_yuan", 0) or 0))
            self.net_profits.append(s.get("net_profit_yuan", 0) or 0)
        for arr in [self.prices, self.pickup_kms, self.hourly_rates, self.net_profits]:
            if len(arr) > self._window:
                arr[:] = arr[-self._window:]

    def get_norm_baselines(self) -> dict[str, float]:
        """返回当前数据分布下的归一化基准值。

        冷启动（样本 < 30）：返回 D001/D002 校准的默认值。
        """
        if len(self.prices) < 30:
            return {"hourly_rate_p85": 50.0, "pickup_half_life": 20.0,
                    "profit_p85": 300.0}
        return {
            "hourly_rate_p85": _p85(self.hourly_rates) if self.hourly_rates else 50.0,
            "pickup_half_life": _p50(self.pickup_kms) if self.pickup_kms else 20.0,
            "profit_p85": _p85(self.net_profits) if self.net_profits else 300.0,
        }

    def price_p50(self) -> float:
        """返回滚动窗口中货源价格的中位数（用于自适应阈值）。"""
        return _p50(self.prices) if self.prices else 500.0


class TokenBudgetManager:
    """控制每司机 Token 消耗在限额以内，按仿真阶段分配预算。

    早期（前10天）分配 40%，中期（11-20天）累计 75%，后期全额。
    按健康度返回策略：full（完整 prompt）→ compact（精简）→ minimal（纯规则引擎）。
    """

    def __init__(self, max_tokens: int = TOKEN_LIMIT) -> None:
        self.max_tokens = max_tokens
        self._used: dict[str, int] = {}

    def record(self, driver_id: str, step_tokens: int) -> None:
        self._used[driver_id] = self._used.get(driver_id, 0) + max(0, step_tokens)

    def get_strategy(self, driver_id: str, sim_minutes: int) -> str:
        """返回 prompt 策略：full | compact | minimal。"""
        day = get_day_of_month(sim_minutes)
        used = self._used.get(driver_id, 0)

        if day <= 10:
            phase_budget = self.max_tokens * 0.4
        elif day <= 20:
            phase_budget = self.max_tokens * 0.75
        else:
            phase_budget = self.max_tokens

        if used > phase_budget:
            return "minimal"
        elif used > phase_budget * 0.7:
            return "compact"
        else:
            return "full"

    def cumulative(self, driver_id: str) -> int:
        return self._used.get(driver_id, 0)


class ModelDecisionService:
    """基于大模型的单步决策：规则引擎做硬约束 + LLM 做软决策。"""

    def __init__(self, api: SimulationApiPort,
                 simulation_duration_days: int = 31,
                 token_limit: int = TOKEN_LIMIT) -> None:
        self._api = api
        self._simulation_total_minutes = simulation_duration_days * 24 * 60
        self._rule_engine = RuleEngine(simulation_total_minutes=self._simulation_total_minutes)
        self._logger = logging.getLogger("agent.decision_service")
        self._cumulative_tokens = 0
        self._processed_steps: dict[str, set[int]] = {}
        self._completed_obligations: set[tuple[str, int, str]] = set()  # (driver_id, day, desc_prefix)
        self._obligation_progress: dict[tuple[str, int, str], int] = {}  # → furthest coord index reached
        self._pre_positioned: set[tuple[str, str]] = set()  # (driver_id, desc_prefix) — 已做过 pre-position
        self._pref_cache: dict[str, dict[str, Any]] = {}  # driver_id → {"fingerprint": tuple, "parsed": dict}
        self._last_cargo_map: dict[str, dict[str, Any]] = {}  # cargo_id → cargo info（用于城市日追踪）
        self._token_budget = TokenBudgetManager(max_tokens=token_limit)
        self._recent_cargo_counts: dict[str, list[int]] = {}
        self._cargo_stats = CargoStatsEstimator()

    def _get_parsed_prefs(self, driver_id: str) -> dict[str, Any] | None:
        """获取缓存的已解析偏好（兼容新旧缓存结构）。"""
        entry = self._pref_cache.get(driver_id)
        if entry is None:
            return None
        return entry.get("parsed") if isinstance(entry, dict) else entry

    # ------------------------------------------------------------------
    # 动态 k 值（§8.2）
    # ------------------------------------------------------------------

    def _get_dynamic_k(self, driver_id: str, sim_minutes: int) -> int:
        """根据 Token 预算健康度 + 当前区域货源密度动态调整 query_cargo k 值。

        - 预算充裕 + 货源稀疏 → k=300~600（扩大搜索）
        - 预算适中 → k=100~200
        - 预算紧张 → k=20~50（节省 scan cost）
        """
        strategy = self._token_budget.get_strategy(driver_id, sim_minutes)
        recent = self._recent_cargo_counts.get(driver_id, [])
        avg_cargo = sum(recent[-5:]) / max(len(recent[-5:]), 1) if recent else 100

        if strategy == "minimal":
            return 20
        elif strategy == "compact":
            return 50 if avg_cargo > 30 else 100
        else:  # full
            if avg_cargo < 20:
                return 600
            elif avg_cargo < 50:
                return 300
            else:
                return 100

    def decide(self, driver_id: str) -> dict[str, Any]:
        # 1. 查询历史与当前状态
        hist = self._api.query_decision_history(driver_id, 5)
        raw_records: list[dict[str, Any]] = list(hist.get("records") or [])
        recent_actions: list[dict[str, Any]] = []
        for record in raw_records:
            recent_actions.append({
                "step": record.get("step"),
                "action": record.get("action", {}).get("action"),
                "result": record.get("result", {}).get("detail"),
                "time_after": record.get("step_elapsed_minutes"),
            })

        status = self._api.get_driver_status(driver_id)
        lat = float(status["current_lat"])
        lng = float(status["current_lng"])
        prefs = status.get("preferences", [])
        sim_minutes = status.get("simulation_progress_minutes", 0)

        # 2. 偏好结构化解析：双通道（硬编码确定性锚点 + LLM语义补充）→ 动态缓存
        #    检测 preferences 列表是否变化（API 按 start_time/end_time 窗口过滤可见偏好），
        #    若出现新偏好或旧偏好消失则重新解析，确保约束始终与当前可见偏好一致。
        pref_fingerprint = tuple(sorted(
            p.get("content", "") if isinstance(p, dict) else str(p)
            for p in prefs
        ))
        cached_entry = self._pref_cache.get(driver_id)
        parsed_prefs: dict[str, Any] | None = (
            cached_entry["parsed"]
            if cached_entry and cached_entry.get("fingerprint") == pref_fingerprint
            else None
        )
        if parsed_prefs is None and prefs:
            hc_result = extract_constraints_hardcoded(prefs)
            llm_result = self._parse_preferences_with_llm(prefs, driver_id=driver_id)
            parsed_prefs = self._merge_constraint_results(hc_result, llm_result, prefs)
            self._logger.info(
                "Pref parsing merged%s: hc=%d llm=%d → merged=%d constraints",
                " (re-parsed due to pref change)" if cached_entry else "",
                len(hc_result.get("constraints", [])),
                len(llm_result.get("constraints", [])) if llm_result else 0,
                len(parsed_prefs.get("constraints", [])),
            )
            self._pref_cache[driver_id] = {
                "fingerprint": pref_fingerprint,
                "parsed": parsed_prefs,
            }

        # 3. 规则引擎：从历史记录更新状态追踪器
        self._update_tracker_from_history(driver_id, raw_records, sim_minutes)

        # 4. 规则引擎：硬约束检查（优先使用 LLM 结构化解析结果）
        rule_result = self._rule_engine.evaluate(
            driver_id, sim_minutes, prefs, recent_actions,
            parsed_prefs=parsed_prefs,
        )

        # 5. 强制动作（如夜间禁驶）→ 跳过 LLM 直接执行
        if rule_result["force_action"] is not None:
            self._logger.info(
                "Rule engine FORCE driver=%s action=%s params=%s warnings=%s",
                driver_id,
                rule_result["force_action"],
                rule_result["force_params"],
                rule_result["warnings"],
            )
            action = {
                "action": rule_result["force_action"],
                "params": rule_result["force_params"],
            }
            self._track_action(driver_id, action, sim_minutes, lat, lng)
            return action

        # 4.5 待办事项强制检查（如指定日期到达指定城市）→ 跳过 LLM
        obligation_action = self._check_obligation_force(
            driver_id, lat, lng, sim_minutes, prefs,
        )
        if obligation_action is not None:
            self._logger.info(
                "Obligation FORCE driver=%s action=%s params=%s",
                driver_id,
                obligation_action["action"],
                obligation_action.get("params"),
            )
            self._track_action(driver_id, obligation_action, sim_minutes, lat, lng)
            return obligation_action

        # 4.6 Token 预算策略检查（§8.1/8.5）
        token_strategy = self._token_budget.get_strategy(driver_id, sim_minutes)

        # 4.7 极省模式：Token 预算严重超支，跳过 cargo 查询和 LLM，纯规则引擎兜底
        if token_strategy == "minimal":
            self._logger.info(
                "Token budget MINIMAL mode: driver=%s day=%s cumulative=%s",
                driver_id, get_day_of_month(sim_minutes),
                self._token_budget.cumulative(driver_id),
            )
            night_restriction = rule_result.get("night_restriction")
            should_rest, rest_minutes = self._rule_engine.should_rest(
                sim_minutes, 0, rule_result["force_action"],
                night_restriction=night_restriction,
            )
            if should_rest:
                action = {"action": "wait", "params": {"duration_minutes": rest_minutes}}
                self._track_action(driver_id, action, sim_minutes, lat, lng)
                return action
            action = {"action": "wait", "params": {"duration_minutes": 60}}
            self._track_action(driver_id, action, sim_minutes, lat, lng)
            return action

        # 5. 查询货源（动态 k，§8.2）
        dynamic_k = self._get_dynamic_k(driver_id, sim_minutes)
        cargo_resp = self._api.query_cargo(driver_id=driver_id, latitude=lat, longitude=lng, k=dynamic_k)
        items = cargo_resp.get("items", [])
        # 追踪最近货源数量，供后续动态 k 调整
        recent = self._recent_cargo_counts.setdefault(driver_id, [])
        recent.append(len(items))
        if len(recent) > 10:
            recent.pop(0)

        self._logger.info(
            "decision input driver_id=%s day=%s hour=%s loc=(%.5f,%.5f) cargo_items=%s history=%s",
            driver_id,
            get_day_of_month(sim_minutes),
            get_hour_of_day(sim_minutes),
            lat,
            lng,
            len(items),
            len(recent_actions),
        )

        # 5.1 城市ban主动执法：若今天在ban窗口内且司机疑似在ban城市→强制休息
        city_ban_action = self._check_city_ban_enforcement(
            driver_id, items, sim_minutes, parsed_prefs,
        )
        if city_ban_action is not None:
            self._logger.info(
                "City ban enforcement: driver=%s day=%s action=%s",
                driver_id, get_day_of_month(sim_minutes), city_ban_action["action"],
            )
            self._track_action(driver_id, city_ban_action, sim_minutes, lat, lng)
            return city_ban_action

        # 5.5 过滤会在禁驶时段执行的货源（防止接单后运输过程跨入禁驶时段）
        night_restriction = rule_result.get("night_restriction")
        if night_restriction and items:
            items, filtered_ids = self._rule_engine.filter_cargo_by_restriction(
                sim_minutes, items, night_restriction
            )
            if filtered_ids:
                self._logger.info(
                    "Rule engine: filtered %s cargo (would violate restriction %s)",
                    len(filtered_ids), night_restriction,
                )
            if not items:
                # 所有货源都会跨入禁驶时段，强制休息到禁驶结束
                force_minutes = _minutes_until_restriction_end(
                    sim_minutes, night_restriction[0], night_restriction[1]
                )
                self._logger.info(
                    "Rule engine: all cargo filtered by restriction, force wait %s min", force_minutes
                )
                action = {"action": "wait", "params": {"duration_minutes": force_minutes}}
                self._track_action(driver_id, action, sim_minutes, lat, lng)
                return action

        # 5.55 偏好黑名单过滤（Step 7 第1层）：货物类型/城市/距离
        if items and prefs:
            items, pref_filtered = self._rule_engine.filter_cargo_by_preferences(
                items, prefs, sim_minutes, parsed_prefs=parsed_prefs,
            )
            if pref_filtered:
                self._logger.info(
                    "Pref filter: removed %s cargo reasons=%s",
                    len(pref_filtered),
                    [f["reason"] for f in pref_filtered[:5]],
                )
            if not items:
                self._logger.info("Pref filter: all cargo filtered, fallback to wait 60min")
                action = {"action": "wait", "params": {"duration_minutes": 60}}
                self._track_action(driver_id, action, sim_minutes, lat, lng)
                return action

        # 5.6 硬过滤：剔除不可行货源（自适应空驶上限 + 高利润例外，Step 4.1 + §8.4 + §9.4）
        truck_length = status.get("truck_length")
        adaptive_max_pickup = self._get_adaptive_max_pickup(items, dynamic_k)
        viable_items = self.filter_viable_cargo(
            items, sim_minutes, truck_length=truck_length,
            max_pickup_km=adaptive_max_pickup,
        )
        if viable_items:
            self._logger.info(
                "Viable cargo after hard filter: %s/%s", len(viable_items), len(items)
            )

        # 5.65 每日休息货源过滤：剔除接了就无法完成当日连续休息的货源
        viable_items = self._filter_cargo_by_daily_rest(
            driver_id, viable_items, sim_minutes, prefs
        )
        if len(viable_items) < len(items):
            self._logger.info(
                "Daily rest filter: %s -> %s cargo", len(items), len(viable_items)
            )
        if not viable_items:
            self._logger.info("Daily rest filter: all cargo would prevent rest, fallback to wait 60min")
            action = {"action": "wait", "params": {"duration_minutes": 60}}
            self._track_action(driver_id, action, sim_minutes, lat, lng)
            return action

        # 5.66 跨天风险检测：过滤运输中会跳过关键休息窗口的货源
        # 补充 _filter_cargo_by_daily_rest（只检查今天）和 filter_cargo_by_restriction
        # （30分钟余量不足）在跨天长途运输场景下的盲区
        viable_items = self._check_cross_day_risk(
            driver_id, viable_items, sim_minutes, night_restriction,
        )
        if not viable_items:
            # 尝试空驶换区：当前位置全是跨天长途单，换到货源密集区可能有短途单
            self._logger.info(
                "Cross-day filter: all cargo would skip rest window, trying reposition"
            )
            best_target = self.find_best_reposition_target(
                driver_id, lat, lng, items, prefs, sim_minutes,
                parsed_prefs=parsed_prefs,
            )
            if best_target and best_target.get("confidence", 0) >= 0.35:
                dist = best_target.get("dist_km", 0)
                if dist >= 10.0:
                    self._logger.info(
                        "Cross-day fallback: reposition to (%.5f,%.5f) conf=%.2f",
                        best_target["latitude"], best_target["longitude"],
                        best_target["confidence"],
                    )
                    action = {
                        "action": "reposition",
                        "params": {
                            "latitude": best_target["latitude"],
                            "longitude": best_target["longitude"],
                        },
                    }
                    self._track_action(driver_id, action, sim_minutes, lat, lng)
                    return action
            # 无合适空驶目标 → 只能等待/休息
            self._logger.info(
                "Cross-day filter: no viable reposition target, fallback to wait 60min"
            )
            action = {"action": "wait", "params": {"duration_minutes": 60}}
            self._track_action(driver_id, action, sim_minutes, lat, lng)
            return action

        # 5.7 综合打分排序，根据 Token 预算策略调整候选数量 (Step 4.2 + §8.1)
        strategy_top_n = 10 if token_strategy == "compact" else 15
        scored_items = self.score_and_rank_cargo(
            viable_items, lat, lng, sim_minutes, prefs, top_n=strategy_top_n,
            driver_id=driver_id,
        )
        if scored_items:
            self._logger.info(
                "Scored cargo top %s: scores=%s",
                len(scored_items),
                [s["score"] for s in scored_items[:5]],
            )

        # 6. 规则引擎：启发式休息判断（§9.6：传入 scored_items 用于质量感知）
        should_rest, rest_minutes = self._rule_engine.should_rest(
            sim_minutes, len(viable_items), rule_result["force_action"],
            night_restriction=night_restriction,
            scored_items=scored_items,
        )
        if should_rest:
            self._logger.info("Rule engine: heuristic rest %s min", rest_minutes)
            action = {"action": "wait", "params": {"duration_minutes": rest_minutes}}
            self._track_action(driver_id, action, sim_minutes, lat, lng)
            return action

        # 6.5 智能空驶目标选择 (Step 6)：与 should_reposition 互补
        #     find_best_reposition_target 提供"去哪"，should_reposition 决定"去不去"
        best_target = None
        if items and not rule_result["force_action"]:
            best_target = self.find_best_reposition_target(
                driver_id, lat, lng, items, prefs, sim_minutes, parsed_prefs=parsed_prefs,
            )
            if best_target:
                self._logger.info(
                    "Smart reposition target: (%.5f,%.5f) conf=%.2f gain=%s dist=%s cargo=%s",
                    best_target["latitude"], best_target["longitude"],
                    best_target["confidence"], best_target["expected_gain_yuan"],
                    best_target["dist_km"], best_target["cargo_count"],
                )

        # 7. 规则引擎：启发式空驶判断（§9.6：传入 scored_items 用于质量感知）
        should_repo, repo_params = self._rule_engine.should_reposition(
            sim_minutes, viable_items, rule_result["force_action"],
            rule_result["night_restriction"],
            target_override=best_target,
            recent_actions=recent_actions,
            current_lat=lat,
            current_lng=lng,
            scored_items=scored_items,
        )
        if should_repo and repo_params:
            self._logger.info("Rule engine: heuristic reposition to %s", repo_params)
            action = {"action": "reposition", "params": repo_params}
            self._track_action(driver_id, action, sim_minutes, lat, lng)
            return action

        # 7.5 无可行货源时的兜底：如果在白天且无货可接，考虑空驶或等待
        if not viable_items:
            self._logger.info("No viable cargo, fallback to wait 120min")
            action = {"action": "wait", "params": {"duration_minutes": 120}}
            self._track_action(driver_id, action, sim_minutes, lat, lng)
            return action

        # 8. 构建 prompt（含规则引擎上下文 + 精选货源 + 空驶建议），交给 LLM 决策
        prompt = self._build_prompt(
            driver_id=driver_id, status=status, scored_items=scored_items,
            recent_actions=recent_actions, rule_context=rule_result,
            reposition_suggestion=best_target,
        )
        action = self._call_model_with_retry(prompt, driver_id=driver_id)

        # 后置检查：若 LLM 选择了被禁止的动作，降级为 wait
        forbidden = rule_result.get("forbidden_actions", [])
        if forbidden and action["action"] in forbidden:
            self._logger.warning(
                "LLM chose forbidden action %s, fallback to wait 60min", action["action"]
            )
            action = {"action": "wait", "params": {"duration_minutes": 60}}

        # 后置检查：若 LLM 的 take_order cargo_id 不在候选列表中（幻觉），降级为 wait
        if action["action"] == "take_order":
            llm_cargo_id = str(action.get("params", {}).get("cargo_id", ""))
            valid_ids = {
                str(c.get("cargo", {}).get("cargo_id", ""))
                for c in scored_items
            }
            if llm_cargo_id and llm_cargo_id not in valid_ids:
                self._logger.warning(
                    "LLM hallucinated cargo_id=%s not in %d candidates, fallback to wait 60min",
                    llm_cargo_id, len(scored_items),
                )
                action = {"action": "wait", "params": {"duration_minutes": 60}}

        self._logger.info(
            "decision output driver_id=%s action=%s params=%s",
            driver_id,
            action.get("action"),
            action.get("params"),
        )
        self._track_action(driver_id, action, sim_minutes, lat, lng)
        return action

    # ------------------------------------------------------------------
    # 规则引擎辅助
    # ------------------------------------------------------------------

    def _update_tracker_from_history(
        self,
        driver_id: str,
        raw_records: list[dict[str, Any]],
        current_sim_minutes: int,
    ) -> None:
        """从决策历史中提取已完成的动作，更新 DriverStateTracker。"""
        if driver_id not in self._processed_steps:
            self._processed_steps[driver_id] = set()

        processed = self._processed_steps[driver_id]
        tracker = self._rule_engine.tracker

        for i, record in enumerate(raw_records):
            step_no = record.get("step")
            if step_no is not None and step_no in processed:
                continue

            action_type = record.get("action", {}).get("action", "")
            result = record.get("result", {})
            sim_after = result.get("simulation_progress_minutes", 0)

            # 推算动作前的仿真分钟：用上一条记录的 sim_after，或默认为 0
            if i > 0:
                prev_result = raw_records[i - 1].get("result", {})
                sim_before = prev_result.get("simulation_progress_minutes", 0)
            else:
                # 第一条记录，用 after - elapsed 近似
                elapsed = record.get("step_elapsed_minutes", 0)
                sim_before = max(0, sim_after - elapsed)

            pos_after = record.get("position_after", {})
            end_lat = float(pos_after.get("lat", 0)) if pos_after else None
            end_lng = float(pos_after.get("lng", 0)) if pos_after else None

            tracker.record_action(
                driver_id, action_type, sim_before, sim_after,
                end_lat, end_lng,
            )

            if step_no is not None:
                processed.add(step_no)

    def _track_action(
        self,
        driver_id: str,
        action: dict[str, Any],
        sim_minutes: int,
        current_lat: float = 0.0,
        current_lng: float = 0.0,
    ) -> None:
        """预估记录即将执行的动作（用于追踪器在下一步前的状态近似）。

        对每种动作类型估算 sim_minutes_after，使 tracker 能反映当日工作状态、
        接单数、休息情况等，供下次 state_summary 使用。
        """
        action_type = action.get("action", "")
        params = action.get("params", {})

        if action_type == "wait":
            duration = params.get("duration_minutes", 0)
            self._rule_engine.tracker.record_action(
                driver_id, action_type, sim_minutes,
                sim_minutes + duration,
            )
        elif action_type == "reposition":
            target_lat = float(params.get("latitude", 0))
            target_lng = float(params.get("longitude", 0))
            dist_km = self._haversine_km(current_lat, current_lng, target_lat, target_lng)
            duration = max(1, int((dist_km / 60.0) * 60 + 0.999)) if dist_km > 0.001 else 1
            self._rule_engine.tracker.record_action(
                driver_id, action_type, sim_minutes,
                sim_minutes + duration,
                end_lat=target_lat,
                end_lng=target_lng,
            )
        elif action_type == "take_order":
            self._rule_engine.tracker.record_action(
                driver_id, action_type, sim_minutes,
                sim_minutes + 60,  # 保守估计，实际由 cargo 运输时间决定
            )
            # 城市日追踪：为 city_target_days 约束记录当天触及的城市
            cargo_id = str(params.get("cargo_id", ""))
            cargo_info = self._last_cargo_map.get(cargo_id, {})
            day = get_day_of_month(sim_minutes)
            for city in (cargo_info.get("start", {}).get("city", ""),
                         cargo_info.get("end", {}).get("city", "")):
                if city:
                    self._rule_engine.tracker.touch_city(driver_id, day, city)

    # ------------------------------------------------------------------
    # 状态摘要 (Step 5)
    # ------------------------------------------------------------------

    def _build_state_summary(
        self,
        driver_id: str,
        status: dict[str, Any],
        recent_actions: list[dict[str, Any]],
        sim_minutes: int,
        preferences: list[dict[str, Any]],
        parsed_prefs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构建决策上下文摘要，综合 tracker 状态 + 最近动作 + 偏好约束。

        替代原始历史记录列表，为 LLM 提供结构化的"我在哪、做了什么、状态如何"全景。
        """
        day = get_day_of_month(sim_minutes)
        hour = get_hour_of_day(sim_minutes)
        tracker = self._rule_engine.tracker

        # --- 当日统计（来自 tracker） ---
        today_stats = tracker.get_today_stats(driver_id, day)

        # --- 合规快照 ---
        compliance = tracker.get_compliance_snapshot(driver_id, day)

        # --- 最近决策摘要 ---
        recent_decisions: list[dict[str, Any]] = []
        for a in (recent_actions or [])[-3:]:
            recent_decisions.append({
                "action": a.get("action"),
                "result": a.get("result"),
            })

        # --- 月度进度 ---
        total_days = self._simulation_total_minutes // (24 * 60)
        monthly_progress = {
            "completed_orders": status.get("completed_order_count", 0),
            "days_elapsed": day - 1,
            "days_remaining": total_days - day + 1,
            "progress_pct": round((day - 1) / total_days * 100, 1),
        }

        # --- 待办事项：从偏好文本中提取特定日期+地点约束 ---
        pending_obligations = self._extract_pending_obligations(
            preferences, day, parsed_prefs=parsed_prefs,
        )
        # 过滤已完成 obligation，避免 LLM 看到已处理事项后幻觉出假 cargo_id
        pending_obligations = [
            o for o in pending_obligations
            if (driver_id, day, o.get("description", "")[:30]) not in self._completed_obligations
        ]

        # --- 城市目标日进度：city_target_days 约束的进展 ---
        city_target_progress: list[dict[str, Any]] = []
        if parsed_prefs and isinstance(parsed_prefs.get("constraints"), list):
            for c in parsed_prefs["constraints"]:
                if c.get("type") == "city_target_days":
                    city = c.get("city", "")
                    min_days = c.get("min_days", 0)
                    if city and min_days > 0:
                        achieved = tracker.get_city_days(driver_id, city)
                        city_target_progress.append({
                            "city": city,
                            "min_days": min_days,
                            "achieved_days": achieved,
                            "remaining": max(0, min_days - achieved),
                        })

        summary = {
            "time": {
                "day": day,
                "hour": hour,
                "sim_minutes": sim_minutes,
            },
            "position": {
                "lat": status.get("current_lat"),
                "lng": status.get("current_lng"),
            },
            "today_stats": today_stats,
            "compliance": compliance,
            "monthly_progress": monthly_progress,
            "recent_decisions": recent_decisions,
        }

        if pending_obligations:
            summary["pending_obligations"] = pending_obligations
        if city_target_progress:
            summary["city_target_progress"] = city_target_progress

        # --- 即将生效的城市ban：提醒LLM提前离开 ---
        upcoming_bans: list[dict[str, Any]] = []
        if parsed_prefs and isinstance(parsed_prefs.get("constraints"), list):
            for c in parsed_prefs["constraints"]:
                if c.get("type") != "city_ban":
                    continue
                ds = c.get("date_start")
                if ds is None:
                    continue
                days_until = ds - day
                if 0 <= days_until <= 2:
                    cities = c.get("cities", [])
                    upcoming_bans.append({
                        "cities": cities,
                        "date_start": ds,
                        "date_end": c.get("date_end", ds),
                        "days_until": days_until,
                        "warning": (
                            f"{'今天' if days_until == 0 else '明天' if days_until == 1 else '后天'}"
                            f"起禁止进入{cities}，"
                            f"{'请勿接单/空驶涉及这些城市！' if days_until == 0 else '请提前撤离！'}"
                        ),
                    })
        if upcoming_bans:
            summary["upcoming_city_bans"] = upcoming_bans

        return summary

    def _extract_pending_obligations(
        self,
        preferences: list[dict[str, Any]], current_day: int,
        parsed_prefs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """从偏好文本中提取特定日期+地点约束，作为待办提醒注入 prompt。

        优先使用 LLM 结构化解析的 pending_obligation 条目，
        否则回退到硬编码文本解析。坐标优先用 LLM 提取的 coords，缺失时正则补充。
        """
        obligations: list[dict[str, Any]] = []

        # 泛化城市提取（不限省份）：
        # 第1层用 "XX市/县/区" 正则覆盖全国任意有后缀地名
        # 第2层用 rule_engine 预定义城市列表兜底无后缀地名（如"增城"）
        _CITY_RE_GENERIC = re.compile(r'(\S{1,4}(?:市|县|区))')

        def _extract_cities_generic(text: str) -> list[tuple[str, int]]:
            results: list[tuple[str, int]] = []
            seen: set[str] = set()
            for m in _CITY_RE_GENERIC.finditer(text):
                name = m.group(1)
                if name not in seen:
                    seen.add(name)
                    results.append((name, m.start()))
            for city in _GUANGDONG_CITIES + _NATIONAL_CITIES:
                if city in seen:
                    continue
                pos = 0
                while True:
                    idx = text.find(city, pos)
                    if idx == -1:
                        break
                    if city not in seen:
                        seen.add(city)
                        results.append((city, idx))
                    pos = idx + 1
            results.sort(key=lambda x: x[1])
            return results

        # —— 优先使用 LLM 结构化解析 ——
        if parsed_prefs and isinstance(parsed_prefs.get("constraints"), list):
            # 先从所有偏好文本中构建城市→坐标映射（正则可靠）
            city_coord_map: dict[str, tuple[float, float]] = {}
            for pref in preferences:
                content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
                coord_matches: list[tuple[float, float, int]] = []
                for m in re.finditer(
                    r'[（(]\s*(\d+\.?\d*)\s*[,，]\s*(\d+\.?\d*)\s*[）)]', content,
                ):
                    lat = float(m.group(1))
                    lng = float(m.group(2))
                    if is_valid_china_coord(lat, lng):
                        coord_matches.append((lat, lng, m.start()))
                if not coord_matches:
                    continue
                city_matches = _extract_cities_generic(content)
                for lat, lng, cpos in coord_matches:
                    best_city = None
                    best_dist = 99999
                    for city_kw, city_pos in city_matches:
                        if city_pos < cpos and (cpos - city_pos) < best_dist:
                            best_dist = cpos - city_pos
                            best_city = city_kw
                    if best_city and best_dist < 100:
                        city_coord_map[best_city] = (lat, lng)

            for c in parsed_prefs["constraints"]:
                if c.get("type") != "pending_obligation":
                    continue
                target_day = c.get("day")
                if target_day is None or target_day < current_day:
                    continue

                cities = c.get("cities", [])
                raw_coords = c.get("coords", [])
                # 校验 LLM 返回的坐标格式：应为 [(lat, lng), ...]
                coords: list[tuple[float, float]] = []
                if isinstance(raw_coords, list):
                    for entry in raw_coords:
                        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                            try:
                                lat, lng = float(entry[0]), float(entry[1])
                                if is_valid_china_coord(lat, lng):
                                    coords.append((lat, lng))
                            except (ValueError, TypeError):
                                pass
                # 若 LLM 未提取有效坐标，用正则从文本中补充
                if not coords:
                    coords = [city_coord_map.get(city) for city in cities if city in city_coord_map]
                    coords = [cc for cc in coords if cc is not None]

                obl = {
                    "day": target_day,
                    "cities": cities,
                    "description": f"{target_day}号{'→'.join(cities)}" if cities else str(c),
                    "days_until_deadline": target_day - current_day,
                }
                if coords:
                    obl["coords"] = list(coords)
                if c.get("duration_minutes"):
                    obl["duration_minutes"] = c["duration_minutes"]
                if c.get("deadline_hour"):
                    obl["deadline_hour"] = c["deadline_hour"]
                if c.get("end_hour"):
                    obl["end_hour"] = c["end_hour"]
                obligations.append(obl)

            # 若 LLM 已提取到 obligation 则返回；否则继续走硬编码回退（防止 LLM 遗漏）
            if obligations:
                return obligations
        # 中文数字→阿拉伯数字映射
        cn_day_map = {
            "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
            "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
            "十一": 11, "十二": 12, "十三": 13, "十四": 14, "十五": 15,
            "十六": 16, "十七": 17, "十八": 18, "十九": 19, "二十": 20,
            "二十一": 21, "二十二": 22, "二十三": 23, "二十四": 24,
            "二十五": 25, "二十六": 26, "二十七": 27, "二十八": 28,
            "二十九": 29, "三十": 30, "三十一": 31,
        }

        # 从所有偏好文本中构建 城市名→(lat, lng) 映射
        # 策略：分别找城市名和坐标对，按文本位置就近配对
        city_coord_map: dict[str, tuple[float, float]] = {}
        for pref in preferences:
            content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
            # 找到文本中所有坐标对及其位置
            coord_matches: list[tuple[float, float, int]] = []
            for m in re.finditer(
                r'[（(]\s*(\d+\.?\d*)\s*[,，]\s*(\d+\.?\d*)\s*[）)]', content,
            ):
                lat = float(m.group(1))
                lng = float(m.group(2))
                if is_valid_china_coord(lat, lng):
                    coord_matches.append((lat, lng, m.start()))
            if not coord_matches:
                continue
            # 找到文本中所有城市名及其位置（泛化提取）
            city_matches = _extract_cities_generic(content)
            # 配对：每个坐标找前面最近的城市名
            for lat, lng, cpos in coord_matches:
                best_city = None
                best_dist = 99999
                for city_kw, city_pos in city_matches:
                    if city_pos < cpos and (cpos - city_pos) < best_dist:
                        best_dist = cpos - city_pos
                        best_city = city_kw
                if best_city and best_dist < 100:  # 100字符内视为关联
                    city_coord_map[best_city] = (lat, lng)

        for pref in preferences:
            content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
            # 提取日期（泛化：不限月份，"X月Y号/日"）
            target_day = None
            for cn, num in sorted(cn_day_map.items(), key=lambda x: -len(x[0])):
                if f"{cn}号" in content or f"{cn}日" in content:
                    target_day = num
                    break
            if target_day is None:
                m = re.search(r"(\d{1,2})\s*[号日]", content)
                if m:
                    target_day = int(m.group(1))

            if target_day is None or target_day < current_day:
                continue

            # 提取地点（泛化：不限省份）
            city_matches = _extract_cities_generic(content)
            if not city_matches:
                continue
            cities = [c for c, _ in city_matches]

            # 提取坐标（按文本中出现顺序排列，保证叙事顺序如"先去A再去B"）
            # 先收集：直接括号坐标 + 城市名映射坐标，均标注文本位置用于排序
            coord_entries: list[tuple[float, float, int]] = []  # (lat, lng, text_pos)
            for m in re.finditer(
                r'[（(]\s*(\d+\.?\d*)\s*[,，]\s*(\d+\.?\d*)\s*[）)]',
                content,
            ):
                lat = float(m.group(1))
                lng = float(m.group(2))
                if is_valid_china_coord(lat, lng):
                    coord_entries.append((lat, lng, m.start()))
            for city in cities:
                if city in city_coord_map:
                    c = city_coord_map[city]
                    # 用城市名在文本中的位置排序
                    city_pos = content.find(city)
                    if city_pos >= 0:
                        coord_entries.append((c[0], c[1], city_pos))
            # 按文本位置排序 → 坐标顺序 = 叙事顺序
            coord_entries.sort(key=lambda x: x[2])
            coords: list[tuple[float, float]] = []
            seen: set[tuple[float, float]] = set()
            for lat, lng, _ in coord_entries:
                key = (round(lat, 4), round(lng, 4))
                if key not in seen:
                    seen.add(key)
                    coords.append((lat, lng))

            # 提取停留时长：优先 "X小时"，其次 "X分钟"
            duration_minutes: int | None = None
            m = re.search(r'(\d+)\s*小时', content)
            if m:
                duration_minutes = int(m.group(1)) * 60
            else:
                m = re.search(r'(\d+)\s*分钟', content)
                if m:
                    duration_minutes = int(m.group(1))
            # 中文数字
            cn_dur = {"两": 2, "三": 3, "四": 4, "五": 5}
            for cn, num in cn_dur.items():
                if f"{cn}小时" in content:
                    duration_minutes = num * 60
                    break

            # 提取截止时间（"X点前"、"中午十二点前"、"正午"、"晌午"等）
            deadline_hour: int | None = None
            # 中文数字+点前
            cn_sorted_deadline = sorted(_CN_DIGIT_MAP.items(), key=lambda x: -len(x[0]))
            for cn, num in cn_sorted_deadline:
                if re.search(rf"{cn}\s*点(?:前|之前|以前|以前要)", content) and 6 <= num <= 23:
                    deadline_hour = num
                    break
            if deadline_hour is None:
                m = re.search(r'(\d{1,2})\s*点(?:前|之前|以前)', content)
                if m:
                    val = int(m.group(1))
                    if 6 <= val <= 23:
                        deadline_hour = val
            if deadline_hour is None:
                if any(kw in content for kw in ["中午", "正午", "晌午"]):
                    deadline_hour = 12
                elif "上午" in content and re.search(r'点(?:前|之前)', content):
                    deadline_hour = 12
                elif "傍晚" in content and re.search(r'点(?:前|之前)', content):
                    deadline_hour = 18

            # 提取结束时间（"到下午X点"、"到X点"、"持续到X点"）
            end_hour: int | None = None
            m = re.search(r'(?:到|持续到|一直到|待到)?\s*(?:下午|上午|傍晚|晚上)?\s*(\d{1,2})\s*点', content)
            if m:
                end_hour = int(m.group(1))
                # 下午/晚上/傍晚转换
                for kw, offset_h in [("下午", 12), ("晚上", 12), ("傍晚", 12)]:
                    if kw in content and end_hour < 12:
                        if end_hour != 12:  # 12点本身就是中午
                            end_hour += offset_h
                            break

            obl = {
                "day": target_day,
                "cities": cities,
                "description": content,
                "days_until_deadline": target_day - current_day,
            }
            if coords:
                obl["coords"] = coords
            if duration_minutes:
                obl["duration_minutes"] = duration_minutes
            if deadline_hour is not None:
                obl["deadline_hour"] = deadline_hour
            if end_hour is not None:
                obl["end_hour"] = end_hour

            obligations.append(obl)

        return obligations

    def _check_obligation_force(
        self,
        driver_id: str,
        current_lat: float,
        current_lng: float,
        sim_minutes: int,
        preferences: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """检查待办事项是否需要程序化强制动作。

        两层优先级：
        1. 当天到期 → 执行序列动作（repos 城市链 → wait），最高优先
        2. 1-2天后到期 + 距离远 → 提前 pre-position，避免当天来不及

        泛化设计：从偏好文本提取日期+坐标+时长，不针对特定 driver/措辞。
        完成追踪：一旦执行过最终等待，本轮不再重复触发。
        """
        current_day = get_day_of_month(sim_minutes)
        current_hour = get_hour_of_day(sim_minutes)
        parsed_prefs = self._get_parsed_prefs(driver_id)
        obligations = self._extract_pending_obligations(
            preferences, current_day, parsed_prefs=parsed_prefs,
        )

        if not obligations:
            return None

        # —— 第1层：当天到期的 obligation ——
        due_today = [o for o in obligations if o.get("days_until_deadline", 999) == 0]
        for obl in due_today:
            coords = obl.get("coords", [])
            if not coords:
                continue

            desc_key = obl.get("description", "")[:30]
            complete_key = (driver_id, current_day, desc_key)

            if complete_key in self._completed_obligations:
                continue

            end_hour = obl.get("end_hour")
            if end_hour is not None and current_hour >= end_hour:
                self._completed_obligations.add(complete_key)
                continue

            return self._execute_obligation_step(
                driver_id, current_day, desc_key, coords,
                obl.get("duration_minutes", 120), end_hour,
                sim_minutes, current_lat, current_lng, current_hour,
            )

        # —— 第2层：1-2天后到期 → 提前 pre-position（每个 obligation 只做一次）——
        if 6 <= current_hour <= 22:
            upcoming = [o for o in obligations if o.get("days_until_deadline", 999) in (1, 2)]
            for obl in upcoming:
                coords = obl.get("coords", [])
                if not coords:
                    continue
                desc_key = obl.get("description", "")[:30]
                pre_key = (driver_id, desc_key)
                if pre_key in self._pre_positioned:
                    continue  # 已经 pre-position 过，不再重复
                target_lat, target_lng = coords[0]
                dist = self._haversine_km(current_lat, current_lng, target_lat, target_lng)
                if dist > 50.0:
                    self._pre_positioned.add(pre_key)
                    self._logger.info(
                        "Obligation pre-position: driver=%s day=%s ahead=%sd dist=%.0f repos to first city desc=%s",
                        driver_id, current_day,
                        obl.get("days_until_deadline"), dist, desc_key,
                    )
                    return {
                        "action": "reposition",
                        "params": {"latitude": target_lat, "longitude": target_lng},
                    }

        return None

    def _execute_obligation_step(
        self,
        driver_id: str,
        current_day: int,
        desc_key: str,
        coords: list[tuple[float, float]],
        duration_minutes: int,
        end_hour: int | None,
        sim_minutes: int,
        current_lat: float,
        current_lng: float,
        current_hour: int,
    ) -> dict[str, Any]:
        """执行 obligation 的一个步骤：顺序移动到下一个城市，或在终点停留。"""
        prog_key = (driver_id, current_day, desc_key)
        progress = self._obligation_progress.get(prog_key, 0)

        # 从上次进度开始，找第一个尚未到达的城市
        next_target_idx = -1
        for i in range(progress, len(coords)):
            clat, clng = coords[i]
            d = self._haversine_km(current_lat, current_lng, clat, clng)
            if d >= 8.0:
                next_target_idx = i
                break
            if i >= progress:
                self._obligation_progress[prog_key] = i + 1

        if next_target_idx >= 0:
            target_lat, target_lng = coords[next_target_idx]
            self._logger.info(
                "Obligation force: driver=%s day=%s repos step %s/%s dist=%.1f desc=%s",
                driver_id, current_day, next_target_idx + 1, len(coords),
                self._haversine_km(current_lat, current_lng, target_lat, target_lng),
                desc_key,
            )
            return {
                "action": "reposition",
                "params": {"latitude": target_lat, "longitude": target_lng},
            }

        # 已在最终目标城市 → force wait
        duration = duration_minutes
        if end_hour is not None:
            current_minute = sim_minutes % 60
            minutes_to_end = (end_hour - current_hour) * 60 - current_minute
            if minutes_to_end > 0:
                duration = min(duration, minutes_to_end)

        complete_key = (driver_id, current_day, desc_key)
        self._completed_obligations.add(complete_key)
        self._logger.info(
            "Obligation force: driver=%s day=%s wait %s min at target desc=%s",
            driver_id, current_day, max(60, duration), desc_key,
        )
        return {
            "action": "wait",
            "params": {"duration_minutes": max(60, duration)},
        }

    # ------------------------------------------------------------------
    # 城市ban当天执法 + 状态摘要提前预警
    # ------------------------------------------------------------------

    def _check_city_ban_enforcement(
        self,
        driver_id: str,
        items: list[dict[str, Any]],
        sim_minutes: int,
        parsed_prefs: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """城市ban当天执法：若在ban窗口内且司机在ban城内，强制休息。

        判断标准：超过50%的附近货源涉及ban城市 → 司机大概率在ban城内。
        ban城内任何动作（接单、空驶）都会被calc_monthly_income判违规，
        唯一安全动作是wait。
        """
        if not items or not parsed_prefs:
            return None
        if not isinstance(parsed_prefs.get("constraints"), list):
            return None

        current_day = get_day_of_month(sim_minutes)

        for c in parsed_prefs["constraints"]:
            if c.get("type") != "city_ban":
                continue
            date_start = c.get("date_start")
            date_end = c.get("date_end")
            if date_start is None:
                continue
            if date_end is None:
                date_end = date_start
            if not (date_start <= current_day <= date_end):
                continue

            ban_cities = c.get("cities", [])
            if not ban_cities:
                continue

            ban_touch = 0
            for item in items:
                cargo = item.get("cargo", {})
                sc = cargo.get("start", {}).get("city", "")
                ec = cargo.get("end", {}).get("city", "")
                if any(bc in sc or bc in ec for bc in ban_cities):
                    ban_touch += 1

            if len(items) >= 5 and ban_touch / len(items) >= 0.5:
                # 司机大概率在ban城内 → 全天禁止接单/空驶，只能wait
                hour = get_hour_of_day(sim_minutes)
                if hour >= 20 or hour <= 3:
                    minutes_to_midnight = (24 - hour) * 60 - (sim_minutes % 60)
                    wait_dur = minutes_to_midnight + 24 * 60  # 休息到后天
                else:
                    wait_dur = 60  # 白天小憩，等后续step再判断
                self._logger.info(
                    "City ban active: driver=%s day=%s banned=%s "
                    "cargo_in_ban=%s/%s → force wait %smin",
                    driver_id, current_day, ban_cities,
                    ban_touch, len(items), wait_dur,
                )
                return {"action": "wait", "params": {"duration_minutes": wait_dur}}

        return None

    # ------------------------------------------------------------------
    # 空驶目标智能选择 (Step 6)
    # ------------------------------------------------------------------

    def find_best_reposition_target(
        self,
        driver_id: str,
        current_lat: float,
        current_lng: float,
        all_cargo_items: list[dict[str, Any]],
        preferences: list[dict[str, Any]],
        sim_minutes: int,
        cluster_radius_km: float = 30.0,
        parsed_prefs: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """寻找最佳空驶目标：聚类货源热点 → 综合评分 → 偏好过滤 → 成本收益分析。

        策略：
        1. 将货物按装货地坐标用贪心聚类（默认30km半径）
        2. 每个热点从货源数量、平均价格、空驶成本、偏好合规四个维度打分
        3. 对比"空驶过去"vs"留在原地"的预期收益
        4. 考虑待办事项（临近截止日期的地点约束）对目标加权
        5. 返回最优目标及置信度，供 rule_engine 和 LLM 参考

        Returns:
            {
                "latitude": float, "longitude": float,
                "confidence": float,         # 0-1，空驶到此优于留在原地的置信度
                "expected_gain_yuan": float, # 相比留在原地的预期净收益增量
                "cargo_count": int,          # 热点内货源数量
                "dist_km": float,            # 空驶距离
                "avg_price_yuan": float,     # 热点内货源均价
                "hotspots": [...]            # 所有识别出的热点（供 LLM 上下文）
            }
            若留在原地更优则返回 None。
        """
        if len(all_cargo_items) < 5:
            return None

        # 1. 提取偏好中的禁入城市（优先读结构化数据）
        forbidden_cities: set[str] = set()
        if parsed_prefs and isinstance(parsed_prefs.get("constraints"), list):
            for c in parsed_prefs["constraints"]:
                if c.get("type") == "city_ban":
                    for city in c.get("cities", []):
                        forbidden_cities.add(city)
        if not forbidden_cities:
            for pref in preferences:
                content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
                forbidden_cities.update(_extract_city_blacklist(content))

        # 2. 待办事项：临近截止日期的地点约束
        current_day = get_day_of_month(sim_minutes)
        pending = self._extract_pending_obligations(preferences, current_day)
        obligation_boost_cities: dict[str, float] = {}  # city -> boost_weight
        for obl in pending:
            days_left = obl.get("days_until_deadline", 999)
            if days_left <= 3:
                # 越临近权重越高：3天→1.3, 2天→1.6, 1天→2.0, 0天(当天)→2.5
                urgency = max(1.0, 2.5 - days_left * 0.5)
                for city in obl.get("cities", []):
                    obligation_boost_cities[city] = max(
                        obligation_boost_cities.get(city, 1.0), urgency
                    )

        # 3. 贪心聚类：将货源按装货地坐标分组
        clusters = self._cluster_cargo_by_location(all_cargo_items, cluster_radius_km)

        if not clusters:
            return None

        # 4. 为每个热点打分
        hotspot_scores: list[dict[str, Any]] = []
        # 计算留在原地的基准收益（当前位置最优货源的预期利润）
        stay_best_profit = self._estimate_best_profit_at_location(
            current_lat, current_lng, all_cargo_items
        )

        for cluster in clusters:
            center_lat, center_lng = cluster["center"]
            items = cluster["items"]

            # 偏好检查：热点中心是否在禁入城市
            cluster_cities: set[str] = set()
            for item in items[:20]:  # 采样检查前20个
                city = item.get("cargo", {}).get("start", {}).get("city", "")
                if city:
                    cluster_cities.add(city)
            if forbidden_cities and any(
                fc in "".join(cluster_cities) for fc in forbidden_cities
            ):
                continue  # 跳过禁入区域的热点

            # 待办事项加权：热点城市匹配 pending obligations
            obligation_boost = 1.0
            for city, weight in obligation_boost_cities.items():
                if any(city in c for c in cluster_cities):
                    obligation_boost = max(obligation_boost, weight)
                    break

            # 计算空驶距离和成本
            dist_km = self._haversine_km(current_lat, current_lng, center_lat, center_lng)
            if dist_km < 1.0:
                continue  # 已在热点内，跳过

            reposition_cost = dist_km * COST_PER_KM_ESTIMATE

            # 热点货源质量评估
            prices = sorted(
                [item.get("cargo", {}).get("price", 0) for item in items],
                reverse=True,
            )
            cargo_count = len(items)
            avg_price = sum(prices) / max(cargo_count, 1)
            top5_avg = sum(prices[:5]) / min(5, cargo_count) if prices else 0

            # 预期热点收益 = top5货源均价 × 折扣因子（考虑不一定能接到最好的）
            # 折扣因子取值 0.7：假设司机有 70% 概率接到 top5 中的一单
            expected_revenue = top5_avg * 0.7
            expected_profit = expected_revenue - reposition_cost

            # 货源密度得分（0-1）：越多货源密度越高
            density_score = min(1.0, cargo_count / 20.0)

            # 综合热度得分
            hotspot_score = (
                density_score * 0.35
                + min(1.0, avg_price / 50000.0) * 0.30  # 均价归一化
                + min(1.0, top5_avg / 80000.0) * 0.25   # top5均价归一化
                - min(1.0, reposition_cost / 150.0) * 0.10  # 空驶成本惩罚
            ) * obligation_boost

            # 净收益 vs 留在原地
            gain_vs_stay = expected_profit - stay_best_profit

            hotspot_scores.append({
                "center_lat": center_lat,
                "center_lng": center_lng,
                "dist_km": round(dist_km, 1),
                "cargo_count": cargo_count,
                "avg_price_yuan": round(avg_price, 0),
                "top5_avg_price_yuan": round(top5_avg, 0),
                "reposition_cost_yuan": round(reposition_cost, 0),
                "expected_profit_yuan": round(expected_profit, 0),
                "gain_vs_stay_yuan": round(gain_vs_stay, 0),
                "hotspot_score": round(hotspot_score, 3),
                "obligation_boost": round(obligation_boost, 2),
                "cities": list(cluster_cities)[:5],
            })

        if not hotspot_scores:
            return None

        # 5. 按综合评分排序，选最优
        hotspot_scores.sort(key=lambda h: h["hotspot_score"], reverse=True)

        best = hotspot_scores[0]

        # 6. 计算置信度
        # 高置信度条件：净收益显著 > 留在原地 + 货源多 + 评分远超第二名
        confidence = 0.0
        if best["gain_vs_stay_yuan"] > 0:
            # 基础置信度：收益为正
            base_conf = min(0.8, best["gain_vs_stay_yuan"] / 500.0)
            # 货源密度加分
            density_bonus = min(0.15, best["cargo_count"] / 100.0)
            # 相比第二名的优势加分
            if len(hotspot_scores) >= 2:
                second = hotspot_scores[1]
                gap = best["hotspot_score"] - second["hotspot_score"]
                gap_bonus = min(0.05, gap * 0.5)
            else:
                gap_bonus = 0.05
            # 待办事项加分
            obligation_bonus = min(0.1, (best.get("obligation_boost", 1.0) - 1.0) * 0.5)
            confidence = min(1.0, base_conf + density_bonus + gap_bonus + obligation_bonus)

        if confidence < 0.35:
            return None  # 置信度过低，不值得空驶

        return {
            "latitude": round(best["center_lat"], 5),
            "longitude": round(best["center_lng"], 5),
            "confidence": round(confidence, 2),
            "expected_gain_yuan": best["gain_vs_stay_yuan"],
            "cargo_count": best["cargo_count"],
            "dist_km": best["dist_km"],
            "avg_price_yuan": best["avg_price_yuan"],
            "hotspots": hotspot_scores[:5],  # 前5个热点供 LLM 参考
        }

    @staticmethod
    def _cluster_cargo_by_location(
        cargo_items: list[dict[str, Any]],
        radius_km: float = 30.0,
    ) -> list[dict[str, Any]]:
        """贪心距离聚类：将货源按装货地坐标分组。

        每个货源分配到最近且距离 < radius_km 的已有聚类，否则新建聚类。
        聚类中心持续更新为成员坐标的质心。
        """
        clusters: list[dict[str, Any]] = []
        for item in cargo_items:
            start = item.get("cargo", {}).get("start", {})
            lat = float(start.get("lat", 0))
            lng = float(start.get("lng", 0))
            if lat == 0 and lng == 0:
                continue

            best_idx, best_dist = -1, float("inf")
            for i, c in enumerate(clusters):
                clat, clng = c["center"]
                # 用平面近似代替球面距离，聚类内部精度足够
                dlat = (lat - clat) * 111.32  # 1° lat ≈ 111.32 km
                dlng = (lng - clng) * 111.32 * math.cos(math.radians((lat + clat) * 0.5))
                d = math.sqrt(dlat * dlat + dlng * dlng)
                if d < radius_km and d < best_dist:
                    best_dist, best_idx = d, i

            if best_idx >= 0:
                c = clusters[best_idx]
                n = len(c["items"])
                c["center"] = (
                    (c["center"][0] * n + lat) / (n + 1),
                    (c["center"][1] * n + lng) / (n + 1),
                )
                c["items"].append(item)
            else:
                clusters.append({"center": (lat, lng), "items": [item]})

        # 只保留 >= 3 个货源的聚类（过滤噪音）
        return [c for c in clusters if len(c["items"]) >= 3]

    @staticmethod
    def _estimate_best_profit_at_location(
        lat: float,
        lng: float,
        cargo_items: list[dict[str, Any]],
    ) -> float:
        """估算在给定位置能获得的最高单票净利润（作为留在原地的基准）。"""
        best_profit = 0.0
        for item in cargo_items[:20]:  # 只看最近的20条
            cargo = item.get("cargo", {})
            price = cargo.get("price", 0)
            pickup_km = item.get("distance_km", 999)
            if pickup_km > 80:
                continue
            # 粗略估计运输距离：用 cost_time * 60 * 0.45（有效行驶因子）
            cost_time_minutes = cargo.get("cost_time_minutes", 0)
            haul_km_est = cost_time_minutes / 60.0 * 60.0 * 0.45
            cost = (pickup_km + haul_km_est) * COST_PER_KM_ESTIMATE
            profit = price - cost
            if profit > best_profit:
                best_profit = profit
        return best_profit

    # ------------------------------------------------------------------
    # 货源智能筛选与排序 (Step 4)
    # ------------------------------------------------------------------

    _epoch_detected: bool = False

    @staticmethod
    def _wall_time_to_simulation_minutes(text: str) -> int:
        """将墙钟时间字符串转为仿真分钟数（相对仿真起点）。

        首次调用时自动从 load_time 推断仿真起始时间：
        仿真起点 = 该日期的当月1日 00:00。此后再遇到同月日期直接使用已推断的 epoch。
        """
        dt = datetime.strptime(text.strip(), "%Y-%m-%d %H:%M:%S")
        if not ModelDecisionService._epoch_detected:
            inferred = datetime(dt.year, dt.month, 1, 0, 0, 0)
            set_simulation_epoch(inferred)
            ModelDecisionService._epoch_detected = True
        delta = dt - get_simulation_epoch()
        return int(delta.total_seconds() // 60)

    @staticmethod
    def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        """球面大圆距离（公里），与 simkit.simulation_actions.haversine_km 一致。"""
        r = 6371.0
        p1, l1, p2, l2 = (
            math.radians(lat1), math.radians(lng1),
            math.radians(lat2), math.radians(lng2),
        )
        dp, dl = p2 - p1, l2 - l1
        h = (
            math.sin(dp * 0.5) ** 2
            + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
        )
        h = min(1.0, max(0.0, h))
        return 2.0 * r * math.asin(math.sqrt(h))

    def _filter_cargo_by_daily_rest(
        self,
        driver_id: str,
        items: list[dict[str, Any]],
        sim_minutes: int,
        preferences: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """硬过滤：剔除接了会导致今天无法完成连续休息的货源。

        对每个货源计算：接单后还能剩多少时间用于休息。
        若 max(已休息, 接单前空窗, 完单后剩余) < required → 过滤。
        """
        # 解析每日休息要求（优先读结构化数据）
        rest_hours: int | None = None
        parsed_prefs = self._get_parsed_prefs(driver_id)
        if parsed_prefs and isinstance(parsed_prefs.get("constraints"), list):
            for c in parsed_prefs["constraints"]:
                if c.get("type") == "daily_rest":
                    rest_hours = c.get("hours")
                    break
        if not rest_hours:
            for pref in preferences:
                content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
                hrs = _parse_daily_rest(content)
                if hrs:
                    rest_hours = hrs
                    break
        if not rest_hours:
            return items

        required = rest_hours * 60
        day = get_day_of_month(sim_minutes)

        # 今天已达标 → 全部放行
        if self._rule_engine.tracker.has_continuous_rest(driver_id, day, required):
            return items

        minute_of_day = sim_minutes % (24 * 60)
        minutes_left_today = 24 * 60 - minute_of_day
        already_rest = self._rule_engine.tracker.daily_stats.get(
            driver_id, {}
        ).get(day, {}).get("max_continuous_rest", 0)

        kept: list[dict[str, Any]] = []
        for item in items:
            cargo = item.get("cargo", {})
            pickup_km = item.get("distance_km", 0)
            cost_time = cargo.get("cost_time_minutes", 0)
            pickup_mins = max(1, int((pickup_km / 60.0) * 60 + 0.999)) if pickup_km > 0.001 else 0

            # 考虑装货窗等待
            arrival = sim_minutes + pickup_mins
            ready_time = arrival
            load_time = cargo.get("load_time")
            if load_time and isinstance(load_time, list) and len(load_time) == 2:
                try:
                    ws = self._wall_time_to_simulation_minutes(str(load_time[0]))
                    if ready_time < ws:
                        ready_time = ws
                except (ValueError, TypeError):
                    pass

            cargo_end = ready_time + cost_time
            cargo_crosses_midnight = cargo_end > sim_minutes + minutes_left_today

            if cargo_crosses_midnight:
                # 跨午夜 → 今天完单后的时间在明天，不算今天的休息
                rest_after_cargo = 0
                rest_before_cargo = pickup_mins  # 接单前的空驶间隙（时间段太短通常不够）
            else:
                cargo_end_today = cargo_end % (24 * 60)
                rest_after_cargo = 24 * 60 - cargo_end_today
                rest_before_cargo = pickup_mins

            max_possible_rest = max(already_rest, rest_before_cargo, rest_after_cargo)

            if max_possible_rest < required:
                continue  # 接了今天就不可能完成休息

            # 缓冲保护：rest未满足时，完单后剩余必须 ≥ 仍需量+60min
            # 防止 LLM 在紧窗口内再接一单导致已注定违规
            gap = max(0, required - already_rest)
            if not cargo_crosses_midnight and rest_after_cargo < gap + 60:
                continue

            kept.append(item)

        return kept

    def _check_cross_day_risk(
        self,
        driver_id: str,
        items: list[dict[str, Any]],
        sim_minutes: int,
        night_restriction: tuple[int, int] | None = None,
    ) -> list[dict[str, Any]]:
        """跨天风险检测：按约束类型检查判定窗口是否被运输跳过。

        核心思路：不是"跨天就过滤"，而是看司机有哪些约束、每个约束的
        "判定窗口"是否被运输覆盖导致无法检查/强制执行。

        约束 → 判定窗口：
        - daily_rest: 当日 00:00-24:00 内必须完成 R 小时连续休息
          → 中间天被全覆盖 = 0 休息 → 确定违规
          → 结束日完单太晚 → 剩余时间不足 → 确定违规
        - night_restriction: 每日 [start_h, end_h] 禁驶
          → 运输在任意跨天的禁驶时段活跃 → 违规（60min余量）
        - monthly_full_rest_days: 密度四级批量触发 (5%/10%/15%/need*2)
          → 运输覆盖 18:00-05:00 窗口 → density>15% 或 (missed>=need且density>5%) → 硬过滤
          → 否则软标注

        分级响应：
        - 硬过滤：确定违规（中间天全覆盖+需要每日休息、完单日时间明显不够）
        - 软标注：风险场景，标记到 item["_cross_day_risk"] 供打分和 LLM 参考
        """
        current_day = get_day_of_month(sim_minutes)
        total_days = self._simulation_total_minutes // (24 * 60)

        # 从双通道缓存解析约束
        daily_rest_hours: int | None = None
        full_rest_needed: int | None = None
        parsed_prefs = self._get_parsed_prefs(driver_id)
        if parsed_prefs and isinstance(parsed_prefs.get("constraints"), list):
            for c in parsed_prefs["constraints"]:
                ctype = c.get("type", "")
                if ctype == "daily_rest":
                    daily_rest_hours = c.get("hours")
                elif ctype == "monthly_full_rest_days":
                    full_rest_needed = c.get("days")

        # 无任何跨天相关约束 → 全部放行
        if not daily_rest_hours and not night_restriction and not full_rest_needed:
            return items

        required_rest = (daily_rest_hours or 0) * 60

        # 整月休息当前进度
        rest_days_done = len(self._rule_engine.tracker.get_full_rest_days(driver_id))
        full_rest_need = max(0, (full_rest_needed or 0) - rest_days_done)
        remaining_days = total_days - current_day + 1
        density = full_rest_need / max(remaining_days, 1) if full_rest_need > 0 else 0

        kept: list[dict[str, Any]] = []
        filtered_count = 0
        annotated_count = 0

        for item in items:
            cargo = item.get("cargo", {})
            pickup_km = item.get("distance_km", 0)
            cost_time = cargo.get("cost_time_minutes", 0)
            cargo_id = cargo.get("cargo_id", "?")

            # ---- 估算运输区间（与 _filter_cargo_by_daily_rest 一致） ----
            pickup_mins = (
                max(1, int((pickup_km / 60.0) * 60 + 0.999))
                if pickup_km > 0.001 else 0
            )
            arrival = sim_minutes + pickup_mins
            ready_time = arrival
            load_time = cargo.get("load_time")
            if load_time and isinstance(load_time, list) and len(load_time) == 2:
                try:
                    ws = self._wall_time_to_simulation_minutes(str(load_time[0]))
                    if ready_time < ws:
                        ready_time = ws
                except (ValueError, TypeError):
                    pass

            transport_end = ready_time + cost_time
            end_day = get_day_of_month(transport_end)

            # 不跨天 → _filter_cargo_by_daily_rest 已处理今天
            if end_day == current_day:
                kept.append(item)
                continue

            # 跨天了，逐项检查
            middle_days = list(range(current_day + 1, end_day))
            hard_filter = False
            risk_tags: list[str] = []
            risk_score_penalty = 0.0

            # ═══════════════════════════════════════════════════════════
            # 检查1：每日休息 — 中间天被运输完整覆盖
            # ═══════════════════════════════════════════════════════════
            # 中间天 00:00-24:00 全程在运输 → 0 分钟可用于休息 → 确定违规
            # 即使货源去往 obligation 目标城市也不能豁免——违规就是违规
            if required_rest > 0 and middle_days:
                hard_filter = True
                risk_tags.append(f"daily_rest:{len(middle_days)}mid_days_lost")
                self._logger.info(
                    "Cross-day: cargo %s days %s→%s middle=%s daily_rest=%dh → HARD FILTER",
                    cargo_id, current_day, end_day, middle_days, daily_rest_hours,
                )

            # ═══════════════════════════════════════════════════════════
            # 检查2：每日休息 — 结束日剩余时间
            # ═══════════════════════════════════════════════════════════
            if not hard_filter and required_rest > 0:
                transport_end_tod = transport_end % (24 * 60)
                minutes_left = 24 * 60 - transport_end_tod

                if minutes_left < 60:
                    # 完单在 23:00 之后 → 不可能完成连续休息 → 硬过滤
                    hard_filter = True
                    risk_tags.append("daily_rest:end_day_impossible")
                    self._logger.info(
                        "Cross-day: cargo %s ends day %s at %02d:%02d "
                        "(%dmin left, need %dmin) → HARD FILTER",
                        cargo_id, end_day,
                        transport_end_tod // 60, transport_end_tod % 60,
                        minutes_left, required_rest,
                    )
                elif minutes_left < required_rest:
                    # 剩余时间不够完成每日休息 → 硬过滤（以前是软标注）
                    hard_filter = True
                    risk_tags.append("daily_rest:end_day_insufficient")
                    self._logger.info(
                        "Cross-day: cargo %s ends day %s at %02d:%02d "
                        "(%dmin left < %dmin needed) → HARD FILTER",
                        cargo_id, end_day,
                        transport_end_tod // 60, transport_end_tod % 60,
                        minutes_left, required_rest,
                    )

            # ═══════════════════════════════════════════════════════════
            # 检查3：夜间禁驶 — 跨天运输估算偏差大，用 120min 余量
            # ═══════════════════════════════════════════════════════════
            if not hard_filter and night_restriction:
                start_h, end_h = night_restriction
                if action_overlaps_restricted_hours(
                    sim_minutes, transport_end, start_h, end_h, margin_minutes=120,
                ):
                    hard_filter = True
                    risk_tags.append(f"night_restriction:{start_h}-{end_h}")
                    self._logger.info(
                        "Cross-day: cargo %s night restriction %s "
                        "(120min margin) → HARD FILTER",
                        cargo_id, night_restriction,
                    )

            # ═══════════════════════════════════════════════════════════
            # 检查4：整月休息 — 密度触发窗口 (18:00-05:00) 被跳过
            # ═══════════════════════════════════════════════════════════
            if not hard_filter and full_rest_need > 0:
                # 密度触发器在每晚 18:00 到次日 05:00 之间（与 _should_force_full_rest_day 对齐）
                # 如果运输覆盖了这个窗口，那一天就少了一次触发机会
                # 遍历运输覆盖的每一天，检查窗口是否被跳过
                missed_triggers = 0
                for d in range(current_day, end_day + 1):
                    day_base = (d - 1) * 24 * 60
                    trigger_start = day_base + 18 * 60        # 当天 18:00
                    trigger_end = day_base + 24 * 60 + 5 * 60  # 次日 05:00

                    # 运输在当天的时间段
                    transport_in_day_start = max(ready_time, day_base)
                    transport_in_day_end = min(transport_end, day_base + 24 * 60)

                    if transport_in_day_end > transport_in_day_start:
                        # 运输时段与触发窗口有重叠 → 错过触发
                        if transport_in_day_end > trigger_start and transport_in_day_start < trigger_end:
                            missed_triggers += 1

                if missed_triggers > 0:
                    # 硬过滤条件（与 _should_force_full_rest_day 四重触发对齐）：
                    # - density > 15%：紧急批量模式阈值，错过窗口会导致无法批量
                    # - missed >= need 且 density > 5%：标准模式也需窗口，错过太多无法达标
                    if density > 0.15 or (missed_triggers >= full_rest_need and density > 0.07):
                        hard_filter = True
                        risk_tags.append(
                            f"full_rest:HARD_FILTER_missed{missed_triggers}"
                            f"_need{full_rest_need}_density{density:.2f}"
                        )
                        self._logger.info(
                            "Cross-day: cargo %s full_rest need=%d density=%.2f "
                            "missed=%d → HARD FILTER",
                            cargo_id, full_rest_need, density, missed_triggers,
                        )
                    else:
                        # 软标注：密度不够紧迫时仅降权
                        urgency = min(1.0, density * 5)
                        penalty = missed_triggers * 0.15 * (0.5 + urgency)
                        risk_score_penalty += penalty
                        risk_tags.append(
                            f"full_rest:{missed_triggers}triggers_missed"
                            f"_need{full_rest_need}_density{density:.2f}"
                        )
                    item["_full_rest_days_consumed"] = len(middle_days)

                # 额外检查：剩余天数是否不足以提供可靠触发窗口
                # 对齐 _should_force_full_rest_day ③保底全量：remaining <= need*2
                if middle_days:
                    effective_remaining = remaining_days - len(middle_days)
                    if effective_remaining <= full_rest_need * 2:
                        hard_filter = True
                        risk_tags.append("full_rest:days_critical:HARD_FILTER")
                        self._logger.info(
                            "Cross-day: cargo %s full_rest effective_remaining=%d "
                            "<= need*2=%d → HARD FILTER",
                            cargo_id, effective_remaining, full_rest_need * 2,
                        )

            # ---- 判定 ----
            if hard_filter:
                filtered_count += 1
            else:
                if risk_tags:
                    item["_cross_day_risk"] = {
                        "tags": risk_tags,
                        "score_penalty": round(risk_score_penalty, 2),
                    }
                    annotated_count += 1
                kept.append(item)

        if filtered_count or annotated_count:
            self._logger.info(
                "Cross-day risk: driver=%s day=%s filtered=%s annotated=%s/%s",
                driver_id, current_day, filtered_count, annotated_count, len(items),
            )

        return kept

    def _get_adaptive_max_pickup(
        self, cargo_items: list[dict[str, Any]], dynamic_k: int,
    ) -> float:
        """动态调整空驶距离上限，与动态 k 联动。

        - k 已调到 300+ 但货源仍 < 20 → 区域稀疏，放宽到 150km
        - 附近好货（price >= 滚动价格中位数）≥ 5 → 精品策略 80km
        - 其余 → 折中 120km
        """
        if len(cargo_items) < 20 and dynamic_k >= 300:
            return 150.0

        price_threshold = self._cargo_stats.price_p50()
        local_good = sum(
            1 for c in cargo_items
            if c.get("distance_km", 999) < 50
            and c.get("cargo", {}).get("price", 0) >= price_threshold
        )
        if local_good >= 5:
            return 80.0

        return 120.0

    def filter_viable_cargo(
        self,
        items: list[dict[str, Any]],
        sim_minutes: int,
        simulation_horizon_minutes: int | None = None,
        max_pickup_km: float = 80.0,
        speed_kmh: float = 60.0,
        truck_length: str | None = None,
    ) -> list[dict[str, Any]]:
        """硬过滤：剔除过期、时间窗不可达、月度超限、车型不匹配的货源。"""
        if simulation_horizon_minutes is None:
            simulation_horizon_minutes = self._simulation_total_minutes
        viable: list[dict[str, Any]] = []
        for item in items:
            cargo = item.get("cargo", {})
            pickup_km = item.get("distance_km", 0)

            # 0. 车型长度检查（§8.4）：若货源有车型要求且司机车型不匹配则过滤
            if truck_length is not None:
                required_lengths = cargo.get("truck_length")
                if isinstance(required_lengths, list) and required_lengths:
                    if truck_length not in required_lengths:
                        continue  # 司机车型不在此货源接受的车型列表中

            # 1. 过滤空驶距离过远的货源（含高利润例外）
            if pickup_km > max_pickup_km:
                # 例外：总利润覆盖全程（pickup + haul）× 成本 × 3
                price = cargo.get("price", 0)
                start = cargo.get("start", {})
                end = cargo.get("end", {})
                if start and end:
                    haul_km = self._haversine_km(
                        float(start.get("lat", 0)), float(start.get("lng", 0)),
                        float(end.get("lat", 0)), float(end.get("lng", 0)),
                    )
                else:
                    haul_km = 0
                if price > (pickup_km + haul_km) * COST_PER_KM_ESTIMATE * 3:
                    pass  # 极高利润，保留
                else:
                    continue

            # 2. 计算空驶耗时
            if pickup_km <= 0.001:
                dead_minutes = 0
            else:
                dead_minutes = max(1, int((pickup_km / speed_kmh) * 60 + 0.999))

            arrival = sim_minutes + dead_minutes

            # 3. 检查装货时间窗
            load_time = cargo.get("load_time")
            if load_time and isinstance(load_time, list) and len(load_time) == 2:
                try:
                    window_start = self._wall_time_to_simulation_minutes(str(load_time[0]))
                    window_end = self._wall_time_to_simulation_minutes(str(load_time[1]))
                except (ValueError, TypeError):
                    window_start = None
                    window_end = None

                if window_end is not None:
                    # 装货窗已结束
                    if window_end < sim_minutes:
                        continue
                    # 到达时已错过装货窗
                    if arrival > window_end:
                        continue

                # 考虑等待装货窗开始
                ready_time = arrival
                if window_start is not None and ready_time < window_start:
                    ready_time = window_start
            else:
                ready_time = arrival

            # 4. 过滤预估完单时间超月度上限的（月底避免白干）
            cost_minutes = cargo.get("cost_time_minutes", 0)
            estimated_finish = ready_time + cost_minutes
            if estimated_finish > simulation_horizon_minutes:
                continue

            viable.append(item)
        return viable

    def score_and_rank_cargo(
        self,
        items: list[dict[str, Any]],
        current_lat: float,
        current_lng: float,
        sim_minutes: int,
        preferences: list[dict[str, Any]] | None = None,
        top_n: int = 15,
        speed_kmh: float = 60.0,
        driver_id: str = "",
    ) -> list[dict[str, Any]]:
        """对货源综合打分排序，返回 top N 供 LLM 决策。

        打分维度（基于实际数据分布校准，见指导书 Step 4）：
        - 时薪（权重 0.35）：归一化基准 50 元/h（≈p90）
        - 空驶距离（权重 0.25）：Sigmoid 衰减，半衰点 20km
        - 净利润（权重 0.30）：归一化基准 300 元（≈p85）
        - 时间可行性（权重 0.10）
        - 城市目标日加权（×1.15 bonus）：货源涉及 city_target_days 约束中的目标城市
        """
        scored: list[dict[str, Any]] = []
        # 城市目标日约束：从偏好缓存中提取目标城市，用于货源打分加权
        target_cities: dict[str, float] = {}  # city_name → boost_multiplier
        if driver_id:
            parsed = self._get_parsed_prefs(driver_id)
            if parsed and isinstance(parsed.get("constraints"), list):
                for c in parsed["constraints"]:
                    if c.get("type") == "city_target_days":
                        city = c.get("city", "")
                        min_days = int(c.get("min_days", 0))
                        if city and min_days > 0:
                            achieved = self._rule_engine.tracker.get_city_days(driver_id, city)
                            remaining = max(0, min_days - achieved)
                            # 未达标时加权更高（需要补），已达标时仍有小幅加分
                            if remaining > 0:
                                target_cities[city] = 1.20  # 未达标：20% boost
                            else:
                                target_cities[city] = 1.05  # 已达标：5% maintenance boost
        for item in items:
            cargo = item.get("cargo", {})
            price = cargo.get("price", 0)
            pickup_km = item.get("distance_km", 0)
            cost_time_minutes = cargo.get("cost_time_minutes", 0)
            cost_time_h = cost_time_minutes / 60.0

            # 从坐标计算实际运输距离，而非 cost_time * 60 估算
            start = cargo.get("start", {})
            end = cargo.get("end", {})
            if start and end:
                haul_km = self._haversine_km(
                    float(start.get("lat", 0)), float(start.get("lng", 0)),
                    float(end.get("lat", 0)), float(end.get("lng", 0)),
                )
            else:
                # 退化：用 cost_time 估算，取 45% 有效行驶因子
                haul_km = cost_time_h * speed_kmh * 0.45

            # 财务指标
            total_hours = (pickup_km / speed_kmh) + cost_time_h
            cost_estimate = (pickup_km + haul_km) * COST_PER_KM_ESTIMATE
            net_profit = price - cost_estimate
            hourly_rate = net_profit / max(total_hours, 0.1)

            # 时间可行性软检查（filter_viable_cargo 已做硬过滤）
            time_feasible = 1.0
            load_time = cargo.get("load_time")
            if load_time and isinstance(load_time, list) and len(load_time) == 2:
                try:
                    window_end = self._wall_time_to_simulation_minutes(str(load_time[1]))
                except (ValueError, TypeError):
                    pass
                else:
                    dead_minutes = (
                        max(1, int((pickup_km / speed_kmh) * 60 + 0.999))
                        if pickup_km > 0.001
                        else 0
                    )
                    if sim_minutes + dead_minutes > window_end:
                        time_feasible = 0.0

            # 综合得分（动态归一化基准 + 下限保护，防止低基准时分数趋零）
            baselines = self._cargo_stats.get_norm_baselines()
            score = (
                max(hourly_rate / max(baselines["hourly_rate_p85"], 0.01), 0.05) * 0.35
                + (1.0 / (1.0 + pickup_km / max(baselines["pickup_half_life"], 1.0))) * 0.25
                + max(net_profit / max(baselines["profit_p85"], 1.0), 0.05) * 0.30
                + time_feasible * 0.10
            )

            # 跨天风险罚分：按约束类型量化运输跳过判定窗口的影响
            cross_risk = item.get("_cross_day_risk")
            if cross_risk:
                penalty = cross_risk.get("score_penalty", 0)
                if penalty > 0:
                    score *= (1.0 - min(penalty, 0.7))

            # 城市目标日加权：货源涉及约束目标城市时给予分数 boost
            if target_cities:
                start_city = cargo.get("start", {}).get("city", "")
                end_city = cargo.get("end", {}).get("city", "")
                for tc, boost in target_cities.items():
                    if tc in start_city or tc in end_city:
                        score *= boost
                        break  # 只取最高 boost（当前所有 boost 相同，取第一个即可）

            scored.append({
                "cargo": cargo,
                "pickup_km": round(pickup_km, 2),
                "haul_km": round(haul_km, 2),
                "score": round(score, 2),
                "net_profit_yuan": round(net_profit, 2),
                "hourly_rate_yuan": round(hourly_rate, 2),
                "total_hours": round(total_hours, 1),
                "cost_time_minutes": cost_time_minutes,
                "cross_day_risk": item.get("_cross_day_risk"),  # 跨天风险标注
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        # 缓存 cargo 信息（用于城市日追踪）
        for s in scored:
            cid = s.get("cargo", {}).get("cargo_id", "")
            if cid:
                self._last_cargo_map[str(cid)] = s.get("cargo", {})
        # 喂给 CargoStatsEstimator，用于后续动态基准和自适应阈值
        self._cargo_stats.feed(scored)
        return scored[:top_n]

    # ------------------------------------------------------------------
    # LLM 调用
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 双通道偏好解析 + 合并（§8 增强版）
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_constraint_results(
        hardcoded: dict[str, Any],
        llm_result: dict[str, Any] | None,
        preferences: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """合并硬编码（确定性锚点）和 LLM（语义补充）的解析结果。

        策略：
        - 单例类型（夜间禁驶/每日休息/整月休息/回家时间）：硬编码优先。LLM 仅在硬编码未命中时补充。
        - 列表类型（货物黑名单/城市黑名单/待办事项/距离上限）：并集。宁可冗余不遗漏。
        - 覆盖追踪：未被任何通道覆盖的 preference 文本注入为 unknown 类型。
        """
        hc_constraints: list[dict[str, Any]] = list(
            hardcoded.get("constraints", []) if hardcoded else []
        )
        llm_constraints: list[dict[str, Any]] = list(
            llm_result.get("constraints", []) if llm_result else []
        )

        merged: list[dict[str, Any]] = []
        covered_indices: set[int] = set()

        # 收集硬编码已覆盖的单例类型
        hc_singletons: set[str] = set()
        for c in hc_constraints:
            ctype = c.get("type", "")
            if ctype in ("night_restriction", "daily_rest",
                         "monthly_full_rest_days", "home_by_time",
                         "max_consecutive_work_days"):
                hc_singletons.add(ctype)

        # --- 第1轮：硬编码结果全部保留 ---
        for c in hc_constraints:
            covered_indices.update(c.get("_source_pref_indices", []))
            merged.append({k: v for k, v in c.items() if k != "_source_pref_indices"})

        # --- 第2轮：LLM 结果补充 ---
        for lc in llm_constraints:
            ctype = lc.get("type", "")
            llm_indices = set(lc.get("_source_pref_indices", []))

            # 单例类型：硬编码已覆盖 → 跳过 LLM 版本
            if ctype in hc_singletons:
                covered_indices.update(llm_indices)
                continue

            # 列表类型 / 未知类型：保留（取并集）
            clean = {k: v for k, v in lc.items() if k != "_source_pref_indices"}
            merged.append(clean)
            covered_indices.update(llm_indices)

        # --- 第2.5轮：LLM 约束反向匹配到 preference（LLM 不返回 source_indices）---
        for lc in llm_constraints:
            ctype = lc.get("type", "")
            # 提取约束中的特征词用于匹配
            sig_words: list[str] = []
            if ctype == "city_target_days":
                city = lc.get("city", "")
                if city:
                    sig_words.append(city)
            elif ctype == "city_ban":
                sig_words.extend(lc.get("cities", []))
            elif ctype == "cargo_type_ban":
                sig_words.extend(lc.get("keywords", []))
            elif ctype == "pending_obligation":
                sig_words.extend(lc.get("cities", []))
                day = lc.get("day")
                if day is not None:
                    sig_words.append(str(day))
            elif ctype == "max_pickup_km":
                km = lc.get("km")
                if km is not None:
                    sig_words.append(str(int(km)))
            elif ctype == "unknown":
                raw = lc.get("raw_text", "")
                if raw:
                    sig_words.append(raw[:20])

            # 对仍未覆盖的 preference，匹配特征词
            for idx, pref in enumerate(preferences):
                if idx in covered_indices:
                    continue
                content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
                if any(w and w in content for w in sig_words):
                    covered_indices.add(idx)
                    break

        # --- 第3轮：注入未被任何通道覆盖的 preference ---
        for idx, pref in enumerate(preferences):
            if idx in covered_indices:
                continue
            content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
            if not content.strip():
                continue
            merged.append({
                "type": "unknown",
                "raw_text": content,
                "description": "硬编码和LLM均未识别的偏好规则，请决策LLM自行理解并遵守",
            })
            covered_indices.add(idx)

        return {"constraints": merged}

    def _parse_preferences_with_llm(
        self, preferences: list[dict[str, Any]], driver_id: str = "",
    ) -> dict[str, Any] | None:
        """用 LLM 一次性解析偏好文本为结构化约束列表（每个司机仅调用一次）。

        返回开放约束列表而非固定 schema——已知 type 走程序化强制（Layer 1+2），
        未知 type 原样注入 prompt（Layer 3 兜底），避免硬编码字段遗漏新约束类型。

        Returns:
            {"constraints": [{type, ...}]} | None (解析失败时返回 None，调用方回退硬编码解析)
        """
        prefs_text = json.dumps(
            [{"content": p.get("content", "") if isinstance(p, dict) else str(p)}
             for p in preferences],
            ensure_ascii=False, indent=2,
        )
        prompt = f"""请从以下卡车司机的偏好规则文本中提取所有约束条件，返回一个JSON对象。

偏好文本：
{prefs_text}

返回格式：{{"constraints": [...]}}，每条约束必须有"type"字段。

约束类型及格式：

- night_restriction: 夜间禁驶时段
  {{"type":"night_restriction","start_hour":int,"end_hour":int}}
  例："23:00到次日04:00不接单不空驶" → start_hour=23, end_hour=4
  例："零点以后到早上六点" → start_hour=0, end_hour=6

- daily_rest: 每日连续休息要求
  {{"type":"daily_rest","hours":int}}
  例："每天至少连续休息8小时" → hours=8

- monthly_full_rest_days: 整月完全休息天数
  {{"type":"monthly_full_rest_days","days":int}}
  例："每月至少2天完全不出车" → days=2

- home_by_time: 某时间前必须回家
  {{"type":"home_by_time","hour":int}}
  例："每天23:00前回家" → hour=23

- cargo_type_ban: 禁止运输的货物类型
  {{"type":"cargo_type_ban","keywords":["string"]}}
  例："不接机械设备、蔬菜" → keywords=["机械设备","蔬菜"]

- city_ban: 禁止进入的城市/区域（可带日期条件）
  {{"type":"city_ban","cities":["string"],"date_start":int|null,"date_end":int|null}}
  例："不接惠州货源" → cities=["惠州"], date_start=null, date_end=null
  例："三月三号四号不进入深圳" → cities=["深圳"], date_start=3, date_end=4

- city_target_days: 每月至少N天在该城市有装货/卸货（正向指标，非禁止）
  {{"type":"city_target_days","city":"string","min_days":int,"match":"pickup|delivery|either"}}
  例："月度增城≥4日，装货或卸货在增城" → city="增城", min_days=4, match="either"

- max_pickup_km: 空驶距离上限
  {{"type":"max_pickup_km","km":float}}
  例："空驶超过50公里我就不接了" → km=50

- max_consecutive_work_days: 最长连续工作天数（超过需要休息）
  {{"type":"max_consecutive_work_days","days":int}}
  例："连续工作不超过5天" → days=5
  例："最多连着干6天" → days=6

- pending_obligation: 特定日期必须完成的事项
  {{"type":"pending_obligation","day":int,"cities":["string"],"coords":[[lat,float],[lng,float]],"duration_minutes":int|null,"deadline_hour":int|null,"end_hour":int|null}}
  例："三月十二号到增城盘库两小时" → day=12, cities=["增城"], duration_minutes=120
  例："三月三十一号中午十二点前到四会" → day=31, cities=["四会"], deadline_hour=12
  若文本中含坐标如"(23.15,113.67)"，提取到coords数组，顺序与cities对应。

- unknown: 无法归入以上类型的约束
  {{"type":"unknown","raw_text":"string","description":"string"}}
  例："每周三必须休息" → raw_text="每周三必须休息", description="周期性休息日约束"

核心规则：
1. 语义理解优先——"晚上十一点"=23,"半夜"=0,"不跑车"="不出车"="休息日","每日"="天天"="每天"
2. 城市名不限任何省份——出现任何地名(含市/县/区/镇)都提取，坐标不限区域
3. 货物类型不限预定义列表——直接从文本提取关键词
4. 时间统一用24小时制整数
5. 【关键】preferences数组中的每条preference文本都必须映射到至少一条constraint。如果某条preference无法归入以上任何已知类型，必须用type:"unknown"保留，raw_text放原文。绝不允许丢弃任何一条偏好规则。
6. 必须是合法JSON，禁止markdown、注释或解释文本"""
        try:
            resp = self._api.model_chat_completion({
                "messages": [
                    {"role": "system", "content": "你是规则解析器。输出纯JSON，无markdown。"},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
                "max_tokens": 1000,
                "enable_thinking": False,
            })
            if driver_id:
                usage = resp.get("usage", {})
                pref_tokens = usage.get("total_tokens", 0)
                if pref_tokens:
                    self._token_budget.record(driver_id, pref_tokens)
                    self._cumulative_tokens += pref_tokens
            content = resp.get("choices", [{}])[0].get("message", {}).get("content", "")
            if not content or not content.strip():
                self._logger.warning("LLM pref parsing returned empty content")
                return None
            parsed = json.loads(content)
            if not isinstance(parsed, dict) or "constraints" not in parsed:
                self._logger.warning("LLM pref parsing returned unexpected structure: %s", content[:200])
                return None
            constraints = parsed.get("constraints", [])
            if not isinstance(constraints, list):
                return None
            self._logger.info(
                "LLM pref parsing: %d constraints extracted, types=%s",
                len(constraints),
                [c.get("type", "?") for c in constraints],
            )
            return {"constraints": constraints}
        except Exception as e:
            self._logger.warning("LLM pref parsing failed: %s, will fallback to hardcoded", e)
            return None

    def _call_model_with_retry(self, prompt: str, driver_id: str = "",
                                max_retries: int = 2) -> dict[str, Any]:
        """调用模型，失败时重试并降级到 wait。"""
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                model_resp = self._api.model_chat_completion(
                    {
                        "messages": [
                            {"role": "system", "content": self._system_prompt()},
                            {"role": "user", "content": prompt},
                        ],
                        "response_format": {"type": "json_object"},
                        "max_tokens": 500,
                        "enable_thinking": False,
                    }
                )
                usage = model_resp.get("usage", {})
                step_tokens = usage.get("total_tokens", 0)
                self._cumulative_tokens += step_tokens
                if driver_id:
                    self._token_budget.record(driver_id, step_tokens)
                remaining_pct = (1 - self._cumulative_tokens / TOKEN_LIMIT) * 100
                self._logger.info(
                    "token usage step_tokens=%s cumulative=%s remaining=%.1f%%",
                    step_tokens, self._cumulative_tokens, remaining_pct,
                )
                return self._parse_action(model_resp)
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    self._logger.warning(
                        "model call failed attempt=%s/%s error=%s, retrying in 3s...",
                        attempt + 1, max_retries + 1, e
                    )
                    time.sleep(3)
                else:
                    self._logger.error(
                        "model call failed after %s attempts, fallback to wait. last_error=%s",
                        max_retries + 1, e
                    )

        return {"action": "wait", "params": {"duration_minutes": 60}}

    def _system_prompt(self) -> str:
        total_days = self._simulation_total_minutes // (24 * 60)
        epoch_str = get_simulation_epoch().strftime("%Y-%m-%d %H:%M:%S")
        return (
            "你是货运调度决策专家。你必须在每一步做出最优决策，以最大化司机整月净收益并满足个性化偏好。\n"
            "\n"
            "## 核心原则\n"
            "1. 净收益 = 货源价格 - 行驶成本(距离×单位成本) - 偏好罚分\n"
            "2. 接单后时间会推进到卸货完成，这是不可逆的\n"
            "3. 每步决策之间有时间连续性，需要考虑决策链条\n"
            "4. 长途货源单价高但耗时长，短途单周转快——需根据市场行情权衡\n"
            "5. 空驶到货源集中区可以换取更多未来机会\n"
            "6. 深夜（23:00-05:00）货源通常较少，优先休息保存精力\n"
            "\n"
            "## 决策框架\n"
            "1. 先阅读 state_summary：了解当前日期时间、今日已做订单/休息情况、合规状态\n"
            "2. 检查 rule_engine.forbidden_actions：这些动作绝对不能执行\n"
            "3. 注意 rule_engine.warnings 和 state_summary.pending_obligations：合规风险和待办事项\n"
            "4. 然后评估：当前区域货源质量如何？是否需要空驶换区？\n"
            "5. 若考虑空驶，参考 reposition_suggestion：它基于货源聚类分析给出了最佳目标和预期收益\n"
            "6. 注意 cargo_candidates[].cross_day_risk：若标注了 daily_rest/night_restriction/full_rest 风险，"
            "接单可能导致跨天违规，优先选择无风险或风险较低的货源\n"
            "7. 接着比较：在候选货源中，哪个性价比最高？\n"
            "8. 最后考虑：当前时间适合工作还是休息？\n"
            "\n"
            "## 偏好遵守\n"
            "- 仔细阅读preferences中每条规则，严格遵守\n"
            "- 有夜间禁驶规则的司机，在禁驶时段应选择wait休息\n"
            "- 有回家要求的司机，需要在每天结束前空驶回去\n"
            "\n"
            "## 罚分警示 (Step 7)\n"
            "- preference_penalties 中每条规则都附带 penalty_yuan_per_violation（单次罚分）和 penalty_cap_yuan（上限）\n"
            "- 单次违规罚分通常远大于一单货的净利润（例如蔬菜罚分3400元 vs median净利润约180元）\n"
            "- 接一单违规货的损失 ≈ 接10-20单正常货的利润\n"
            "- 检查当日合规状态：若 today_stats.max_continuous_rest_minutes 远小于要求的连续休息时间，必须安排长时间wait\n"
            "- 连续多个60分钟碎片等待 ≠ 一次连续长时间休息\n"
            "\n"
            "## 输出格式\n"
            "必须输出纯JSON: {\"action\":\"take_order|reposition|wait\",\"params\":{...}}\n"
            "- take_order: params包含cargo_id字符串\n"
            "- reposition: params包含latitude和longitude数值\n"
            "- wait: params包含duration_minutes正整数(最少60分钟)\n"
            "\n"
            "## 仿真参数\n"
            f"- 时间起点: {epoch_str}\n"
            "- simulation_progress_minutes 为自仿真起点经过的分钟数\n"
            f"- 月度总共{total_days}天 = {self._simulation_total_minutes}分钟\n"
            "- 空驶速度: 60km/h\n"
            "- 接单后无法在月度结束前完成的，不计收入"
        )

    def _build_prompt(
        self,
        driver_id: str,
        status: dict[str, Any],
        scored_items: list[dict[str, Any]],
        recent_actions: list[dict[str, Any]] | None = None,
        rule_context: dict[str, Any] | None = None,
        reposition_suggestion: dict[str, Any] | None = None,
    ) -> str:
        # 提取偏好
        preferences = status.get("preferences", [])

        # 提取时间信息
        sim_minutes = status.get("simulation_progress_minutes", 0)
        sim_day = sim_minutes // (24 * 60) + 1
        sim_hour = (sim_minutes % (24 * 60)) // 60

        # 构建候选货源（已由 score_and_rank_cargo 预筛选+打分，直接使用）
        cargo_candidates: list[dict[str, Any]] = []
        for s in scored_items:
            cargo = s.get("cargo", {})
            candidate = {
                "cargo_id": cargo.get("cargo_id"),
                "price": cargo.get("price"),
                "cost_time_hours": round(cargo.get("cost_time_minutes", 0) / 60.0, 1),
                "load_time": cargo.get("load_time"),
                "start": cargo.get("start"),
                "end": cargo.get("end"),
                "pickup_distance_km": s.get("pickup_km"),
                "haul_distance_km": s.get("haul_km"),
                "estimated_profit_yuan": s.get("net_profit_yuan"),
                "hourly_rate_yuan": s.get("hourly_rate_yuan"),
                "score": s.get("score"),
                "cross_day_risk": s.get("cross_day_risk"),
            }
            cargo_candidates.append(candidate)

        # 每日休息冲突标记：对每个货源标注是否会导致今天无法完成连续休息
        daily_rest_hours: int | None = None
        daily_rest_penalty: int = 0
        parsed_prefs = self._get_parsed_prefs(driver_id)
        if parsed_prefs and isinstance(parsed_prefs.get("constraints"), list):
            for c in parsed_prefs["constraints"]:
                if c.get("type") == "daily_rest":
                    daily_rest_hours = c.get("hours")
                    break
        if not daily_rest_hours:
            for pref in preferences:
                content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
                hrs = _parse_daily_rest(content)
                if hrs:
                    daily_rest_hours = hrs
                    daily_rest_penalty = pref.get("penalty_amount", 0) if isinstance(pref, dict) else 0
                    break

        if daily_rest_hours and cargo_candidates:
            required = daily_rest_hours * 60
            today_max_rest = self._rule_engine.tracker.daily_stats.get(
                driver_id, {}
            ).get(sim_day, {}).get("max_continuous_rest", 0)

            if today_max_rest < required:
                minutes_left_today = (24 - sim_hour) * 60 - (sim_minutes % 60)
                for c in cargo_candidates:
                    cargo_time = c.get("cost_time_hours", 0) * 60
                    pickup_km = c.get("pickup_distance_km", 0)
                    pickup_mins = max(1, int((pickup_km / 60.0) * 60 + 0.999)) if pickup_km > 0.001 else 0
                    total_time = pickup_mins + cargo_time

                    if total_time > minutes_left_today - required:
                        c["rest_conflict"] = True
                        c["penalty_if_taken_yuan"] = daily_rest_penalty
                        c["effective_profit_yuan"] = round(
                            (c.get("estimated_profit_yuan", 0) or 0) - daily_rest_penalty, 2
                        )

        decision_context = {
            "driver_id": driver_id,
            "state_summary": self._build_state_summary(
                driver_id, status, recent_actions or [], sim_minutes, preferences,
                parsed_prefs=self._get_parsed_prefs(driver_id),
            ),
            "simulation_progress_minutes": sim_minutes,
            "simulation_horizon_minutes": self._simulation_total_minutes,
            "driver_status": {
                "name": status.get("name"),
                "vehicle_no": status.get("vehicle_no"),
                "current_lat": status.get("current_lat"),
                "current_lng": status.get("current_lng"),
                "truck_length": status.get("truck_length"),
                "completed_order_count": status.get("completed_order_count"),
            },
            "preferences": preferences,
            "cargo_candidates": cargo_candidates,
        }

        # 添加规则引擎上下文
        if rule_context:
            decision_context["rule_engine"] = {
                "forbidden_actions": rule_context.get("forbidden_actions", []),
                "warnings": rule_context.get("warnings", []),
                "night_restriction": rule_context.get("night_restriction"),
            }

        # 第3层：罚分量化注入 prompt，帮 LLM 做成本收益判断 (Step 7)
        pref_penalties: list[dict[str, Any]] = []
        for pref in preferences:
            content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
            penalty_amount = pref.get("penalty_amount", 0) if isinstance(pref, dict) else 0
            penalty_cap = pref.get("penalty_cap") if isinstance(pref, dict) else None
            if penalty_amount:
                pref_penalties.append({
                    "rule": content,
                    "penalty_yuan_per_violation": penalty_amount,
                    "penalty_cap_yuan": penalty_cap,
                })
        decision_context["preference_penalties"] = pref_penalties

        # 空驶建议 (Step 6)：注入智能聚类热点，供 LLM 参考是否空驶换区
        if reposition_suggestion:
            decision_context["reposition_suggestion"] = {
                "recommended_target": {
                    "latitude": reposition_suggestion["latitude"],
                    "longitude": reposition_suggestion["longitude"],
                },
                "confidence": reposition_suggestion["confidence"],
                "expected_gain_yuan": reposition_suggestion["expected_gain_yuan"],
                "dist_km": reposition_suggestion["dist_km"],
                "cargo_count_at_target": reposition_suggestion["cargo_count"],
                "avg_price_yuan_at_target": reposition_suggestion["avg_price_yuan"],
                "nearby_hotspots": [
                    {
                        "lat": h["center_lat"],
                        "lng": h["center_lng"],
                        "dist_km": h["dist_km"],
                        "cargo_count": h["cargo_count"],
                        "avg_price_yuan": h["avg_price_yuan"],
                        "hotspot_score": h["hotspot_score"],
                    }
                    for h in reposition_suggestion.get("hotspots", [])[:3]
                ],
            }

        return json.dumps(decision_context, ensure_ascii=False)

    def _parse_action(self, model_resp: dict[str, Any]) -> dict[str, Any]:
        choices = model_resp.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("模型返回缺少 choices")
        message = choices[0].get("message", {})

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                self._logger.warning("content 为空，回退使用 reasoning_content")
                content = reasoning
            else:
                raise ValueError("模型返回 content 为空且 reasoning_content 不可用")

        action = json.loads(content)
        if not isinstance(action, dict):
            raise ValueError("模型返回动作不是JSON对象")
        action_name = str(action.get("action", "")).strip().lower()
        params = action.get("params")
        if action_name not in {"take_order", "reposition", "wait"}:
            raise ValueError(f"模型返回未知action: {action_name}")
        if not isinstance(params, dict):
            raise ValueError("模型返回 params 必须是对象")
        if action_name == "take_order":
            cargo_id = str(params.get("cargo_id", "")).strip()
            if not cargo_id:
                raise ValueError("take_order 缺少有效 cargo_id")
            return {"action": "take_order", "params": {"cargo_id": cargo_id}}
        if action_name == "reposition":
            latitude = float(params["latitude"])
            longitude = float(params["longitude"])
            return {"action": "reposition", "params": {"latitude": latitude, "longitude": longitude}}
        duration_minutes = int(params["duration_minutes"])
        if duration_minutes <= 0:
            raise ValueError("wait.duration_minutes 必须为正整数")
        return {"action": "wait", "params": {"duration_minutes": duration_minutes}}
