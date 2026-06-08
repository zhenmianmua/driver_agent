"""规则引擎：处理硬约束和可编程逻辑，减少 LLM 负担和 Token 消耗。"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

_SIMULATION_EPOCH = datetime(2026, 3, 1, 0, 0, 0)
SIMULATION_TOTAL_MINUTES = 31 * 24 * 60  # 44640

# 中国全域坐标范围（泛化，不限于广东）
_LAT_MIN, _LAT_MAX = 18.0, 55.0
_LNG_MIN, _LNG_MAX = 73.0, 135.0


def get_simulation_epoch() -> datetime:
    """返回当前仿真起点（可从外部动态设置）。"""
    return _SIMULATION_EPOCH


def set_simulation_epoch(dt: datetime) -> None:
    """动态设置仿真起点（如从 cargo load_time 推断）。"""
    global _SIMULATION_EPOCH
    _SIMULATION_EPOCH = dt


def is_valid_china_coord(lat: float, lng: float) -> bool:
    """校验坐标是否在中国有效范围内。"""
    return _LAT_MIN < lat < _LAT_MAX and _LNG_MIN < lng < _LNG_MAX


def simulation_minutes_to_wall_time(sim_minutes: int) -> datetime:
    return get_simulation_epoch() + timedelta(minutes=sim_minutes)


def get_hour_of_day(sim_minutes: int) -> int:
    return (sim_minutes % (24 * 60)) // 60


def get_day_of_month(sim_minutes: int) -> int:
    return sim_minutes // (24 * 60) + 1


def _wall_time_str_to_sim_minutes(text: str) -> int:
    """将墙钟时间字符串转为仿真分钟数（相对仿真起点）。"""
    dt = datetime.strptime(text.strip(), "%Y-%m-%d %H:%M:%S")
    return int((dt - get_simulation_epoch()).total_seconds() // 60)


def _count_good_cargo(scored_items: list[dict[str, Any]], top_pct: float = 0.3) -> int:
    """好货源数量 = 综合得分在 top_pct 的货源数。

    复用第4步 score_and_rank_cargo 的综合打分（时薪+空驶+净利润+时间可行性），
    替代 price > 2000 and pickup < 50 的粗判断。
    """
    if len(scored_items) < 5:
        return 0
    threshold_idx = max(1, int(len(scored_items) * top_pct))
    threshold_score = scored_items[threshold_idx - 1].get("score", 0)
    return sum(1 for s in scored_items if s.get("score", 0) >= threshold_score)


class DriverStateTracker:
    """跟踪每位司机当月的运行状态，用于偏好合规判断。"""

    def __init__(self) -> None:
        self.daily_stats: dict[str, dict[int, dict]] = {}
        self.city_days: dict[str, dict[str, set[int]]] = {}  # driver_id → {city → {day, ...}}

    def _ensure_driver(self, driver_id: str) -> None:
        if driver_id not in self.daily_stats:
            self.daily_stats[driver_id] = {}

    def _ensure_day(self, driver_id: str, day: int) -> None:
        self._ensure_driver(driver_id)
        if day not in self.daily_stats[driver_id]:
            self.daily_stats[driver_id][day] = {
                "rest_periods": [],          # [(start_hour, end_hour), ...]
                "max_continuous_rest": 0,    # 最长连续休息分钟
                "worked_today": False,
                "order_count": 0,
                "repositions": 0,
                "end_location": None,
                "end_hour": 0,
            }

    def record_action(
        self,
        driver_id: str,
        action_type: str,
        sim_minutes_before: int,
        sim_minutes_after: int,
        end_lat: float | None = None,
        end_lng: float | None = None,
    ) -> None:
        """记录一次动作执行后的状态变化。

        跨午夜 wait 会按日历天拆分，确保每段 resting 计入正确的日期。
        """
        day_before = get_day_of_month(sim_minutes_before)
        hour_before = get_hour_of_day(sim_minutes_before)
        minute_before = sim_minutes_before % 60
        day_after = get_day_of_month(sim_minutes_after)
        hour_after = get_hour_of_day(sim_minutes_after)
        minute_after = sim_minutes_after % 60

        self._ensure_day(driver_id, day_before)
        stats = self.daily_stats[driver_id][day_before]

        if action_type in ("take_order", "reposition"):
            stats["worked_today"] = True

        if action_type == "take_order":
            stats["order_count"] += 1

        if action_type == "reposition":
            stats.setdefault("repositions", 0)
            stats["repositions"] += 1

        if action_type == "wait":
            if day_after == day_before:
                duration = sim_minutes_after - sim_minutes_before
                stats["rest_periods"].append((hour_before, hour_after))
            else:
                # 跨午夜：按日历天拆分
                day_n_minutes = (24 - hour_before) * 60 - minute_before
                stats["rest_periods"].append((hour_before, 24))

                for d in range(day_before + 1, day_after):
                    self._ensure_day(driver_id, d)
                    self.daily_stats[driver_id][d]["rest_periods"].append((0, 24))

                self._ensure_day(driver_id, day_after)
                self.daily_stats[driver_id][day_after]["rest_periods"].append(
                    (0, hour_after)
                )

            # 合并相邻/重叠休息段，重新计算当日真实最长连续休息
            affected_days = range(day_before, day_after + 1) if day_after > day_before else [day_before]
            for d in affected_days:
                self._ensure_day(driver_id, d)
                periods = self.daily_stats[driver_id][d]["rest_periods"]
                merged = _merge_intervals(periods)
                self.daily_stats[driver_id][d]["max_continuous_rest"] = max(
                    ((e - s) * 60 for s, e in merged), default=0
                )

        if end_lat is not None and end_lng is not None:
            stats["end_location"] = (end_lat, end_lng)
        stats["end_hour"] = hour_after

    def rebuild_from_history(
        self, driver_id: str, recent_actions: list[dict[str, Any]]
    ) -> None:
        """从近期动作记录重建追踪状态（近似）。"""
        for record in recent_actions:
            action = record.get("action", "")
            if action == "wait":
                # 标记当天有休息
                pass

    def has_continuous_rest(self, driver_id: str, day: int, required_minutes: int) -> bool:
        stats = self.daily_stats.get(driver_id, {}).get(day)
        if not stats:
            return False
        return stats["max_continuous_rest"] >= required_minutes

    def get_full_rest_days(self, driver_id: str) -> set[int]:
        """返回完全休息的天数集合。

        判定标准：该天存在覆盖 00:00-24:00 的连续休息段。
        这意味着司机在该日历日全程静止——与 calc_monthly_income 的 off_day 定义对齐。

        不再使用 worked_today==False（会把"只有 wait 的日子"误判为整休日，
        典型场景：每日 8h 休息的 wait(480m) 不设 worked_today，导致 tracker 虚报
        rest_days 数量，密度触发器永不触发）。
        """
        rest_days: set[int] = set()
        for day, stats in self.daily_stats.get(driver_id, {}).items():
            merged = _merge_intervals(stats.get("rest_periods", []))
            for start_h, end_h in merged:
                if start_h == 0 and end_h == 24:
                    rest_days.add(day)
                    break
        return rest_days

    def touch_city(self, driver_id: str, day: int, city: str) -> None:
        """记录某天司机在某个城市有装卸活动。"""
        if not city:
            return
        if driver_id not in self.city_days:
            self.city_days[driver_id] = {}
        if city not in self.city_days[driver_id]:
            self.city_days[driver_id][city] = set()
        self.city_days[driver_id][city].add(day)

    def get_city_days(self, driver_id: str, city: str) -> int:
        """返回某城市已触达的天数。"""
        return len(self.city_days.get(driver_id, {}).get(city, set()))

    def get_consecutive_worked_days(self, driver_id: str, current_day: int) -> int:
        """返回从昨天往回数的连续工作天数（不含完全休息日）。

        完全休息日（is_full_rest_day）会打断连续计数；仅 wait 的日子不算工作。
        """
        full_rest = self.get_full_rest_days(driver_id)
        count = 0
        for d in range(current_day - 1, 0, -1):
            if d in full_rest:
                break
            stats = self.daily_stats.get(driver_id, {}).get(d)
            if stats and stats.get("worked_today", False):
                count += 1
            else:
                break
        return count

    def get_order_count_today(self, driver_id: str, day: int) -> int:
        stats = self.daily_stats.get(driver_id, {}).get(day)
        if not stats:
            return 0
        return stats["order_count"]

    def get_today_stats(self, driver_id: str, day: int) -> dict[str, Any]:
        """返回当日统计摘要，供 state_summary 使用。"""
        stats = self.daily_stats.get(driver_id, {}).get(day)
        if not stats:
            return {
                "orders_taken": 0,
                "repositions": 0,
                "worked": False,
                "rest_periods": [],
                "max_continuous_rest_minutes": 0,
                "end_location": None,
                "end_hour": 0,
            }
        return {
            "orders_taken": stats.get("order_count", 0),
            "repositions": stats.get("repositions", 0),
            "worked": stats.get("worked_today", False),
            "rest_periods": stats.get("rest_periods", []),
            "max_continuous_rest_minutes": stats.get("max_continuous_rest", 0),
            "end_location": stats.get("end_location"),
            "end_hour": stats.get("end_hour", 0),
        }

    def get_compliance_snapshot(
        self, driver_id: str, day: int,
        total_days: int | None = None,
    ) -> dict[str, Any]:
        """返回合规状态快照：完全休息天数、今日连续休息是否达标等。"""
        rest_days = self.get_full_rest_days(driver_id)
        return {
            "full_rest_days_so_far": len(rest_days),
            "full_rest_days_list": sorted(rest_days),
            "days_worked_so_far": day - 1 - len([d for d in rest_days if d < day]),
            "consecutive_worked_days": self.get_consecutive_worked_days(driver_id, day),
        }


class RuleEngine:
    """硬约束检查 + 策略建议。"""

    def __init__(self, simulation_total_minutes: int = SIMULATION_TOTAL_MINUTES) -> None:
        self.tracker = DriverStateTracker()
        self._simulation_total_minutes = simulation_total_minutes
        self._total_days = simulation_total_minutes // (24 * 60)

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def evaluate(
        self,
        driver_id: str,
        sim_minutes: int,
        preferences: list[dict[str, Any]],
        recent_actions: list[dict[str, Any]],
        parsed_prefs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """综合评估：返回硬约束 + 强制动作 + 警告。

        Args:
            parsed_prefs: LLM 结构化解析的偏好（含 constraints 列表）。
                          若为 None 则回退到硬编码文本解析。
        """
        hour = get_hour_of_day(sim_minutes)
        day = get_day_of_month(sim_minutes)

        result: dict[str, Any] = {
            "forbidden_actions": [],
            "force_action": None,
            "force_params": None,
            "warnings": [],
            "night_restriction": None,
        }

        # —— 优先使用 LLM 结构化解析结果 ——
        if parsed_prefs and isinstance(parsed_prefs.get("constraints"), list):
            for c in parsed_prefs["constraints"]:
                ctype = c.get("type", "")

                if ctype == "night_restriction":
                    start_h = int(c.get("start_hour", 0))
                    end_h = int(c.get("end_hour", 0))
                    result["night_restriction"] = (start_h, end_h)
                    minute_of_hour = sim_minutes % 60

                    if _is_in_restricted_hours(hour, start_h, end_h):
                        result["forbidden_actions"].extend(["take_order", "reposition"])
                        wait_mins = _minutes_until_restriction_end(
                            sim_minutes, start_h, end_h,
                        )
                        # 窗口起始点补齐：若刚好在禁驶开始后几分钟才执行
                        # decide()（被上一步 wait 的 query 耗时耽搁），补齐到
                        # 窗口全长以上，避免 _eval_scheduled_rest_window 因差
                        # 1-2 分钟判违规（calc_monthly_income 要求合并 wait
                        # 覆盖整个禁驶窗口）。
                        window_len = ((end_h - start_h) % 24) * 60
                        if window_len <= 0:
                            window_len += 24 * 60
                        if hour == start_h and minute_of_hour < 15:
                            wait_mins = max(wait_mins, window_len + 10)
                        _set_force_if_longer(
                            result, wait_mins,
                            f"当前{hour:02d}:00处于夜间禁驶时段"
                            f"({start_h}:00-{end_h}:00)，强制休息",
                        )
                    else:
                        # 禁驶前预休：距禁驶开始 ≤ 120min 时，直接强制休息到
                        # 禁驶结束。扩大窗口避免 LLM 在禁驶前 1-2h 选到估算偏差
                        # 的 cargo（cost_time_minutes 误差 + 装货窗延迟偶超 90min 余量）
                        minutes_to_start = (
                            ((start_h - hour) % 24) * 60 - minute_of_hour
                        )
                        if 0 < minutes_to_start <= 120:
                            full_wait = (
                                minutes_to_start
                                + _minutes_until_restriction_end(
                                    sim_minutes + minutes_to_start,
                                    start_h, end_h,
                                )
                                + 5
                            )
                            _set_force_if_longer(
                                result, full_wait,
                                f"距禁驶({start_h}:00-{end_h}:00)还有"
                                f"{minutes_to_start}min，提前强制连续休息",
                            )

                elif ctype == "daily_rest":
                    daily_rest_hours = int(c.get("hours", 0))
                    required = daily_rest_hours * 60
                    rest_met = self.tracker.has_continuous_rest(driver_id, day, required)
                    should_force, force_minutes = self._should_force_daily_rest(
                        driver_id, sim_minutes, daily_rest_hours,
                    )
                    if should_force:
                        _set_force_if_longer(result, force_minutes,
                            f"距午夜不足{daily_rest_hours}h，今日连续休息仅"
                            f"{self.tracker.daily_stats.get(driver_id, {}).get(day, {}).get('max_continuous_rest', 0)}min"
                            f" < {required}min，强制休息{force_minutes}min"
                        )
                        result["forbidden_actions"].extend(["take_order", "reposition"])
                    elif not rest_met and hour >= 18:
                        result["warnings"].append(
                            f"今天还未满足连续休息{daily_rest_hours}小时要求，请尽快安排"
                        )

                elif ctype == "monthly_full_rest_days":
                    full_rest_needed = int(c.get("days", 0))
                    should_force, force_minutes = self._should_force_full_rest_day(
                        driver_id, sim_minutes, full_rest_needed,
                    )
                    if should_force:
                        _set_force_if_longer(result, force_minutes,
                            f"月底需{full_rest_needed}天整休，已完成"
                            f"{len(self.tracker.get_full_rest_days(driver_id))}天，"
                            f"密度触发，今日强制全天休息"
                        )
                    else:
                        rest_days = self.tracker.get_full_rest_days(driver_id)
                        if day > 20 and len(rest_days) < full_rest_needed:
                            result["warnings"].append(
                                f"月底临近，本月还需{full_rest_needed - len(rest_days)}天完全休息"
                                f"（已完成{len(rest_days)}天）"
                            )

                elif ctype == "home_by_time":
                    home_hour = int(c.get("hour", 23))
                    minutes_to_home = (home_hour - hour) * 60 - (sim_minutes % 60)
                    if minutes_to_home < 0:
                        minutes_to_home += 24 * 60
                    # 距回家 ≤ 60min → 禁止新动作，强制休息到次日早上
                    if 0 < minutes_to_home <= 60:
                        result["forbidden_actions"].extend(["take_order", "reposition"])
                        # 休息到次日 08:00 确保不违规
                        next_morning = (24 - hour) * 60 - (sim_minutes % 60) + 8 * 60
                        _set_force_if_longer(result, max(60, next_morning),
                            f"距{home_hour}:00回家不足1h，禁止接单/空驶，强制休息至明早"
                        )
                    elif hour >= home_hour:
                        # 已过回家时间 → 强制休息
                        morning_minutes = (24 - hour + 8) * 60 - (sim_minutes % 60)
                        _set_force_if_longer(result, max(60, morning_minutes),
                            f"已超{home_hour}:00回家时间，强制休息至明早8点"
                        )
                        result["forbidden_actions"].extend(["take_order", "reposition"])
                    elif hour >= home_hour - 3:
                        result["warnings"].append(
                            f"需要在{home_hour}:00前回家（距截止还有{minutes_to_home}min）"
                        )
                        # 距回家 ≤ 2h → 禁止接耗时长的货源，但不完全禁止
                        if hour >= home_hour - 2:
                            result["forbidden_actions"].extend(["reposition"])
                    elif hour >= home_hour - 4:
                        result["warnings"].append(f"需要在{home_hour}:00前回家")

                elif ctype == "max_consecutive_work_days":
                    max_consec = int(c.get("days", 7))
                    consec = self.tracker.get_consecutive_worked_days(driver_id, day)
                    if consec >= max_consec:
                        result["forbidden_actions"].extend(["take_order", "reposition"])
                        if hour >= 18 or hour <= 3:
                            minutes_to_midnight = (24 - hour) * 60 - (sim_minutes % 60)
                            _set_force_if_longer(result, minutes_to_midnight + 24 * 60,
                                f"已连续工作{consec}天≥上限{max_consec}天，今日强制全天休息"
                            )
                        else:
                            result["warnings"].append(
                                f"已连续工作{consec}天≥上限{max_consec}天，今日禁止接单/空驶"
                            )
                    elif consec >= max_consec - 1 and hour >= 18:
                        result["warnings"].append(
                            f"已连续工作{consec}天，距上限{max_consec}天仅差1天，建议尽快安排休息"
                        )

                elif ctype == "city_target_days":
                    city = c.get("city", "")
                    min_days = int(c.get("min_days", 0))
                    if city and min_days > 0:
                        result["warnings"].append(
                            f"月度目标: 至少{min_days}天在{city}有装货/卸货"
                        )

                elif ctype == "unknown":
                    raw = c.get("raw_text", c.get("description", ""))
                    result["warnings"].append(
                        f"未识别类型偏好(需LLM自行理解): {raw}"
                    )

            # LLM 解析可能遗漏关键约束类型（非确定性），硬编码兜底补充
            self._fill_missing_constraints(result, preferences, driver_id, sim_minutes)
            return result

        # —— 回退：LLM 解析不可用，使用硬编码文本解析 ——
        for pref in preferences:
            content = pref.get("content", "") if isinstance(pref, dict) else str(pref)

            # ---- 夜间禁驶 ----
            night = self._parse_night_restriction(content)
            if night:
                result["night_restriction"] = night
                start_h, end_h = night
                minute_of_hour = sim_minutes % 60
                if _is_in_restricted_hours(hour, start_h, end_h):
                    result["forbidden_actions"].extend(["take_order", "reposition"])
                    wait_mins = _minutes_until_restriction_end(
                        sim_minutes, start_h, end_h,
                    )
                    window_len = ((end_h - start_h) % 24) * 60
                    if window_len <= 0:
                        window_len += 24 * 60
                    if hour == start_h and minute_of_hour < 15:
                        wait_mins = max(wait_mins, window_len + 10)
                    _set_force_if_longer(
                        result, wait_mins,
                        f"当前{hour:02d}:00处于夜间禁驶时段"
                        f"({start_h}:00-{end_h}:00)，强制休息",
                    )
                else:
                    minutes_to_start = (
                        ((start_h - hour) % 24) * 60 - minute_of_hour
                    )
                    if 0 < minutes_to_start <= 120:
                        full_wait = (
                            minutes_to_start
                            + _minutes_until_restriction_end(
                                sim_minutes + minutes_to_start,
                                start_h, end_h,
                            )
                            + 5
                        )
                        _set_force_if_longer(
                            result, full_wait,
                            f"距禁驶({start_h}:00-{end_h}:00)还有"
                            f"{minutes_to_start}min，提前强制连续休息",
                        )

            # ---- 每日连续休息要求 ----
            daily_rest_hours = _parse_daily_rest(content)
            if daily_rest_hours:
                required = daily_rest_hours * 60
                rest_met = self.tracker.has_continuous_rest(driver_id, day, required)

                should_force, force_minutes = self._should_force_daily_rest(
                    driver_id, sim_minutes, daily_rest_hours
                )
                if should_force:
                    _set_force_if_longer(result, force_minutes,
                        f"距午夜不足{daily_rest_hours}h，今日连续休息仅"
                        f"{self.tracker.daily_stats.get(driver_id, {}).get(day, {}).get('max_continuous_rest', 0)}min"
                        f" < {required}min，强制休息{force_minutes}min"
                    )
                    result["forbidden_actions"].extend(["take_order", "reposition"])
                elif not rest_met and hour >= 18:
                    result["warnings"].append(
                        f"今天还未满足连续休息{daily_rest_hours}小时要求，请尽快安排"
                    )

            # ---- 每月完全休息天数（密度触发） ----
            full_rest_needed = _parse_full_rest_days(content)
            if full_rest_needed:
                should_force, force_minutes = self._should_force_full_rest_day(
                    driver_id, sim_minutes, full_rest_needed
                )
                if should_force:
                    _set_force_if_longer(result, force_minutes,
                        f"月底需{full_rest_needed}天整休，已完成"
                        f"{len(self.tracker.get_full_rest_days(driver_id))}天，"
                        f"密度触发，今日强制全天休息"
                    )
                else:
                    rest_days = self.tracker.get_full_rest_days(driver_id)
                    if day > 20 and len(rest_days) < full_rest_needed:
                        result["warnings"].append(
                            f"月底临近，本月还需{full_rest_needed - len(rest_days)}天完全休息"
                            f"（已完成{len(rest_days)}天）"
                        )

            # ---- 某时间前回家 ----
            home_hour = _parse_home_by_time(content)
            if home_hour is not None:
                minutes_to_home = (home_hour - hour) * 60 - (sim_minutes % 60)
                if minutes_to_home < 0:
                    minutes_to_home += 24 * 60
                if 0 < minutes_to_home <= 60:
                    result["forbidden_actions"].extend(["take_order", "reposition"])
                    next_morning = (24 - hour) * 60 - (sim_minutes % 60) + 8 * 60
                    _set_force_if_longer(result, max(60, next_morning),
                        f"距{home_hour}:00回家不足1h，禁止接单/空驶，强制休息至明早"
                    )
                elif hour >= home_hour:
                    morning_minutes = (24 - hour + 8) * 60 - (sim_minutes % 60)
                    _set_force_if_longer(result, max(60, morning_minutes),
                        f"已超{home_hour}:00回家时间，强制休息至明早8点"
                    )
                    result["forbidden_actions"].extend(["take_order", "reposition"])
                elif hour >= home_hour - 3:
                    result["warnings"].append(
                        f"需要在{home_hour}:00前回家（距截止还有{minutes_to_home}min）"
                    )
                    if hour >= home_hour - 2:
                        result["forbidden_actions"].extend(["reposition"])
                elif hour >= home_hour - 4:
                    result["warnings"].append(f"需要在{home_hour}:00前回家")

            # ---- 最长连续工作天数 ----
            max_consec = _parse_max_consecutive_work_days(content)
            if max_consec is not None:
                consec = self.tracker.get_consecutive_worked_days(driver_id, day)
                if consec >= max_consec:
                    result["forbidden_actions"].extend(["take_order", "reposition"])
                    if hour >= 18 or hour <= 3:
                        minutes_to_midnight = (24 - hour) * 60 - (sim_minutes % 60)
                        _set_force_if_longer(result, minutes_to_midnight + 24 * 60,
                            f"已连续工作{consec}天≥上限{max_consec}天，今日强制全天休息"
                        )
                    else:
                        result["warnings"].append(
                            f"已连续工作{consec}天≥上限{max_consec}天，今日禁止接单/空驶"
                        )
                elif consec >= max_consec - 1 and hour >= 18:
                    result["warnings"].append(
                        f"已连续工作{consec}天，距上限{max_consec}天仅差1天，建议尽快安排休息"
                    )

        return result

    def _fill_missing_constraints(
        self,
        result: dict[str, Any],
        preferences: list[dict[str, Any]],
        driver_id: str,
        sim_minutes: int,
    ) -> None:
        """LLM 解析可能遗漏关键约束类型（非确定性），硬编码兜底补充。

        仅补充 result 中缺失的约束类型（night_restriction / daily_rest /
        monthly_full_rest_days），不覆盖 LLM 已解析的值。
        """
        hour = get_hour_of_day(sim_minutes)
        minute_of_hour = sim_minutes % 60

        for pref in preferences:
            content = pref.get("content", "") if isinstance(pref, dict) else str(pref)

            # 夜间禁驶：LLM 漏了就用硬编码补
            if result.get("night_restriction") is None:
                night = self._parse_night_restriction(content)
                if night:
                    result["night_restriction"] = night
                    start_h, end_h = night
                    if _is_in_restricted_hours(hour, start_h, end_h):
                        result["forbidden_actions"].extend(["take_order", "reposition"])
                        wait_mins = _minutes_until_restriction_end(
                            sim_minutes, start_h, end_h,
                        )
                        window_len = ((end_h - start_h) % 24) * 60
                        if window_len <= 0:
                            window_len += 24 * 60
                        if hour == start_h and minute_of_hour < 15:
                            wait_mins = max(wait_mins, window_len + 10)
                        _set_force_if_longer(
                            result, wait_mins,
                            f"[hc-fill] 当前{hour:02d}:00处于夜间禁驶时段"
                            f"({start_h}:00-{end_h}:00)，强制休息",
                        )
                    else:
                        minutes_to_start = (
                            ((start_h - hour) % 24) * 60 - minute_of_hour
                        )
                        if 0 < minutes_to_start <= 120:
                            full_wait = (
                                minutes_to_start
                                + _minutes_until_restriction_end(
                                    sim_minutes + minutes_to_start,
                                    start_h, end_h,
                                )
                                + 5
                            )
                            _set_force_if_longer(
                                result, full_wait,
                                f"[hc-fill] 距禁驶({start_h}:00-{end_h}:00)还有"
                                f"{minutes_to_start}min，提前强制连续休息",
                            )

        # 每日休息：LLM 漏了就用硬编码补（仅 force，不重复设置 forbidden）
        for pref in preferences:
            content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
            daily_rest_hours = _parse_daily_rest(content)
            if daily_rest_hours:
                required = daily_rest_hours * 60
                day = get_day_of_month(sim_minutes)
                rest_met = self.tracker.has_continuous_rest(driver_id, day, required)
                if not rest_met:
                    should_force, force_minutes = self._should_force_daily_rest(
                        driver_id, sim_minutes, daily_rest_hours,
                    )
                    if should_force:
                        _set_force_if_longer(result, force_minutes,
                            f"[hc-fill] 距午夜不足{daily_rest_hours}h，强制休息{force_minutes}min"
                        )
                        result["forbidden_actions"].extend(["take_order", "reposition"])
                break

        # 整月休息：LLM 漏了就用硬编码补
        for pref in preferences:
            content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
            full_rest_needed = _parse_full_rest_days(content)
            if full_rest_needed:
                should_force, force_minutes = self._should_force_full_rest_day(
                    driver_id, sim_minutes, full_rest_needed,
                )
                if should_force:
                    _set_force_if_longer(result, force_minutes,
                        f"[hc-fill] 月底需{full_rest_needed}天整休，密度触发"
                    )
                break

    def should_rest(
        self,
        sim_minutes: int,
        cargo_count: int,
        force_action: str | None,
        night_restriction: tuple[int, int] | None = None,
        scored_items: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, int]:
        """启发式判断是否应该休息（仅在无强制动作时调用）。

        有 scored_items 时用货源质量（好货占比）替代 cargo_count 绝对阈值。

        Step 7 增强：禁驶时段前预休逻辑。若当前接近禁驶开始且货源不足，
        提前休息到禁驶结束，避免接单后运输跨入禁驶时段。
        """
        if force_action is not None:
            return False, 0

        hour = get_hour_of_day(sim_minutes)
        minute = sim_minutes % 60

        # 若有 scored_items，用质量感知的好货数替代 raw count
        if scored_items is not None:
            good_count = _count_good_cargo(scored_items)
            total = len(scored_items)
        else:
            good_count = cargo_count
            total = cargo_count

        # 深夜(0-5点) + 货源少 → 休息至天亮
        if 0 <= hour < 5 and good_count < max(3, total // 10):
            return True, max(60, (6 - hour) * 60 - minute)

        # 禁驶时段前预休（Step 7）：若禁驶即将开始且货源少，提前休息
        if night_restriction:
            start_h, end_h = night_restriction
            # 计算到禁驶开始的分钟数
            if start_h > hour:
                minutes_to_restriction = (start_h - hour) * 60 - minute
            else:
                minutes_to_restriction = (24 - hour + start_h) * 60 - minute
            # 若距禁驶开始 ≤ 2h 且货源不足 → 提前休息到禁驶结束
            if 0 < minutes_to_restriction <= 120 and good_count < max(3, total // 10):
                rest_minutes = minutes_to_restriction + _minutes_until_restriction_end(
                    # 计算禁驶开始时刻的 sim_minutes
                    sim_minutes + minutes_to_restriction,
                    start_h, end_h,
                )
                return True, rest_minutes

        # 深夜(23点后) + 货源极少 → 长时间休息
        if hour >= 23 and good_count < max(2, total // 10):
            return True, max(60, (24 - hour + 6) * 60 - minute)

        return False, 0

    def should_reposition(
        self,
        sim_minutes: int,
        cargo_items: list[dict[str, Any]],
        force_action: str | None,
        night_restriction: tuple[int, int] | None,
        target_override: dict[str, Any] | None = None,
        recent_actions: list[dict[str, Any]] | None = None,
        current_lat: float = 0.0,
        current_lng: float = 0.0,
        scored_items: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, dict[str, float] | None]:
        """判断是否应该空驶换区。

        Args:
            target_override: 由 find_best_reposition_target() 产出的智能目标。
            recent_actions: 最近几步动作，用于防止空驶循环。
            current_lat/lng: 司机当前位置，用于最小距离检查。
            scored_items: 已打分排序的货源列表。若提供则用综合得分定义"好货源"；
                          否则回退到旧逻辑（price > 2000 and pickup < 50）。
        """
        if force_action is not None:
            return False, None
        if not cargo_items:
            return False, None

        hour = get_hour_of_day(sim_minutes)

        # 夜间或禁驶时段不空驶
        if hour >= 23 or hour < 5:
            return False, None
        if night_restriction:
            start_h, end_h = night_restriction
            if _is_in_restricted_hours(hour, start_h, end_h):
                return False, None

        if not (6 <= hour <= 20):
            return False, None

        # 评估当前区域货源质量：优先用 scored_items 的综合打分，否则回退旧逻辑
        if scored_items is not None and len(scored_items) >= 5:
            good_count = _count_good_cargo(scored_items)
            # "足够" = 好货源数 ≥ max(3, total × 10%) —— 自适应比例
            if good_count >= max(3, len(scored_items) // 10):
                return False, None  # 货源充足，不需要换区
        else:
            # 回退：好货源 = price > 2000 且 pickup < 50km
            good_cargo = [
                c for c in cargo_items[:30]
                if c.get("cargo", {}).get("price", 0) > 2000
                and c.get("distance_km", 999) < 50
            ]
            if len(good_cargo) >= 3:
                return False, None  # 货源充足，不需要换区

        if len(cargo_items) < 5:
            return False, None

        # 防循环：若上一步已是空驶，本次不连续触发
        if recent_actions:
            last_action = recent_actions[-1].get("action") if recent_actions else None
            if last_action == "reposition":
                return False, None

        # 优先使用智能目标
        if target_override:
            confidence = target_override.get("confidence", 0)
            dist_km = target_override.get("dist_km", 0)
            if confidence >= 0.45 and dist_km >= 10.0:
                return True, {
                    "latitude": target_override["latitude"],
                    "longitude": target_override["longitude"],
                }

        # 退化：取前30条货源起点平均值作为目标
        sample = cargo_items[:30]
        avg_lat = sum(
            c.get("cargo", {}).get("start", {}).get("lat", 0) for c in sample
        ) / len(sample)
        avg_lng = sum(
            c.get("cargo", {}).get("start", {}).get("lng", 0) for c in sample
        ) / len(sample)

        # 最小距离检查：用平面近似，1°≈111km
        dlat = (avg_lat - current_lat) * 111.32
        dlng = (avg_lng - current_lng) * 111.32 * 0.93  # cos(22°) 广东纬度近似
        est_dist = (dlat * dlat + dlng * dlng) ** 0.5
        if est_dist < 10.0:
            return False, None

        return True, {"latitude": round(avg_lat, 5), "longitude": round(avg_lng, 5)}

    # ------------------------------------------------------------------
    # Step 7 第2层：临界点强制动作
    # ------------------------------------------------------------------

    def _should_force_daily_rest(
        self, driver_id: str, sim_minutes: int, rest_hours: int
    ) -> tuple[bool, int]:
        """日常休息的强制策略。

        原则：优先满足规则（少赚 > 吃罚单），但已注定违规时不追加浪费。
        - 凌晨扩展：刚睡了一大段但差一点达标 → 补满它，今天一整天就自由了
        - 提前锁定：下午2点后还没完成休息 → 若时间充裕则强制锁定额度
        - 截止线：剩余时间刚好够 → force，当天内完成
        - 已注定违规：剩余 < 所需 → 不 force，让司机继续赚钱冲抵罚分
          （cargo filter 会阻止接任何当天完单的货，司机只剩 wait/reposition）
        """
        required = rest_hours * 60
        day = get_day_of_month(sim_minutes)
        hour = get_hour_of_day(sim_minutes)
        minute = sim_minutes % 60
        minutes_left = (24 - hour) * 60 - minute

        if self.tracker.has_continuous_rest(driver_id, day, required):
            return False, 0

        stats = self.tracker.daily_stats.get(driver_id, {}).get(day, {})
        rest_periods = stats.get("rest_periods", [])
        max_cont = stats.get("max_continuous_rest", 0)

        # ① 大段休息接近达标（≥ 要求的一半，差 ≤ 2h）→ 补满
        #    无论什么时间，补满后今天剩余时间就自由了
        if max_cont >= required * 0.4:
            gap = required - max_cont
            if 0 < gap <= 120:
                return True, gap

        # ② 提前锁定：中午12点后还没完成休息，且剩余时间充裕 → 强制锁定额度
        #    防止 LLM 再接一单导致 ③截止线 来不及触发就滑入 ④已注定
        if hour >= 12 and minutes_left >= required + 30:
            return True, required

        # ③ 截止线：剩余时间刚好够塞进一次完整休息
        if minutes_left <= required:
            if minutes_left >= required - 30:
                return True, required
            # ④ 已注定违规：不 force，让司机工作冲抵罚分
            #    cargo filter 已阻止任何"接了就没法休息"的货源
            return False, 0

        # ⑤ 碎片等待：≥3 段短休息，合并为一次长的
        if len(rest_periods) >= 3 and max_cont < required and hour >= 12:
            return True, required

        return False, 0

    def _should_force_full_rest_day(
        self, driver_id: str, sim_minutes: int, needed_days: int
    ) -> tuple[bool, int]:
        """密度触发：主动安排明天的整日休息（四级批量版）。

        核心设计：
        - wait 持续到「后天 00:00 + (batch_days-1) × 24h」
        - ③ 标准单次 增加 remaining <= need*7 约束：避免月初过早触发导致
          density 骤降后长期低于阈值，而司机轨迹尚未建立稳定节奏

        四级批量机制：
        ① 紧急全量：density > 15%，全天任意时刻，一次性批完所有剩余
        ② 中频双批：density > 10%，窗口 18:00-05:00，一次批 min(need,2)
        ③ 标准单次：density > 7%，窗口 18:00-05:00，且时间不足以等②（remaining <= need*7）
        ④ 保底全量：remaining_days <= need * 2，全天任意时刻，一次性批完所有剩余
        """
        day = get_day_of_month(sim_minutes)
        hour = get_hour_of_day(sim_minutes)
        minute = sim_minutes % 60
        remaining_days = self._total_days - day + 1
        minutes_to_midnight = (24 - hour) * 60 - minute

        rest_days = self.tracker.get_full_rest_days(driver_id)
        already_rest = len(rest_days)

        if already_rest >= needed_days:
            return False, 0

        need = needed_days - already_rest
        density = need / max(remaining_days, 1)
        in_window = (hour >= 18 or hour <= 5)

        # ① 紧急全量：density > 15%，全天任意时刻，所有剩余一次批完
        if density > 0.15:
            return True, minutes_to_midnight + need * 24 * 60

        # ② 中频双批：density > 10%，窗口内一次批 min(need, 2) 个
        if density > 0.10 and in_window:
            batch = min(need, 2)
            return True, minutes_to_midnight + batch * 24 * 60

        # ③ 标准单次：density > 5%，窗口内，但仅当时间不足以等待②时触发
        #   remaining <= need*7 确保不会在月初过早触发导致 density 暴跌
        if density > 0.07 and in_window and remaining_days <= need * 7:
            return True, minutes_to_midnight + 24 * 60

        # ④ 保底全量：剩余天数已经不足以提供可靠触发窗口，任意时刻全量
        if remaining_days <= need * 2:
            return True, minutes_to_midnight + need * 24 * 60

        return False, 0

    # ------------------------------------------------------------------
    # 货源时间过滤
    # ------------------------------------------------------------------

    def filter_cargo_by_restriction(
        self,
        sim_minutes: int,
        cargo_items: list[dict[str, Any]],
        night_restriction: tuple[int, int] | None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """过滤掉接单后会在禁驶时段内执行运输的货源。

        与 filter_viable_cargo 一致，考虑装货窗等待时间。否则 cargo 可能在
        装货地等到凌晨才发车，实际完单时间远超 cost_time_minutes。

        Returns:
            (保留的货源列表, 被过滤的 cargo_id 列表)
        """
        if night_restriction is None:
            return cargo_items, []

        start_h, end_h = night_restriction
        kept: list[dict[str, Any]] = []
        filtered: list[str] = []

        for item in cargo_items:
            cargo = item.get("cargo", {})
            pickup_km = item.get("distance_km", 0)
            cost_time_minutes = cargo.get("cost_time_minutes", 0)
            pickup_minutes = max(1, int((pickup_km / 60.0) * 60 + 0.999)) if pickup_km > 0.001 else 0

            action_start = sim_minutes
            arrival = sim_minutes + pickup_minutes

            # 考虑装货窗等待时间（与 filter_viable_cargo 保持一致）
            ready_time = arrival
            load_time = cargo.get("load_time")
            if load_time and isinstance(load_time, list) and len(load_time) == 2:
                try:
                    window_start = _wall_time_str_to_sim_minutes(str(load_time[0]))
                    if ready_time < window_start:
                        ready_time = window_start
                except (ValueError, TypeError):
                    pass

            action_end = ready_time + cost_time_minutes

            if action_overlaps_restricted_hours(action_start, action_end, start_h, end_h, margin_minutes=120):
                filtered.append(str(cargo.get("cargo_id", "")))
            else:
                kept.append(item)

        return kept, filtered

    # ------------------------------------------------------------------
    # Step 7 第1层：偏好黑名单过滤
    # ------------------------------------------------------------------

    @staticmethod
    def filter_cargo_by_preferences(
        cargo_items: list[dict[str, Any]],
        preferences: list[dict[str, Any]],
        sim_minutes: int,
        parsed_prefs: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """根据偏好黑名单过滤货源。与 filter_cargo_by_restriction 互补。

        优先使用 LLM 结构化解析的约束列表（parsed_prefs），否则回退到
        硬编码文本关键词匹配。

        Returns:
            (保留的货源, [{item, reason}, ...])
        """
        current_day = get_day_of_month(sim_minutes)
        kept: list[dict[str, Any]] = []
        filtered: list[dict[str, Any]] = []

        # —— 优先使用 LLM 结构化解析 ——
        if parsed_prefs and isinstance(parsed_prefs.get("constraints"), list):
            banned_cargo_kw: list[str] = []
            city_ban_rules: list[dict[str, Any]] = []  # [{cities, date_start, date_end}]
            max_pickup: float | None = None
            city_targets: list[dict[str, Any]] = []  # [{city, min_days, match}]
            home_hour: int | None = None

            for c in parsed_prefs["constraints"]:
                ctype = c.get("type", "")
                if ctype == "cargo_type_ban":
                    banned_cargo_kw.extend(c.get("keywords", []))
                elif ctype == "city_ban":
                    city_ban_rules.append({
                        "cities": c.get("cities", []),
                        "date_start": c.get("date_start"),
                        "date_end": c.get("date_end"),
                    })
                elif ctype == "max_pickup_km":
                    km = c.get("km")
                    if km is not None:
                        max_pickup = min(max_pickup, float(km)) if max_pickup is not None else float(km)
                elif ctype == "city_target_days":
                    city_targets.append({
                        "city": c.get("city", ""),
                        "min_days": c.get("min_days", 0),
                        "match": c.get("match", "either"),
                    })
                elif ctype == "home_by_time":
                    home_hour = int(c.get("hour", 23))

            for item in cargo_items:
                cargo = item.get("cargo", {})
                cargo_name = cargo.get("cargo_name", "")
                start_city = cargo.get("start", {}).get("city", "")
                end_city = cargo.get("end", {}).get("city", "")
                pickup_km = item.get("distance_km", 0)
                skip_reason: str | None = None

                # a) 货物类型黑名单
                if banned_cargo_kw and not skip_reason:
                    for kw in banned_cargo_kw:
                        if kw in cargo_name:
                            skip_reason = f"cargo_type_banned:{kw}"
                            break

                # b) 城市/区域黑名单（带日期条件）
                if city_ban_rules and not skip_reason:
                    for rule in city_ban_rules:
                        date_active = (
                            rule["date_start"] is None
                            or (rule["date_start"] <= current_day <= (rule["date_end"] or 31))
                        )
                        if date_active:
                            for city in rule["cities"]:
                                if city in start_city or city in end_city:
                                    skip_reason = f"city_banned:{city}"
                                    break
                        if skip_reason:
                            break

                # c) 空驶距离上限
                if max_pickup is not None and not skip_reason:
                    if pickup_km > max_pickup:
                        skip_reason = f"pickup_too_far:{pickup_km:.0f}>{max_pickup:.0f}"

                # d) 回家时间：距截止≤3h且货源完单超过回家时间→过滤
                if home_hour is not None and not skip_reason:
                    current_hour = get_hour_of_day(sim_minutes)
                    if current_hour >= home_hour - 3:
                        # 估算货源完成时间
                        cargo_end = _estimate_cargo_end_minute(
                            sim_minutes, item,
                            int(cargo.get("cost_time_minutes", 0)),
                        )
                        end_hour = get_hour_of_day(cargo_end)
                        end_day = get_day_of_month(cargo_end)
                        # 如果完单在当天且超过回家时间 → 过滤
                        if end_day == current_day and end_hour >= home_hour:
                            skip_reason = f"home_deadline:ends_{end_hour}:00>={home_hour}:00"
                        # 如果完单跨天 → 确定错过回家时间 → 过滤
                        elif end_day > current_day:
                            skip_reason = f"home_deadline:crosses_midnight"

                if skip_reason:
                    filtered.append({"item": item, "reason": skip_reason})
                else:
                    kept.append(item)

            return kept, filtered

        # —— 回退：硬编码文本关键词匹配 ——
        pref_rules: list[dict[str, Any]] = []
        fallback_home_hour: int | None = None
        for pref in preferences:
            content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
            pref_rules.append({
                "cargo_kw": _extract_cargo_type_blacklist(content),
                "cities": _extract_city_blacklist(content),
                "max_km": _extract_max_pickup_km(content),
                "date_range": _extract_date_condition(content),
            })
            if fallback_home_hour is None:
                fallback_home_hour = _parse_home_by_time(content)

        for item in cargo_items:
            cargo = item.get("cargo", {})
            cargo_name = cargo.get("cargo_name", "")
            start_city = cargo.get("start", {}).get("city", "")
            end_city = cargo.get("end", {}).get("city", "")
            pickup_km = item.get("distance_km", 0)

            skip_reason: str | None = None

            for rule in pref_rules:
                if rule["cargo_kw"] and not skip_reason:
                    for kw in rule["cargo_kw"]:
                        if kw in cargo_name:
                            skip_reason = f"cargo_type_banned:{kw}"
                            break

                if rule["cities"] and not skip_reason:
                    date_active = (
                        rule["date_range"] is None
                        or (rule["date_range"][0] <= current_day <= rule["date_range"][1])
                    )
                    if date_active:
                        for city in rule["cities"]:
                            if city in start_city or city in end_city:
                                skip_reason = f"city_banned:{city}"
                                break

                if rule["max_km"] is not None and not skip_reason:
                    if pickup_km > rule["max_km"]:
                        skip_reason = f"pickup_too_far:{pickup_km:.0f}>{rule['max_km']:.0f}"

                if skip_reason:
                    break

            # d) 回家时间过滤（回退路径）
            if fallback_home_hour is not None and not skip_reason:
                current_hour = get_hour_of_day(sim_minutes)
                if current_hour >= fallback_home_hour - 3:
                    cargo_end = _estimate_cargo_end_minute(
                        sim_minutes, item,
                        int(cargo.get("cost_time_minutes", 0)),
                    )
                    end_hour = get_hour_of_day(cargo_end)
                    end_day = get_day_of_month(cargo_end)
                    if end_day == current_day and end_hour >= fallback_home_hour:
                        skip_reason = f"home_deadline:ends_{end_hour}:00>={fallback_home_hour}:00"
                    elif end_day > current_day:
                        skip_reason = f"home_deadline:crosses_midnight"

            if skip_reason:
                filtered.append({"item": item, "reason": skip_reason})
            else:
                kept.append(item)

        return kept, filtered

    # ------------------------------------------------------------------
    # 偏好模式解析（委托给模块级泛化函数）
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_night_restriction(content: str) -> tuple[int, int] | None:
        return _parse_night_restriction(content)


# ══════════════════════════════════════════════════════════════════════
# 泛化硬编码偏好提取（模块级，确定性，与 LLM 解析互补）
# ══════════════════════════════════════════════════════════════════════

# --- 中文数字映射 ---
_CN_DIGIT_MAP: dict[str, int] = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "十一": 11,
    "十二": 12, "十三": 13, "十四": 14, "十五": 15, "十六": 16,
    "十七": 17, "十八": 18, "十九": 19, "二十": 20, "二十一": 21,
    "二十二": 22, "二十三": 23, "二十四": 24,
}

_HOUR_CN = "|".join(sorted(_CN_DIGIT_MAP.keys(), key=len, reverse=True))


def _parse_night_restriction(content: str) -> tuple[int, int] | None:
    """泛化解析夜间禁驶/休息规则。支持的表述：
    - "零点以后到早上六点", "0点以后到早上6点", "00:00到06:00"
    - "23:00-04:00 不接单不空驶", "晚上十一点到次日早上四点"
    - "23:00...次日...08:00", "晚上11点以后到第二天8点"

    守卫条件：必须包含夜间/休息语义关键词，避免将"00:00~24:00"等
    整日时间范围误识别为夜间禁驶。
    """
    # 守卫：必须有"禁驶/不接单/不跑/休息/睡觉/停着/熄火"等语义
    night_kw = [
        "禁驶", "不接单", "不接活", "不接", "不空驶", "不跑", "不跑车", "不动车",
        "休息", "睡觉", "睡得", "停着", "熄火", "停车",
        "打烊", "不出工", "不拉活", "停摆", "歇业", "收工",
        "不跑运输", "禁止行驶", "禁行", "不准跑", "不准出车",
        "歇脚", "停工", "不营运", "不运营", "不出勤", "不能出车",
        "不能开", "不准开", "不跑活", "挂车休息", "强制歇",
        "不送货", "不出车", "不拉货", "不运货", "停运",
        "熬不住", "撑不住", "扛不住",
        "停够", "不能跑车", "不能开车",
    ]
    if not any(kw in content for kw in night_kw):
        return None

    # 模式1：通用 HH:MM[-到至]次日?HH:MM
    m = re.search(r"(\d{1,2}):00\s*[-到至~]\s*(?:次日|第二天|明天|早上)?\s*(\d{1,2}):00", content)
    if m:
        return (int(m.group(1)), int(m.group(2)))

    # 模式2：中文时间表述 "(晚上/凌晨)?X点(以后)?...到...(次日/第二天/早上)?Y点"
    m = re.search(
        rf"(?:晚上|凌晨|夜里|半夜|中午|下午|傍晚|清晨|早晨|上午|夜间|晚间)?({_HOUR_CN})点(?:以后|开始|起)?\s*[,，]?\s*(?:到|至|~|-)\s*"
        rf"(?:次日|第二天|明天|后天)?\s*"
        rf"(?:早上|上午|凌晨|早晨|清晨|下午|傍晚|晚上|中午)?\s*"
        rf"({_HOUR_CN})点",
        content,
    )
    if m and m.group(1) in _CN_DIGIT_MAP and m.group(2) in _CN_DIGIT_MAP:
        return (_CN_DIGIT_MAP[m.group(1)], _CN_DIGIT_MAP[m.group(2)])

    # 模式3：阿拉伯数字 "23点...到...6点"
    m = re.search(
        r"(?:晚上|夜里|凌晨|半夜|中午|下午|傍晚|清晨|早晨|上午|夜间|晚间)?(\d{1,2})点(?:以后|开始|起)?\s*[,，]?\s*(?:到|至|~|-)\s*"
        r"(?:次日|第二天|明天|后天)?\s*"
        r"(?:早上|上午|凌晨|早晨|清晨|下午|傍晚|晚上|中午)?\s*"
        r"(\d{1,2})点",
        content,
    )
    if m:
        return (int(m.group(1)), int(m.group(2)))

    # 模式4：通用中文数字小时范围（兜底，处理模式1-3未覆盖的表述）
    # 如 "零点以后到早上五点" → (0,5)、"零时到六时" → (0,6)
    m = re.search(
        rf"(?:零点|0点|零时|({_HOUR_CN})点|(\d{{1,2}})点)"
        rf"(?:以后|开始|起)?\s*[,，]?\s*(?:到|至|~|-)\s*"
        rf"(?:次日|第二天|明天|早上|上午|凌晨|早晨)?\s*"
        rf"(?:({_HOUR_CN})点|(\d{{1,2}})点)",
        content,
    )
    if m:
        start_h = None
        end_h = None
        if "零点" in content[:m.end()] or "0点" in content[:m.end()] or "零时" in content[:m.end()]:
            start_h = 0
        elif m.group(1) and m.group(1) in _CN_DIGIT_MAP:
            start_h = _CN_DIGIT_MAP[m.group(1)]
        elif m.group(2):
            start_h = int(m.group(2))
        if m.group(3) and m.group(3) in _CN_DIGIT_MAP:
            end_h = _CN_DIGIT_MAP[m.group(3)]
        elif m.group(4):
            end_h = int(m.group(4))
        if start_h is not None and end_h is not None:
            return (start_h, end_h)

    return None


def _parse_daily_rest(content: str) -> int | None:
    """泛化解析每日连续休息要求。支持的表述：
    - "每天至少连续休息8小时", "每日至少连续停车熄火休息满8小时"
    - "天天至少歇8个钟", "日日至少连续休8h"
    - "一日内须至少歇8h", "每24小时休息不少于8h", "当日休满8小时"
    """
    if not re.search(r"每天|每日|天天|日日|每一天|一日内?|每24小时|每24个钟|当日|单日",
                     content):
        # "一天"/"一日" 仅当紧邻休息语义词时才视为每日约束（排除"少一天罚2000"等数量词用法）
        m_day = re.search(r"(?:一天|一日)\s*(?:必须|至少|要|得|须|应当|应该|得保证|内)(?:休息|歇|停|睡|卧)", content)
        if not m_day and not re.search(r"每\s*(?:一?\s*)?(?:天|日)\s*(?:必须|至少|要|都|均)", content):
            return None
    if not re.search(r"休息|熄火|停车|歇|休|卧|睡|停驶|不低于|不少于|必须满|至少|必须停|须停|必须歇|须歇|强制休",
                     content):
        return None

    # 阿拉伯数字：匹配"至少X小时"、"不少于X小时"、"X小时"
    m = re.search(r"(?:至少|不少于|不低于|必须满|满|≥|>=)\s*(\d+)\s*小?时", content)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)\s*小?时", content)
    if m:
        val = int(m.group(1))
        if 3 <= val <= 24:
            return val

    # 中文数字
    for cn, num in sorted(_CN_DIGIT_MAP.items(), key=lambda x: -len(x[0])):
        if cn in content and num >= 3:
            return num
    return None


def _parse_full_rest_days(content: str) -> int | None:
    """泛化解析每月完全休息天数。支持的表述：
    - "不出车", "完全歇着", "停驶", "整天", "不跑车", "不出勤"
    - "休息日", "保养", "检修", "完全不动", "不接单", "一整天"
    - "月休X天", "挂车不跑", "强制待命", "不运营", "歇业日"
    """
    rest_kw = [
        "不出车", "完全歇着", "停驶", "整天", "整日", "不跑车",
        "不出勤", "休息日", "保养", "检修", "完全不动", "不接单",
        "一整天", "不干活", "不跑活", "月休", "挂车", "待命",
        "强制休息", "不运营", "歇业", "强制停运", "全天休息",
        "全日休息", "关车", "不营运", "不出工", "停工", "歇着",
        "全天不跑", "整日不接", "全天候休息", "全日停工",
        "歇整天", "留整天", "留一个整天", "不进厂",
        "必须歇", "要歇足", "歇足", "休整天", "休全天",
        "挂车歇", "停运", "封车", "不动车整天", "全面停驶",
    ]
    if not any(kw in content for kw in rest_kw):
        return None

    # 负向检查：若文本含"每周/一周/每星期"等周期性表述，说明不是整月约束，不提取
    if re.search(r"每周|一周|每星期|每个星期|每两周|每周三|每周二|每周四|每周五|每周六|每周日|每周天|周休", content):
        return None
    # 负向检查：若文本含"连续...第X天"周期模式（如"连续跑5天第6天歇"），不提取为整月休息
    if re.search(r"连续.*第\s*[一二两三四五六七八九十\d]+\s*天", content):
        return None

    # 中文数字 + 天/日/整 上下文（避免"二老"→2、"三兄弟"→3 等误匹配）
    for cn, num in sorted(_CN_DIGIT_MAP.items(), key=lambda x: -len(x[0])):
        if 1 <= num <= 7:
            # 要求数字紧邻"天/日/个/整"等量词
            if re.search(rf"{cn}\s*[天日个整]", content):
                return num

    # 阿拉伯数字 + 天/日/个 上下文
    for m in re.finditer(r"(?<!\d)(\d+)\s*[天日个]", content):
        val = int(m.group(1))
        if 1 <= val <= 10:
            return val

    return None


def _parse_max_consecutive_work_days(content: str) -> int | None:
    """泛化解析最长连续工作天数。支持的表述：
    - "连续工作不超过5天", "不能连续超过7天出车"
    - "最多连着干6天", "连续跑7天不休息"
    - "连续跑活最长7天", "不得连轴转超5日", "不能一连干6天"
    """
    if "连续" not in content and "连轴" not in content and "一连" not in content and "连着" not in content:
        return None
    work_kw = ["工作", "出车", "跑车", "跑活", "干活", "接单", "开车", "出勤", "干", "拉活", "跑运输", "拉货", "营运", "跑够", "拉够", "跑满"]
    if not any(kw in content for kw in work_kw) and "不休息" not in content:
        return None
    limit_kw = ["超过", "不多于", "最多", "不超", "不休息", "最长", "上限", "顶多", "至多",
                "不高于", "不大于", "不能超", "不可超", "不得超", "高于", "<=", "≥",
                "跑够", "拉够", "干够", "做满", "必须歇", "就得歇", "要歇足"]
    if not any(kw in content for kw in limit_kw):
        # 放宽：若同时满足"连续"且后面紧跟数字+天的模式，也视为有效约束
        if not re.search(r"连续.{0,6}\d+\s*[天日]", content):
            return None

    # 阿拉伯数字
    for pat in [r"(?:超过|不多于|最多|不超|连着|最长|上限|顶多|至多|不高于|不大于|不能超|不可超|不得超|高于|跑够|拉够|干够|做满)\s*(\d+)\s*[天日]",
                r"(?:最多|最长|顶多|至多|不超).{1,6}?(\d+)\s*[天日]",  # "最多连着干6天"
                r"连续\s*(\d+)\s*[天日]",
                r"连续.{1,5}?(\d+)\s*[天日]",      # "连续跑够5天"
                r"连着.{1,4}?(\d+)\s*[天日]",       # "连着干6天"
                r"连轴\s*(\d+)\s*[天日]",
                r"一连\s*(\d+)\s*[天日]",
                r"一连.{1,5}?(\d+)\s*[天日]"]:      # "一连干5天"
        m = re.search(pat, content)
        if m:
            val = int(m.group(1))
            if 2 <= val <= 15:
                return val

    # 中文数字
    for cn, num in sorted(_CN_DIGIT_MAP.items(), key=lambda x: -len(x[0])):
        if 2 <= num <= 15:
            if re.search(rf"(?:超过|不多于|最多|不超|连着|最长|上限|顶多|至多|跑够|拉够|干够)\s*{cn}\s*[天日]", content):
                return num
            if re.search(rf"(?:最多|最长|顶多|至多|不超).{{1,6}}?{cn}\s*[天日]", content):
                return num
            if re.search(rf"(?:连续|连轴|一连)\s*{cn}\s*[天日]", content):
                return num
            if re.search(rf"(?:连续|连轴|一连|连着).{{1,5}}?{cn}\s*[天日]", content):
                return num
    return None


def _parse_home_by_time(content: str) -> int | None:
    """泛化解析每日回家时间要求。支持的表述：
    - "23:00前回家", "晚上11点前回家", "23点前到家"
    - "每天XX:00前...回家", "XX点前必须回去"
    - "XX点前返回", "XX点前归家", "XX点前收车回家"
    """
    if not re.search(r"回家|到家|回去|归来|返回|归家|返程|往回赶|回程|收车回家"
                     r"|回车", content):
        return None

    # HH:00 前
    m = re.search(r"(\d{1,2}):00\s*前", content)
    if m:
        return int(m.group(1))

    # H点前（中文数字）
    m = re.search(rf"({_HOUR_CN})点\s*前", content)
    if m and m.group(1) in _CN_DIGIT_MAP:
        return _CN_DIGIT_MAP[m.group(1)]

    # 阿拉伯数字 H点前
    m = re.search(r"(\d{1,2})点\s*前", content)
    if m:
        return int(m.group(1))

    # 模糊时间表述 → 小时映射（"傍晚前回家"→18、"黄昏前"→18）
    fuzzy_time_map = {
        "傍晚": 18, "黄昏": 18, "入夜": 19, "天黑": 19,
        "晚上": 20, "晚间": 20, "夜里": 22, "深夜": 23,
    }
    for kw, hour in sorted(fuzzy_time_map.items(), key=lambda x: -len(x[0])):
        if kw in content and "前" in content:
            return hour

    return None


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """合并重叠/相邻的小时段，返回合并后的区间列表。"""
    if not intervals:
        return []
    sorted_iv = sorted(intervals)
    merged = [sorted_iv[0]]
    for s, e in sorted_iv[1:]:
        last_s, last_e = merged[-1]
        if s <= last_e:  # 重叠或相邻
            merged[-1] = (last_s, max(last_e, e))
        else:
            merged.append((s, e))
    return merged


def _set_force_if_longer(result: dict[str, Any], duration: int, warning: str) -> None:
    """仅在 duration 比当前 force 更长时覆盖，确保多个约束中取最长休息。"""
    if result["force_action"] is None or duration > result["force_params"]["duration_minutes"]:
        result["force_action"] = "wait"
        result["force_params"] = {"duration_minutes": duration}
    result["warnings"].append(warning)


def _estimate_cargo_end_minute(
    sim_minutes: int, cargo_item: dict[str, Any], cost_time_minutes: int,
    speed_kmh: float = 60.0,
) -> int:
    """预估接单后的完单时间（仿真分钟），与 filter_viable_cargo / filter_cargo_by_restriction 一致。"""
    pickup_km = cargo_item.get("distance_km", 0)
    if pickup_km <= 0.001:
        dead_minutes = 0
    else:
        dead_minutes = max(1, int((pickup_km / speed_kmh) * 60 + 0.999))
    arrival = sim_minutes + dead_minutes
    ready_time = arrival
    load_time = cargo_item.get("cargo", {}).get("load_time") if isinstance(cargo_item.get("cargo"), dict) else None
    if load_time and isinstance(load_time, list) and len(load_time) == 2:
        try:
            window_start = _wall_time_str_to_sim_minutes(str(load_time[0]))
            if ready_time < window_start:
                ready_time = window_start
        except (ValueError, TypeError):
            pass
    return ready_time + cost_time_minutes


def _is_in_restricted_hours(hour: int, start_h: int, end_h: int) -> bool:
    """判断当前小时是否在限制时段内（支持跨午夜）。"""
    if start_h > end_h:
        return hour >= start_h or hour < end_h
    return start_h <= hour < end_h


def _minutes_until_restriction_end(
    sim_minutes: int, start_h: int, end_h: int
) -> int:
    """计算到夜间限制结束还需要多少分钟。"""
    hour = get_hour_of_day(sim_minutes)
    minute_of_hour = sim_minutes % 60

    if start_h > end_h:  # 跨午夜，如 23→4
        if hour >= start_h:
            target_minutes = (24 - hour + end_h) * 60
        else:
            target_minutes = (end_h - hour) * 60
    else:  # 同一天，如 0→6
        target_minutes = (end_h - hour) * 60

    return max(60, target_minutes - minute_of_hour)


def action_overlaps_restricted_hours(
    action_start_min: int,
    action_end_min: int,
    start_h: int,
    end_h: int,
    margin_minutes: int = 30,
) -> bool:
    """检查动作活跃时段 [start, end] 是否与每日禁驶时段有交集。

    以小时为粒度逐小时扫描。包含 margin_minutes 安全余量：
    禁驶开始前 margin 分钟和禁驶结束后 margin 分钟也视为风险区，
    防止 cost_time_minutes 估算偏差导致边界违规。
    """
    # 扩展禁驶时段前后各 margin 分钟
    for m in range(action_start_min, action_end_min + 1, 60):
        h = get_hour_of_day(m)
        minute_of_hour = m % 60
        if _is_in_restricted_hours_with_margin(h, minute_of_hour, start_h, end_h, margin_minutes):
            return True
    return False


def _is_in_restricted_hours_with_margin(
    hour: int, minute: int, start_h: int, end_h: int, margin: int,
) -> bool:
    """检查 (hour, minute) 是否在带安全余量的禁驶时段内。"""
    # 转换为从 0 开始的分钟表示
    current_mins = hour * 60 + minute
    start_mins = start_h * 60
    end_mins = end_h * 60

    if start_h > end_h:  # 跨午夜，如 23→4
        # 扩展：start - margin 到 end + margin
        restrict_start = start_mins - margin
        restrict_end = end_mins + margin
        if current_mins >= restrict_start or current_mins < restrict_end:
            return True
    else:  # 同一天，如 0→6
        restrict_start = start_mins - margin
        restrict_end = end_mins + margin
        if restrict_start <= current_mins < restrict_end:
            return True
    return False


# ══════════════════════════════════════════════════════════════════════
# Step 7 第1层：偏好模式提取（模块级，泛化设计，不针对特定 driver_id）
# ══════════════════════════════════════════════════════════════════════

_CARGO_CATEGORIES = [
    # 农产品 / 食品
    "蔬菜", "水果", "粮食", "谷物", "大米", "小麦", "玉米", "大豆", "棉花",
    "茶叶", "烟草", "水产", "海鲜", "肉类", "禽蛋", "花卉", "苗木", "食品",
    "粮油", "食用油", "糖", "盐", "饮料", "酒类", "乳制品", "调味品",
    # 鲜活 / 冷链
    "冷冻", "鲜活", "生鲜", "冷链", "冷藏", "冻品",
    # 活禽 / 活畜
    "活禽", "活畜", "鸡", "鸭", "鹅", "猪", "牛", "羊", "禽", "畜",
    # 饲料 / 化肥 / 农药
    "饲料", "化肥", "农药", "豆粕", "棉粕", "饲料原料",
    # 矿产品 / 能源
    "煤炭", "焦炭", "矿石", "矿粉", "砂石", "石料", "石灰", "水泥",
    "石油", "原油", "汽油", "柴油", "沥青", "天然气",
    # 金属材料
    "钢材", "钢铁", "铜材", "铝材", "锌", "铅", "镍", "有色金属", "金属",
    # 化工 / 危险品
    "化工", "化工品", "化工原料", "危险品", "易燃", "爆炸品", "腐蚀品",
    "塑料", "橡胶", "树脂", "油漆", "涂料", "油料", "液体", "酒精",
    # 建材 / 五金
    "建材", "木材", "板材", "管材", "瓷砖", "卫浴", "玻璃", "陶瓷", "五金",
    "沙子", "石料", "广告牌", "框架",
    # 机械 / 设备 / 电子
    "机械", "设备", "零件", "机器", "仪器", "仪表",
    "数码", "家电", "电子", "电器", "电线", "电缆", "电池", "光伏",
    "汽车", "摩托车", "电动车", "农机",
    # 轻工 / 日用
    "家具", "服装", "纺织", "皮革", "鞋帽", "箱包", "纸张", "文具",
    "玩具", "日化", "化妆品", "医药", "药品", "医疗器械",
    # 易碎品
    "易碎品", "玻璃制品", "陶瓷餐具", "瓷器",
    # 废料 / 回收
    "废品", "废钢", "废纸", "废塑料",
]

_CARGO_BAN_MARKERS = [
    "不接", "推掉", "干不了", "不拉", "不做", "不碰", "一律",
    "每次", "不干", "干不来", "不想拉", "不敢接", "不敢拉",
    "别给我派", "别派", "凡是", "一概", "统统",
    "拒运", "不运", "别装", "不想装", "不装",
    "免谈", "谢绝", "不接受", "不承运", "不配送",
    "禁止运输", "禁运", "不要拉", "不能拉", "不搞",
    "赔不起", "容易碎", "容易坏", "容易死", "容易烂",
    "不伺候", "不敢碰", "不想碰", "怕碎", "怕坏",
    "伤车", "刮花", "刮蹭", "磕了碰了",
    "我可不拉", "我才不拉", "谁爱送谁送", "老子不",
]

_GUANGDONG_CITIES = [
    "惠州", "深圳", "广州", "东莞", "佛山", "珠海", "中山",
    "江门", "肇庆", "清远", "河源", "韶关", "湛江", "茂名",
    "梅州", "汕尾", "阳江", "潮州", "揭阳", "云浮", "汕头",
    "增城", "四会", "从化", "高明", "三水",
]

# 全国主要货运城市（无后缀地名补充，扩充省份覆盖）
_NATIONAL_CITIES = [
    # 福建
    "福州", "厦门", "泉州", "漳州", "莆田", "龙岩", "三明", "南平", "宁德",
    # 浙江
    "杭州", "宁波", "温州", "嘉兴", "湖州", "绍兴", "金华", "衢州", "舟山", "台州", "丽水",
    # 江苏
    "南京", "苏州", "无锡", "常州", "南通", "扬州", "镇江", "泰州", "盐城",
    "徐州", "连云港", "淮安", "宿迁",
    # 上海
    "上海",
    # 安徽
    "合肥", "芜湖", "蚌埠", "淮南", "马鞍山", "安庆", "阜阳", "宿州", "滁州",
    # 江西
    "南昌", "九江", "赣州", "景德镇", "萍乡", "新余", "鹰潭", "宜春", "上饶", "吉安",
    # 湖南
    "长沙", "株洲", "湘潭", "衡阳", "邵阳", "岳阳", "常德", "张家界", "益阳", "娄底", "郴州", "永州", "怀化",
    # 湖北
    "武汉", "黄石", "十堰", "宜昌", "襄阳", "鄂州", "荆门", "孝感", "荆州", "黄冈", "咸宁",
    # 广西
    "南宁", "柳州", "桂林", "梧州", "北海", "防城港", "钦州", "贵港", "玉林", "百色",
    # 海南
    "海口", "三亚",
    # 西南
    "成都", "重庆", "贵阳", "昆明", "拉萨",
    # 华北
    "北京", "天津", "石家庄", "太原", "呼和浩特", "唐山", "保定", "廊坊", "邯郸",
    # 东北
    "哈尔滨", "长春", "沈阳", "大连",
    # 西北
    "西安", "兰州", "西宁", "银川", "乌鲁木齐",
    # 中部
    "郑州", "洛阳", "开封", "新乡", "安阳",
    # 山东
    "济南", "青岛", "烟台", "潍坊", "临沂", "淄博", "日照", "威海", "泰安", "济宁",
]

_CITY_BAN_MARKERS = [
    "不接", "推掉", "不往", "不进", "不跑", "别给我", "我不",
    "装货地或卸货地在", "装货地在", "卸货地在", "别派", "禁止",
    "不要", "不能去", "不能进", "不待", "不去", "不入",
    "不经过", "绕过", "不去那边", "不想往", "避开",
    "不去那个方向", "不跑那个方向", "不走那边",
    "有这地方的货", "这地方", "那边", "那一片", "那片",
    "不好进", "进不去", "路太窄", "路窄", "路烂", "路太烂",
    "限行多", "堵得要命", "堵车是常态", "排长队",
    "每单罚", "每接一次罚", "进去就出不来",
]

_CN_NUM_MAP: dict[str, int] = {
    "两": 2, "十": 10, "十五": 15, "二十": 20, "二十五": 25, "三十": 30,
    "三十五": 35, "四十": 40, "四十五": 45, "五十": 50,
    "五十五": 55, "六十": 60, "六十五": 65, "七十": 70,
    "七十五": 75, "八十": 80, "八十五": 85, "九十": 90,
    "九十五": 95, "一百": 100,
    "一百五": 150, "两百": 200, "二百": 200, "两百五": 250,
    "三百": 300, "三百五": 350, "四百": 400, "四百五": 450,
    "五百": 500,
}


def _extract_cargo_type_blacklist(content: str) -> list[str]:
    """从偏好文本提取禁止的货物类型关键词（泛化，不依赖特定措辞）。

    识别模式："XX这类活儿我干不了" / "凡是XX货源我一律推掉" / "XX不接"
    → 提取 "XX" 作为 cargo_name 匹配关键词。
    """
    keywords: list[str] = []
    has_ban = any(m in content for m in _CARGO_BAN_MARKERS)
    if not has_ban:
        return keywords
    for kw in _CARGO_CATEGORIES:
        if kw in content:
            keywords.append(kw)
    return keywords


def _extract_city_blacklist(content: str) -> list[str]:
    """从偏好文本提取禁止的城市/区域名（泛化，不限广东）。

    两层策略：
    1. 预定义城市列表 + 禁止语境窗口匹配（精确）
    2. 通用正则 "XX市/XX县/XX区" + 禁止语境窗口匹配（覆盖全国）
    """
    cities: list[str] = []
    seen: set[str] = set()

    def _near_ban_marker(text: str, pos: int, name_len: int) -> bool:
        window = text[max(0, pos - 25): pos + name_len + 25]
        return any(m in window for m in _CITY_BAN_MARKERS)

    # 第1层：预定义城市列表（广东 + 全国）
    for city in _GUANGDONG_CITIES + _NATIONAL_CITIES:
        start = 0
        while True:
            idx = content.find(city, start)
            if idx == -1:
                break
            if _near_ban_marker(content, idx, len(city)):
                if city not in seen:
                    cities.append(city)
                    seen.add(city)
                break
            start = idx + 1

    # 第2层：通用城市/区县名正则（覆盖预定义列表之外的任意城市）
    for m in re.finditer(r"(\S{1,4}(?:市|县|区))", content):
        city_name = m.group(1)
        if city_name not in seen and _near_ban_marker(content, m.start(), len(city_name)):
            cities.append(city_name)
            seen.add(city_name)

    return cities


def _extract_max_pickup_km(content: str) -> float | None:
    """从偏好文本提取空驶距离上限。

    识别模式："空驶超过XX公里我就不想接" / "超过XX公里不接"
    支持中文数字和阿拉伯数字。
    """
    # 阿拉伯数字
    m = re.search(r'(?:超过|大于|多于)\s*(\d+)\s*(?:公)?里', content)
    if m:
        return float(m.group(1))
    # 中文数字
    for cn, num in sorted(_CN_NUM_MAP.items(), key=lambda x: -len(x[0])):
        if f"超过{cn}公里" in content or f"大于{cn}公里" in content:
            return float(num)
    return None


def _extract_date_condition(content: str) -> tuple[int, int] | None:
    """从偏好文本提取日期范围 (start_day, end_day)。完全月份无关。

    识别模式："三月四号五号"→(4,5) / "四月十二号"→(12,12) / "3月4号"→(4,4)
    使用正则 alternation（最长优先）避免子串误匹配：如 "十二" 中的 "十"。
    """
    days: list[int] = []
    cn_month_names = "|".join([
        "正月", "一月", "二月", "三月", "四月", "五月", "六月",
        "七月", "八月", "九月", "十月", "十一月", "十二月",
        "冬月", "腊月",
    ])
    cn_day_map = {
        "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
        "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
        "十一": 11, "十二": 12, "十三": 13, "十四": 14, "十五": 15,
        "十六": 16, "十七": 17, "十八": 18, "十九": 19, "二十": 20,
        "二十一": 21, "二十二": 22, "二十三": 23, "二十四": 24,
        "二十五": 25, "二十六": 26, "二十七": 27, "二十八": 28,
        "二十九": 29, "三十": 30, "三十一": 31,
    }
    cn_sorted = sorted(cn_day_map.keys(), key=len, reverse=True)
    cn_alt = "|".join(cn_sorted)

    # 1) "X月" (中文月份名) + (中文|阿拉伯)数字 + 号/日
    for m in re.finditer(rf"({cn_month_names})({cn_alt})[号日]", content):
        if m.group(2) in cn_day_map:
            days.append(cn_day_map[m.group(2)])
    for m in re.finditer(rf"({cn_month_names})(\d{{1,2}})[号日]", content):
        days.append(int(m.group(2)))

    # 2) 任意 "M月D号/日" 格式（阿拉伯数字月份）
    for m in re.finditer(r"(\d{1,2})月(\d{1,2})[号日]", content):
        days.append(int(m.group(2)))

    # 3) 有月份上下文时，提取后续紧邻的日期（处理 "三月四号五号"→两个日期）
    for m in re.finditer(rf"({cn_month_names}|\d{{1,2}}月)", content):
        tail_start = m.end()
        tail = content[tail_start:]
        for dm in re.finditer(f"({cn_alt})[号日]", tail):
            if dm.group(1) in cn_day_map:
                days.append(cn_day_map[dm.group(1)])
        for dm in re.finditer(r"(\d{1,2})[号日]", tail):
            days.append(int(dm.group(1)))
        break  # 只取第一个月份上下文

    # 4) 兜底：无月份上下文的裸日期（如 "十二号"），需有禁止语义配合
    if not days:
        for m in re.finditer(rf"({cn_alt})[号日]", content):
            if m.group(1) in cn_day_map:
                days.append(cn_day_map[m.group(1)])
        for m in re.finditer(r"(\d{1,2})[号日]", content):
            days.append(int(m.group(1)))

    if days:
        return (min(days), max(days))
    return None


# ══════════════════════════════════════════════════════════════════════
# 统一硬编码提取入口：对所有偏好文本做确定性解析
# ══════════════════════════════════════════════════════════════════════

def extract_constraints_hardcoded(
    preferences: list[dict[str, Any]],
) -> dict[str, Any]:
    """对所有偏好文本做确定性硬编码提取，返回与 LLM 解析器相同格式的结构化约束。

    每条 preference 独立提取，标记 _source_pref_indices 字段用于后续合并去重。
    硬编码是确定性的锚点 —— 同样的输入永远返回同样的结果。

    Returns:
        {"constraints": [{type, ..., _source_pref_indices: [int]}, ...]}
    """
    constraints: list[dict[str, Any]] = []

    for idx, pref in enumerate(preferences):
        content = pref.get("content", "") if isinstance(pref, dict) else str(pref)
        if not content.strip():
            continue

        si = [idx]  # source pref indices

        # ---- 夜间禁驶 ----
        night = _parse_night_restriction(content)
        if night is not None:
            constraints.append({
                "type": "night_restriction",
                "start_hour": night[0],
                "end_hour": night[1],
                "_source_pref_indices": si[:],
            })

        # ---- 每日连续休息 ----
        daily = _parse_daily_rest(content)
        if daily is not None:
            constraints.append({
                "type": "daily_rest",
                "hours": daily,
                "_source_pref_indices": si[:],
            })

        # ---- 整月完全休息天数 ----
        full_rest = _parse_full_rest_days(content)
        if full_rest is not None:
            constraints.append({
                "type": "monthly_full_rest_days",
                "days": full_rest,
                "_source_pref_indices": si[:],
            })

        # ---- 最长连续工作天数 ----
        max_consec = _parse_max_consecutive_work_days(content)
        if max_consec is not None:
            constraints.append({
                "type": "max_consecutive_work_days",
                "days": max_consec,
                "_source_pref_indices": si[:],
            })

        # ---- 某时间前回家 ----
        home_hour = _parse_home_by_time(content)
        if home_hour is not None:
            constraints.append({
                "type": "home_by_time",
                "hour": home_hour,
                "_source_pref_indices": si[:],
            })

        # ---- 货物类型黑名单 ----
        cargo_kw = _extract_cargo_type_blacklist(content)
        if cargo_kw:
            constraints.append({
                "type": "cargo_type_ban",
                "keywords": cargo_kw,
                "_source_pref_indices": si[:],
            })

        # ---- 城市/区域黑名单 ----
        city_ban_list = _extract_city_blacklist(content)
        date_range = _extract_date_condition(content)
        if city_ban_list:
            constraints.append({
                "type": "city_ban",
                "cities": city_ban_list,
                "date_start": date_range[0] if date_range else None,
                "date_end": date_range[1] if date_range else None,
                "_source_pref_indices": si[:],
            })

        # ---- 空驶距离上限 ----
        max_km = _extract_max_pickup_km(content)
        if max_km is not None:
            constraints.append({
                "type": "max_pickup_km",
                "km": max_km,
                "_source_pref_indices": si[:],
            })

    return {"constraints": constraints}
