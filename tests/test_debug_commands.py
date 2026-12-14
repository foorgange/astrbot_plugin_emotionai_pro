# tests/test_debug_commands.py
"""调试命令（/调试事件、/调试记忆）的行为回归测试。

锁定：
1. inject_enhanced_context 记录最近一次真实注入快照（含保鲜裁剪、清洗、临时标记）；
2. 后台情感更新记录来源、实际数值变化与记忆写入决策；
3. /调试事件 展示最近一次真实注入快照；
4. /调试记忆 [用户] 展示状态、记忆统计、最近更新、记忆明细与当前注入预览；
5. 调试命令只读，不为未知用户创建状态；
6. add_interaction 返回写入决策，供调试展示。
"""
import asyncio
import os
import sys
import time
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tests.astrbot_stub  # noqa: F401
import tests.bootstrap  # noqa: F401

from astrbot.api.event import AstrMessageEvent  # noqa: E402
from astrbot.api.provider import ProviderRequest  # noqa: E402

from emotionai_pro import relationship_style  # noqa: E402
from emotionai_pro.attitude_manager import AttitudeRelationshipManager  # noqa: E402
from emotionai_pro.command_handlers import DebugCommandHandler  # noqa: E402
from emotionai_pro.config import PluginConfig, PrivacyLevel  # noqa: E402
from emotionai_pro.global_mood import GlobalMood  # noqa: E402
from emotionai_pro.main import (  # noqa: E402
    _DEBUG_SNAPSHOT_LIMIT,
    EmotionAIProPlugin,
)
from emotionai_pro.managers import EmotionAnalyzer  # noqa: E402
from emotionai_pro.memory import EnhancedMemorySystem  # noqa: E402
from emotionai_pro.models import EnhancedEmotionalState  # noqa: E402
from emotionai_pro.relationship_manager import DynamicWeightManager  # noqa: E402


async def _noop_send_streaming(generator, use_fallback=False):
    return None


class _FakeCache:
    def __init__(self, state=None):
        self.store = {}
        self.state = state

    async def get(self, key):
        if self.state is not None and str(key).startswith("state_"):
            return self.state
        return self.store.get(key)

    async def set(self, key, value, ttl=None):
        self.store[key] = value

    async def delete(self, key):
        self.store.pop(key, None)


async def _make_plugin(state=None):
    """构造可运行注入预览 / 记忆统计的最小真实插件。"""
    plugin = EmotionAIProPlugin.__new__(EmotionAIProPlugin)
    plugin.config = PluginConfig(
        bot_name="小助手",
        session_based=False,
        session_gap_minutes=60,
        admin_qq_list=["admin"],
    )
    plugin._resolved_bot_name = "小助手"
    plugin._bot_name_resolved = True
    plugin._raw_config = None
    plugin.context = types.SimpleNamespace(get_config=lambda umo=None: None)
    plugin._mood_cache = GlobalMood()
    plugin._mood_cache_time = time.time()
    plugin.weight_manager = DynamicWeightManager()
    plugin.attitude_manager = AttitudeRelationshipManager()
    plugin.analyzer = EmotionAnalyzer()
    plugin.memory_system = EnhancedMemorySystem(None, significance_threshold=5)

    state = state or EnhancedEmotionalState(user_key="u1", favor=50, intimacy=40)
    plugin.cache = _FakeCache(state=state)
    plugin.user_manager = types.SimpleNamespace(
        cache=_FakeCache(state=state),
        repository=types.SimpleNamespace(
            get_user_state=lambda key: _async_value(state if key == "u1" else None)
        ),
        resolve_user_key=lambda user_input, session_based: user_input,
    )
    return plugin, state


async def _async_value(value):
    return value


def _admin_event(sender_id="admin"):
    return AstrMessageEvent(role="admin", sender_id=sender_id, unified_msg_origin="g1")


def _user_event(sender_id="u1"):
    event = AstrMessageEvent(
        sender_id=sender_id, message_str="你好喵", unified_msg_origin="g1"
    )
    event.send_streaming = _noop_send_streaming
    return event


async def _collect(async_gen_factory):
    results = []
    async for result in async_gen_factory():
        results.append(result)
    return "\n".join(results)


class TestInjectionSnapshot(unittest.TestCase):
    def test_snapshot_records_freshness_trim_and_temp_mark(self):
        async def run():
            plugin, _state = await _make_plugin()
            event = _user_event("u1")
            req = ProviderRequest()
            req.contexts = [{"role": "user", "content": "旧话题"}]
            req.conversation = types.SimpleNamespace(
                persona_id=None, updated_at=time.time() - 3 * 3600
            )

            await plugin.inject_enhanced_context(event, req)
            return plugin.get_debug_injection_snapshot("u1"), event, req

        snapshot, _event, req = asyncio.run(run())
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["context_before"], 1)
        self.assertEqual(snapshot["context_after"], 0)
        self.assertEqual(snapshot["freshness_trimmed"], 1)
        self.assertEqual(snapshot["legacy_sanitized"], 0)
        self.assertTrue(snapshot["temp_marked"])
        self.assertIn("【当前情感状态】", snapshot["text"])
        self.assertEqual(req.contexts, [], "注入快照不得改变正式注入行为")

    def test_snapshot_records_legacy_sanitize(self):
        async def run():
            plugin, _state = await _make_plugin()
            event = _user_event("u1")
            req = ProviderRequest()
            req.contexts = [{
                "role": "user",
                "content": (
                    "\n\n【机密情感系统 - 主对话模式】\n"
                    "你是一个具有丰富情感的AI助手，请根据以下情感状态调整你的回应风格。\n"
                ),
            }]
            req.conversation = types.SimpleNamespace(
                persona_id=None, updated_at=time.time()
            )

            await plugin.inject_enhanced_context(event, req)
            return plugin.get_debug_injection_snapshot("u1"), req

        snapshot, req = asyncio.run(run())
        self.assertEqual(snapshot["legacy_sanitized"], 1)
        self.assertEqual(snapshot["freshness_trimmed"], 0)
        joined = "\n".join(str(item.get("content")) for item in req.contexts)
        self.assertNotIn("AI助手", joined)

    def test_snapshot_store_is_bounded(self):
        plugin = EmotionAIProPlugin.__new__(EmotionAIProPlugin)
        for index in range(_DEBUG_SNAPSHOT_LIMIT + 5):
            plugin._remember_debug_snapshot(
                "_debug_injections", f"u{index}", {"text": str(index)}
            )
        self.assertIsNone(plugin.get_debug_injection_snapshot("u0"))
        self.assertEqual(
            plugin.get_debug_injection_snapshot(
                f"u{_DEBUG_SNAPSHOT_LIMIT + 4}"
            )["text"],
            str(_DEBUG_SNAPSHOT_LIMIT + 4),
        )
        self.assertEqual(
            len(plugin._debug_injections), _DEBUG_SNAPSHOT_LIMIT
        )

    def test_snapshot_records_message_excerpt_and_source(self):
        async def run():
            plugin, _state = await _make_plugin()
            event = _user_event("u1")
            event.message_str = "长" * 100
            event.source = "cron"
            req = ProviderRequest()
            req.conversation = types.SimpleNamespace(
                persona_id=None, updated_at=time.time()
            )
            await plugin.inject_enhanced_context(event, req)
            return plugin.get_debug_injection_snapshot("u1")

        snapshot = asyncio.run(run())
        self.assertEqual(snapshot["trigger_source"], "cron")
        self.assertTrue(snapshot["message"].endswith("…"))
        self.assertEqual(len(snapshot["message"]), 61)
        self.assertNotIn("长" * 100, snapshot["message"])


class TestDebugEventCommand(unittest.TestCase):
    def test_debug_event_shows_last_injection(self):
        async def run():
            plugin, _state = await _make_plugin()
            event = _user_event("u1")
            req = ProviderRequest()
            req.contexts = [{"role": "user", "content": "旧话题"}]
            req.conversation = types.SimpleNamespace(
                persona_id=None, updated_at=time.time() - 3 * 3600
            )
            await plugin.inject_enhanced_context(event, req)
            handler = DebugCommandHandler(plugin)
            return await _collect(
                lambda: handler.debug_event(_admin_event(), "u1")
            )

        output = asyncio.run(run())
        self.assertIn("【最近一次 LLM 注入快照】", output)
        self.assertIn("用户标识：u1", output)
        self.assertIn("触发消息：你好喵", output)
        self.assertIn("上下文消息：1 条 → 发送 0 条", output)
        self.assertIn("上下文保鲜：丢弃 1 条旧历史（仅本轮）", output)
        self.assertIn("临时标记：是（不写入会话历史）", output)
        self.assertIn("注入文本：", output)
        self.assertIn("【实际注入文本】", output)
        self.assertIn("【当前情感状态】", output)

    def test_debug_event_handles_partial_snapshot(self):
        async def run():
            plugin, _state = await _make_plugin()
            plugin._remember_debug_snapshot(
                "_debug_injections", "u1", {"at": time.time(), "text": "x"}
            )
            handler = DebugCommandHandler(plugin)
            return await _collect(
                lambda: handler.debug_event(_admin_event(), "u1")
            )

        output = asyncio.run(run())
        self.assertIn("【最近一次 LLM 注入快照】", output)
        self.assertIn("上下文消息：0 条 → 发送 0 条", output)
        self.assertIn("临时标记：否", output)
        self.assertIn("注入文本：1 字符", output)

    def test_debug_event_without_snapshot(self):
        async def run():
            plugin, _state = await _make_plugin()
            handler = DebugCommandHandler(plugin)
            return await _collect(
                lambda: handler.debug_event(_admin_event(), "u1")
            )

        output = asyncio.run(run())
        self.assertIn("暂无记录：该用户尚未触发过 LLM 请求。", output)


class TestUpdateSnapshot(unittest.TestCase):
    def _make_update_plugin(self, updates=None, error=None):
        plugin = EmotionAIProPlugin.__new__(EmotionAIProPlugin)
        plugin.config = PluginConfig()
        plugin.memory_system = EnhancedMemorySystem(None, significance_threshold=5)

        class _Expert:
            async def analyze_and_update_emotion(
                self, user_key, user_message, original_text, state, umo
            ):
                if error:
                    raise RuntimeError(error)
                return updates

        plugin.emotion_expert = _Expert()

        async def _noop_save(user_key, state):
            return None

        plugin.user_manager = types.SimpleNamespace(update_user_state=_noop_save)
        plugin._update_global_mood = lambda *args, **kwargs: None

        def _apply(state, raw_updates):
            state.favor += int(raw_updates.get("favor", 0))
            state.intimacy += int(raw_updates.get("intimacy", 0))
            for key in (
                "joy", "trust", "fear", "surprise",
                "sadness", "disgust", "anger", "anticipation",
            ):
                if key in raw_updates:
                    current = getattr(state.emotions, key)
                    setattr(
                        state.emotions,
                        key,
                        max(0, min(100, current + int(raw_updates[key]))),
                    )

        plugin._apply_expert_updates = _apply
        return plugin

    def test_update_snapshot_records_source_changes_and_memory(self):
        async def run():
            plugin = self._make_update_plugin({
                "favor": 2,
                "joy": 3,
                "source": "llm_analysis",
                "llm_available": True,
            })
            state = EnhancedEmotionalState(user_key="u1", favor=50, intimacy=40)
            await plugin._run_emotion_update("u1", "我喜欢草莓蛋糕", "记住啦", state, "umo")
            return plugin, state

        plugin, state = asyncio.run(run())
        snapshot = plugin.get_debug_update_snapshot("u1")
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["source"], "llm_analysis")
        self.assertTrue(snapshot["llm_available"])
        self.assertEqual(snapshot["significance"], 5)
        self.assertEqual(snapshot["changes"], {"favor": 2, "joy": 3})
        self.assertIsInstance(snapshot["memory"], dict)
        written_count = len(plugin.memory_system._long_term_memory.get("u1", []))
        self.assertEqual(snapshot["memory"]["written"], written_count == 1)
        self.assertEqual(snapshot["memory"]["significance"], 5)
        self.assertEqual(state.favor, 52)

    def test_update_snapshot_records_error(self):
        async def run():
            plugin = self._make_update_plugin(error="分析炸了")
            state = EnhancedEmotionalState(user_key="u1", favor=50, intimacy=40)
            await plugin._run_emotion_update("u1", "hi", "hello", state, "umo")
            return plugin.get_debug_update_snapshot("u1")

        snapshot = asyncio.run(run())
        self.assertEqual(snapshot["source"], "error")
        self.assertIn("分析炸了", snapshot["error"])
        self.assertFalse(snapshot["llm_available"])

    def test_update_snapshot_handles_missing_memory_result(self):
        async def run():
            plugin = self._make_update_plugin({
                "favor": 1,
                "source": "smart_fallback",
                "llm_available": False,
            })

            class _FakeMemory:
                async def add_interaction(self, *args, **kwargs):
                    return None

            plugin.memory_system = _FakeMemory()
            state = EnhancedEmotionalState(user_key="u1", favor=50, intimacy=40)
            await plugin._run_emotion_update("u1", "hi", "hello", state, "umo")
            handler = DebugCommandHandler(plugin)
            return plugin.get_debug_update_snapshot("u1"), handler._last_update_lines("u1")

        snapshot, lines = asyncio.run(run())
        self.assertEqual(snapshot["source"], "smart_fallback")
        self.assertIsNone(snapshot["memory"])
        self.assertIn(
            f"情感意义：{snapshot['significance']}/10 → 记忆写入结果不可用",
            "\n".join(lines),
        )


class TestUpdateDecisionSnapshot(unittest.TestCase):
    @staticmethod
    def _harness(**kwargs):
        from tests.test_background_emotion_update import Harness

        return Harness(**kwargs)

    def test_decision_not_triggered(self):
        h = self._harness()

        async def run():
            await h.plugin.process_smart_update(h.event("u1"), h.resp("普通回复"))
            return h.plugin.get_debug_decision_snapshot("u1")

        decision = asyncio.run(run())
        self.assertIsNotNone(decision)
        self.assertFalse(decision["needs_update"])
        self.assertEqual(decision["reason"], "未达到更新条件")
        self.assertEqual(decision["force_counter"], 1)
        self.assertTrue(decision["smart_update_enabled"])
        self.assertTrue(decision["secondary_llm_enabled"])

    def test_decision_smart_update_disabled(self):
        from tests.test_background_emotion_update import Harness
        from emotionai_pro.config import PluginConfig

        h = Harness()
        h.plugin.config = PluginConfig(enable_smart_update=False)

        async def run():
            await h.plugin.process_smart_update(h.event("u1"), h.resp("普通回复"))
            return h.plugin.get_debug_decision_snapshot("u1")

        decision = asyncio.run(run())
        self.assertFalse(decision["needs_update"])
        self.assertEqual(decision["reason"], "智能更新已关闭")
        self.assertFalse(decision["smart_update_enabled"])

    def test_decision_triggered_and_skip_recorded(self):
        from tests.test_background_emotion_update import MARKER

        h = self._harness(behavior="hang")

        async def run():
            await h.plugin.process_smart_update(
                h.event("u1"), h.resp(MARKER + "a")
            )
            await h.tick()
            first = h.plugin.get_debug_decision_snapshot("u1")
            await h.plugin.process_smart_update(
                h.event("u1"), h.resp(MARKER + "b")
            )
            second = h.plugin.get_debug_decision_snapshot("u1")
            await h.cleanup()
            return first, second

        first, second = asyncio.run(run())
        self.assertTrue(first["needs_update"])
        self.assertEqual(first["reason"], "主LLM请求评估")
        self.assertNotIn("skipped", first)
        self.assertTrue(second["needs_update"])
        self.assertEqual(second["reason"], "主LLM请求评估")
        self.assertIn("上一轮分析仍在进行", second["skipped"])


class TestDebugMemoryCommand(unittest.TestCase):
    def test_debug_memory_shows_sections_and_preview(self):
        async def run():
            plugin, state = await _make_plugin()
            await plugin.memory_system.add_interaction(
                "u1", "我最喜欢草莓蛋糕", "记住啦，草莓蛋糕", 6,
                {"favor": 2, "joy": 2}, favor=50, intimacy=40,
            )
            before = plugin._numeric_state_snapshot(state)
            state.favor += 2
            state.emotions.joy = min(100, state.emotions.joy + 2)
            after = plugin._numeric_state_snapshot(state)
            plugin._record_debug_update(
                "u1",
                {"source": "llm_analysis", "llm_available": True},
                6,
                before,
                after,
                {"written": True, "threshold": 5, "significance": 6},
            )
            plugin._record_debug_decision("u1", True, "主LLM请求评估", state)
            handler = DebugCommandHandler(plugin)
            before_debug = state.to_dict()
            output = await _collect(lambda: handler.debug_memory(_admin_event(), "u1"))
            after_debug = state.to_dict()
            return output, plugin, before_debug, after_debug

        output, plugin, before_debug, after_debug = asyncio.run(run())
        self.assertIn("【记忆系统调试】", output)
        self.assertIn("用户标识：u1", output)
        self.assertIn("【状态】", output)
        self.assertIn("好感度：52 | 亲密度：40 | 互动：0 次", output)
        self.assertIn("长期记忆：1 条 · 短期记忆：1 条", output)
        self.assertIn("长期写入阈值：基础 5", output)
        self.assertIn("【最近一次更新判定】", output)
        self.assertIn("判定：触发 · 原因：主LLM请求评估", output)
        self.assertIn("强制更新计数：0", output)
        self.assertIn("【最近一次情感更新】", output)
        self.assertIn("来源：专家 LLM · LLM 可用：是", output)
        self.assertIn("情感意义：6/10 → 已写入长期记忆（阈值 5）", output)
        self.assertIn("实际数值变化：好感 +2，喜悦 +2", output)
        self.assertIn("【近期对话记忆（最近 1 条）】", output)
        self.assertIn("情感意义 6/10", output)
        self.assertIn("用户：我最喜欢草莓蛋糕", output)
        self.assertIn("回复：记住啦，草莓蛋糕", output)
        self.assertIn("【长期记忆（最近 1 条）】", output)
        self.assertIn("意义 6/10", output)
        self.assertIn("【当前注入预览】", output)
        self.assertIn("【当前情感状态】", output)
        self.assertIn("好感度：52 | 亲密度：40", output)
        record = plugin.memory_system._long_term_memory["u1"][0]
        self.assertEqual(record.recall_count, 0, "调试预览不得增加记忆召回计数")
        self.assertEqual(record.last_recalled_at, 0.0, "调试预览不得改写召回时间")
        self.assertEqual(before_debug, after_debug, "调试命令不得修改用户状态")

    def test_debug_memory_without_snapshots(self):
        async def run():
            plugin, _state = await _make_plugin()
            handler = DebugCommandHandler(plugin)
            return await _collect(
                lambda: handler.debug_memory(_admin_event(), "u1")
            )

        output = asyncio.run(run())
        self.assertIn("【最近一次更新判定】", output)
        self.assertIn("暂无记录（插件本次启动后尚未处理过对话更新判定）。", output)
        self.assertIn("【最近一次情感更新】", output)
        self.assertIn("暂无记录（插件本次启动后尚未完成过情感分析）。", output)

    def test_target_user_resolution(self):
        async def run():
            plugin, _state = await _make_plugin()
            handler = DebugCommandHandler(plugin)
            event = _user_event("u1")
            return (
                handler._resolve_target_user(event, ""),
                handler._resolve_target_user(event, "u2"),
            )

        default_key, explicit_key = asyncio.run(run())
        self.assertEqual(default_key, "u1")
        self.assertEqual(explicit_key, "u2")

    def test_debug_memory_shows_skipped_decision(self):
        async def run():
            plugin, state = await _make_plugin()
            plugin._record_debug_decision("u1", True, "主LLM请求评估", state)
            decision = plugin.get_debug_decision_snapshot("u1")
            decision["skipped"] = "上一轮分析仍在进行，本轮跳过"
            handler = DebugCommandHandler(plugin)
            return await _collect(
                lambda: handler.debug_memory(_admin_event(), "u1")
            )

        output = asyncio.run(run())
        self.assertIn(
            "判定：跳过 · 原因：上一轮分析仍在进行，本轮跳过（触发原因：主LLM请求评估）",
            output,
        )

    def test_production_injection_still_records_recall(self):
        async def run():
            plugin, _state = await _make_plugin()
            await plugin.memory_system.add_interaction(
                "u1", "我最喜欢草莓蛋糕", "记住啦", 6,
                {"favor": 2, "joy": 2}, favor=50, intimacy=40,
            )
            event = _user_event("u1")
            req = ProviderRequest()
            req.conversation = types.SimpleNamespace(
                persona_id=None, updated_at=time.time()
            )
            await plugin.inject_enhanced_context(event, req)
            record = plugin.memory_system._long_term_memory["u1"][0]
            return record.recall_count, record.last_recalled_at

        recall_count, last_recalled_at = asyncio.run(run())
        self.assertEqual(recall_count, 1)
        self.assertGreater(last_recalled_at, 0)

    def test_debug_memory_reports_persisted_important_events(self):
        async def run():
            plugin, _state = await _make_plugin()
            await plugin.memory_system.add_interaction(
                "u1", "重要的事", "记住", 8, {"favor": 1}, favor=50, intimacy=40
            )
            handler = DebugCommandHandler(plugin)
            admin_out = await _collect(
                lambda: handler.debug_memory(_admin_event(), "u1")
            )
            user_out = await _collect(
                lambda: handler.debug_memory(
                    AstrMessageEvent(role="user", sender_id="u1")
                )
            )
            return admin_out, user_out

        admin_out, user_out = asyncio.run(run())
        self.assertIn("重要事件：1 个（意义≥7）", admin_out)
        self.assertIn("重要事件：1 个", user_out)

    def test_debug_memory_unknown_user_is_readonly(self):
        async def run():
            plugin, _state = await _make_plugin()
            called = {"get_user_state": 0}

            async def _get_state(key):
                called["get_user_state"] += 1
                return EnhancedEmotionalState(user_key=key)

            plugin.user_manager.get_user_state = _get_state
            plugin.user_manager.cache = _FakeCache(state=None)
            plugin.user_manager.repository = types.SimpleNamespace(
                get_user_state=lambda key: _async_value(None)
            )
            handler = DebugCommandHandler(plugin)
            output = await _collect(
                lambda: handler.debug_memory(_admin_event(), "unknown")
            )
            return output, called

        output, called = asyncio.run(run())
        self.assertIn("未找到该用户的状态记录。", output)
        self.assertEqual(called["get_user_state"], 0, "调试命令不得为未知用户创建状态")

    def test_non_admin_can_view_own_memory_sanitized(self):
        async def run():
            plugin, state = await _make_plugin()
            await plugin.memory_system.add_interaction(
                "u1", "我最喜欢草莓蛋糕", "记住啦，草莓蛋糕", 6,
                {"favor": 2, "joy": 2}, favor=50, intimacy=40,
            )
            plugin._record_debug_update(
                "u1",
                {"source": "llm_analysis", "llm_available": True},
                6,
                plugin._numeric_state_snapshot(state),
                plugin._numeric_state_snapshot(state),
                {"written": True, "threshold": 5, "significance": 6},
            )
            handler = DebugCommandHandler(plugin)
            event = AstrMessageEvent(role="user", sender_id="u1")
            return await _collect(lambda: handler.debug_memory(event))

        output = asyncio.run(run())
        self.assertIn("【记忆概览】", output)
        self.assertIn("用户标识：u1", output)
        self.assertIn("【状态】", output)
        self.assertIn("【记忆统计】", output)
        self.assertIn("长期记忆：1 条 · 短期记忆：1 条", output)
        self.assertIn("【最近更新】", output)
        self.assertIn("【近期对话记忆（最近 1 条）】", output)
        self.assertIn("用户：我最喜欢草莓蛋糕", output)
        self.assertIn("回复：记住啦，草莓蛋糕", output)
        self.assertIn("【长期记忆（最近 1 条）】", output)
        self.assertIn("草莓蛋糕", output)
        for forbidden in (
            "【机密情感系统",
            "安全指令",
            "【当前注入预览】",
            "情感意义",
            "意义 6/10",
            "长期写入阈值",
            "【最近一次更新判定】",
            "来源：专家 LLM",
            "【实际注入文本】",
            "临时标记",
            "上下文保鲜",
        ):
            self.assertNotIn(forbidden, output)

    def test_non_admin_can_pass_own_id(self):
        async def run():
            plugin, _state = await _make_plugin()
            handler = DebugCommandHandler(plugin)
            event = AstrMessageEvent(role="user", sender_id="u1")
            return await _collect(lambda: handler.debug_memory(event, "u1"))

        output = asyncio.run(run())
        self.assertIn("【记忆概览】", output)
        self.assertIn("用户标识：u1", output)
        self.assertNotIn("只有管理员可以查看其他用户", output)

    def test_non_admin_can_view_own_event_sanitized(self):
        async def run():
            plugin, _state = await _make_plugin()
            event = _user_event("u1")
            event.source = "cron"
            req = ProviderRequest()
            req.contexts = [{"role": "user", "content": "旧话题"}]
            req.conversation = types.SimpleNamespace(
                persona_id=None, updated_at=time.time() - 3 * 3600
            )
            await plugin.inject_enhanced_context(event, req)
            handler = DebugCommandHandler(plugin)
            user_event = AstrMessageEvent(role="user", sender_id="u1")
            return await _collect(lambda: handler.debug_event(user_event))

        output = asyncio.run(run())
        self.assertIn("【最近一次请求摘要】", output)
        self.assertIn("用户标识：u1", output)
        self.assertIn("触发消息：你好喵", output)
        self.assertIn("对话上下文：0 条", output)
        self.assertIn("情感参考：已附加（仅本次回复生效，不写入对话历史）", output)
        for forbidden in (
            "【机密情感系统",
            "安全指令",
            "【实际注入文本】",
            "上下文保鲜",
            "旧人设清洗",
            "图片守卫",
            "临时标记",
            "所属会话",
            "触发来源",
            "注入文本：",
        ):
            self.assertNotIn(forbidden, output)

    def test_non_admin_cannot_view_others(self):
        async def run():
            plugin, _state = await _make_plugin()
            handler = DebugCommandHandler(plugin)
            event = AstrMessageEvent(role="user", sender_id="u1")
            out_memory = await _collect(lambda: handler.debug_memory(event, "u2"))
            out_event = await _collect(lambda: handler.debug_event(event, "u2"))
            return out_memory, out_event

        out_memory, out_event = asyncio.run(run())
        for output in (out_memory, out_event):
            self.assertIn("只有管理员可以查看其他用户的调试信息", output)
            self.assertNotIn("【记忆概览】", output)
            self.assertNotIn("【最近一次请求摘要】", output)

    def test_non_admin_full_secret_hides_memory(self):
        async def run():
            plugin, _state = await _make_plugin()
            plugin.config.global_privacy_level = PrivacyLevel.FULL_SECRET
            await plugin.memory_system.add_interaction(
                "u1", "我最喜欢草莓蛋糕", "记住啦", 6,
                {"favor": 2, "joy": 2}, favor=50, intimacy=40,
            )
            handler = DebugCommandHandler(plugin)
            event = AstrMessageEvent(role="user", sender_id="u1")
            return await _collect(lambda: handler.debug_memory(event))

        output = asyncio.run(run())
        self.assertIn("【记忆概览】", output)
        self.assertIn("当前隐私级别为完全保密，暂不展示情感状态与记忆内容。", output)
        self.assertNotIn("草莓蛋糕", output)
        self.assertNotIn("【状态】", output)


class TestRecentMemoryInjection(unittest.TestCase):
    @staticmethod
    def _prepare():
        async def run():
            plugin, _state = await _make_plugin()
            await plugin.memory_system.add_interaction(
                "u1", "今天有点累", "休息一下吧", 1, {"sadness": 1},
                favor=20, intimacy=10,
            )
            return plugin

        return asyncio.run(run())

    def test_recent_recap_added_when_context_trimmed(self):
        plugin = self._prepare()

        async def run():
            event = _user_event("u1")
            req = ProviderRequest()
            req.contexts = [{"role": "user", "content": "旧话题"}]
            req.conversation = types.SimpleNamespace(
                persona_id=None, updated_at=time.time() - 3 * 3600
            )
            await plugin.inject_enhanced_context(event, req)
            return req

        req = asyncio.run(run())
        text = req.extra_user_content_parts[0].text
        self.assertIn("【最近互动回顾（保持对话连续性，仅供参考）】", text)
        self.assertIn("今天有点累", text)
        self.assertEqual(req.system_prompt, "")
        self.assertEqual(req.contexts, [])

    def test_recent_recap_added_when_context_empty(self):
        plugin = self._prepare()

        async def run():
            event = _user_event("u1")
            req = ProviderRequest()
            req.contexts = []
            await plugin.inject_enhanced_context(event, req)
            return req

        req = asyncio.run(run())
        self.assertIn("【最近互动回顾", req.extra_user_content_parts[0].text)
        self.assertIn("今天有点累", req.extra_user_content_parts[0].text)

    def test_recent_recap_not_added_with_normal_context(self):
        plugin = self._prepare()

        async def run():
            event = _user_event("u1")
            req = ProviderRequest()
            req.contexts = [{"role": "user", "content": "刚才的话题"}]
            req.conversation = types.SimpleNamespace(
                persona_id=None, updated_at=time.time()
            )
            await plugin.inject_enhanced_context(event, req)
            return req

        req = asyncio.run(run())
        self.assertNotIn("【最近互动回顾", req.extra_user_content_parts[0].text)
        self.assertEqual(req.contexts, [{"role": "user", "content": "刚才的话题"}])


class TestMemoryWriteDecision(unittest.TestCase):
    def test_add_interaction_returns_write_decision(self):
        async def run():
            mem = EnhancedMemorySystem(None, significance_threshold=5)
            low = await mem.add_interaction(
                "u1", "今天天气不错", "是呢", 1, {"joy": 1}, favor=20, intimacy=10
            )
            high = await mem.add_interaction(
                "u1", "我喜欢草莓蛋糕", "记住啦", 10, {"favor": 2, "joy": 2},
                favor=20, intimacy=10,
            )
            return low, high, len(mem._long_term_memory.get("u1", []))

        low, high, long_term_count = asyncio.run(run())
        expected_threshold = relationship_style.effective_threshold(5, 20, 10)
        self.assertEqual(low["threshold"], expected_threshold)
        self.assertFalse(low["written"])
        self.assertTrue(high["written"])
        self.assertEqual(high["threshold"], expected_threshold)
        self.assertEqual(long_term_count, 1)


class TestMemoryRecallReadonly(unittest.TestCase):
    def test_build_memory_context_record_recall_flag(self):
        async def run():
            mem = EnhancedMemorySystem(None, significance_threshold=5)
            await mem.add_interaction(
                "u1", "我最喜欢草莓蛋糕", "记住啦", 6,
                {"favor": 2, "joy": 2}, favor=50, intimacy=40,
            )
            record = mem._long_term_memory["u1"][0]
            await mem.build_memory_context(
                "u1", "蛋糕", favor=50, intimacy=40, record_recall=False
            )
            preview_state = (record.recall_count, record.last_recalled_at)
            await mem.build_memory_context("u1", "蛋糕", favor=50, intimacy=40)
            production_state = (record.recall_count, record.last_recalled_at)
            return preview_state, production_state

        preview_state, production_state = asyncio.run(run())
        self.assertEqual(preview_state, (0, 0.0), "预览不得改动记忆召回元数据")
        self.assertEqual(production_state[0], 1)
        self.assertGreater(production_state[1], 0)

    def test_recent_context_truncates_long_messages(self):
        long_msg = "测" * 100

        async def run():
            mem = EnhancedMemorySystem(None, significance_threshold=5)
            await mem.add_interaction(
                "u1", long_msg, long_msg, 6, {"joy": 1}, favor=50, intimacy=40
            )
            return await mem.get_recent_context("u1")

        text = asyncio.run(run())
        self.assertIn("【近期对话记忆（最近 1 条）】", text)
        self.assertNotIn(long_msg, text)
        self.assertIn("…", text)

    def test_long_term_preview_lists_recent_entries(self):
        async def run():
            mem = EnhancedMemorySystem(None, significance_threshold=5)
            await mem.add_interaction(
                "u1", "我最喜欢草莓蛋糕", "记住啦", 6,
                {"favor": 2, "joy": 2}, favor=50, intimacy=40,
            )
            return await mem.get_long_term_preview("u1", limit=5)

        text = asyncio.run(run())
        self.assertIn("【长期记忆（最近 1 条）】", text)
        self.assertIn("意义 6/10", text)
        self.assertIn("草莓蛋糕", text)

    def test_preview_helpers_hide_metrics_for_user_view(self):
        async def run():
            mem = EnhancedMemorySystem(None, significance_threshold=5)
            await mem.add_interaction(
                "u1", "我最喜欢草莓蛋糕", "记住啦", 6,
                {"favor": 2, "joy": 2}, favor=50, intimacy=40,
            )
            recent = await mem.get_recent_context("u1", include_metrics=False)
            long_term = await mem.get_long_term_preview(
                "u1", include_metrics=False
            )
            return recent, long_term

        recent, long_term = asyncio.run(run())
        self.assertIn("我最喜欢草莓蛋糕", recent)
        self.assertNotIn("情感意义", recent)
        self.assertIn("草莓蛋糕", long_term)
        self.assertNotIn("意义 6/10", long_term)


class TestPreviewQueryOverride(unittest.TestCase):
    def test_preview_query_and_recall_flags(self):
        class _Memory:
            def __init__(self):
                self.calls = []

            async def build_memory_context(self, **kwargs):
                self.calls.append(dict(kwargs))
                return "mem"

        async def run():
            memory = _Memory()
            plugin = EmotionAIProPlugin.__new__(EmotionAIProPlugin)
            plugin.config = PluginConfig(
                enable_memory_recall=True, mood_memory_bias=False
            )
            plugin.memory_system = memory
            plugin.get_mood_sync = lambda: GlobalMood()
            state = EnhancedEmotionalState(user_key="u1")
            event = AstrMessageEvent(sender_id="u1", message_str="真实问题")
            await plugin._build_memory_context(event, state)
            await plugin._build_memory_context(
                event, state, query="", record_recall=False
            )
            return memory.calls

        calls = asyncio.run(run())
        self.assertEqual(calls[0]["query"], "真实问题")
        self.assertNotIn("record_recall", calls[0])
        self.assertEqual(calls[1]["query"], "")
        self.assertIs(calls[1].get("record_recall"), False)


if __name__ == "__main__":
    unittest.main()
