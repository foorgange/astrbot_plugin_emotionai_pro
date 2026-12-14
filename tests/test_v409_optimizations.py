# tests/test_v409_optimizations.py
"""v4.0.9 性能/代码优化回归测试

锁定以下优化的**行为等价性**，防止后续改动把语义改回去：
- cache: _estimate_size 复用、cleanup_expired 单遍历、get_stats 用 nlargest
- models: get_dominant 单遍历、预编译正则、apply_update、get_summary
- global_mood: 关键词「担心」不再被覆盖、_recompute 与 8 维口径一致
- storage: 保存路径 bytes 写入 + 校验和一致性
"""
import asyncio
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tests.bootstrap  # noqa: F401

from emotionai_pro.models import EmotionalMetrics, EnhancedEmotionalState, TextDescriptions
from emotionai_pro.config import PluginConfig
from emotionai_pro.managers import RankingManager, UserStateManager
from emotionai_pro.global_mood import (
    GlobalMood, apply_mood_update, compute_mood_signal, _MOOD_KEYWORD_MAP,
)
from emotionai_pro.cache import LRUCacheShard, ShardedTTLCache
from emotionai_pro.storage import AtomicJSONStorage, UserStateRepository


class TestBedEmotionMetricsOptimized(unittest.TestCase):
    """models.EmotionalMetrics 优化后的行为等价性"""

    def test_get_dominant_single(self):
        self.assertEqual(EmotionalMetrics(joy=50).get_dominant(), "喜悦")
        self.assertEqual(EmotionalMetrics(anger=80).get_dominant(), "愤怒")
        self.assertEqual(EmotionalMetrics().get_dominant(), "中立")

    def test_get_dominant_tie_is_composite(self):
        """并列最高值返回复合描述（与旧实现一致）"""
        m = EmotionalMetrics(joy=30, trust=30)
        self.assertEqual(m.get_dominant(), "复合(喜悦+信任)")

    def test_get_dominant_category_not_key(self):
        """回归：max 必须取 values 而非 dict 键（曾误用 max(dict) 返回键名）"""
        m = EmotionalMetrics(trust=5, joy=90)
        self.assertEqual(m.get_dominant(), "喜悦")

    def test_emotion_values_mapping(self):
        m = EmotionalMetrics(joy=1, trust=2, fear=3, surprise=4,
                             sadness=5, disgust=6, anger=7, anticipation=8)
        self.assertEqual(
            m.emotion_values(),
            {"joy": 1, "trust": 2, "fear": 3, "surprise": 4,
             "sadness": 5, "disgust": 6, "anger": 7, "anticipation": 8},
        )

    def test_emotion_fields_match_names(self):
        """EMOTION_FIELDS 必须与 EMOTION_NAMES 键集合一致"""
        self.assertEqual(set(EmotionalMetrics.EMOTION_FIELDS),
                         set(EmotionalMetrics.EMOTION_NAMES.keys()))

    def test_get_summary_consistent(self):
        m = EmotionalMetrics(joy=10, trust=20, anger=5)
        s = m.get_summary()
        self.assertEqual(s['total_intensity'], 35)
        self.assertEqual(s['positive_balance'], (10 + 20) - 5)
        self.assertEqual(s['dominant'], "信任")

    def test_apply_update_valid(self):
        m = EmotionalMetrics(joy=10)
        m.apply_update({"joy": 20, "anger": 30})
        self.assertEqual(m.joy, 30)
        self.assertEqual(m.anger, 30)

    def test_apply_update_clamps(self):
        m = EmotionalMetrics(joy=95)
        m.apply_update({"joy": 50})
        self.assertEqual(m.joy, 100)
        m.apply_update({"anger": -20})
        self.assertEqual(m.anger, 0)

    def test_apply_update_unknown_dimension_ignored(self):
        m = EmotionalMetrics(joy=10)
        m.apply_update({"not_a_dim": 5, "joy": 5})
        self.assertEqual(m.joy, 15)
        self.assertFalse(hasattr(m, "not_a_dim"))


class TestPrecompiledTextPatterns(unittest.TestCase):
    """预编译正则后校验行为不变"""

    def test_valid_chinese_punctuation_accepted(self):
        self.assertTrue(TextDescriptions.is_valid_attitude("俏皮调侃带点宠溺"))
        self.assertTrue(TextDescriptions.is_valid_attitude("温柔，体贴。"))
        self.assertTrue(TextDescriptions.is_valid_attitude("亲昵！"))

    def test_over_length_rejected(self):
        self.assertFalse(TextDescriptions.is_valid_attitude("好" * 51))
        self.assertTrue(TextDescriptions.is_valid_attitude("好" * 50))

    def test_relationship_limit_is_80(self):
        self.assertTrue(TextDescriptions.is_valid_relationship("好" * 80))
        self.assertFalse(TextDescriptions.is_valid_relationship("好" * 81))

    def test_update_attitude_raises_on_invalid(self):
        td = TextDescriptions()
        with self.assertRaises(ValueError):
            td.update_attitude("a" * 100)
        td.update_attitude("温和")
        self.assertEqual(td.attitude, "温和")

    def test_invalid_restored_to_default_on_init(self):
        td = TextDescriptions(attitude="x" * 100, relationship="y" * 200)
        self.assertEqual(td.attitude, "中立")
        self.assertEqual(td.relationship, "陌生人")


class TestGlobalMoodOptimized(unittest.TestCase):

    def test_recompute_matches_manual(self):
        m = GlobalMood(emotions=EmotionalMetrics(anger=80))
        m._recompute()
        self.assertEqual(m.intensity, 0.8)
        self.assertEqual(m.dominant_emotion, "愤怒")
        e = m.emotions
        expected = round(max(e.joy, e.trust, e.fear, e.surprise,
                             e.sadness, e.disgust, e.anger, e.anticipation) / 100.0, 2)
        self.assertEqual(m.intensity, expected)

    def test_dont_worry_keyword_not_overwritten(self):
        """回归：'担心' 曾被重复定义导致 trust 信号丢失"""
        delta = _MOOD_KEYWORD_MAP["担心"]
        self.assertIn("trust", delta, "'担心' 应保留 trust 信号")
        self.assertIn("fear", delta)

    def test_compute_signal_dont_worry(self):
        sig = compute_mood_signal("我很担心你")
        self.assertGreater(sig.get("trust", 0), 0)
        self.assertGreater(sig.get("fear", 0), 0)

    def test_compute_signal_empty(self):
        self.assertEqual(compute_mood_signal(""), {})
        self.assertEqual(compute_mood_signal("   "), {})

    def test_compute_signal_clamped(self):
        sig = compute_mood_signal("讨厌讨厌讨厌讨厌讨厌讨厌")
        self.assertLessEqual(abs(sig.get("disgust", 0)), 3)

    def test_apply_update_shifts_mood(self):
        m = GlobalMood(emotions=EmotionalMetrics(joy=20))
        apply_mood_update(m, {"anger": 3})
        self.assertGreater(m.emotions.anger, 0)
        self.assertLess(m.emotions.joy, 20)


class TestCacheOptimized(unittest.TestCase):

    def test_estimate_size_reuse_equivalent(self):
        """set 复用一个估算值，结果应与逐个估算一致"""
        async def run():
            shard = LRUCacheShard(max_size=10)
            await shard.set("k1", "v" * 100)
            await shard.set("k2", {"a": "b"})
            expected = shard._estimate_size("k1", "v" * 100) + shard._estimate_size("k2", {"a": "b"})
            self.assertEqual(shard.total_size, expected)
        asyncio.run(run())

    def test_overwrite_keeps_size_consistent(self):
        async def run():
            shard = LRUCacheShard(max_size=10)
            await shard.set("k", "x" * 100)
            after_first = shard.total_size
            await shard.set("k", "y" * 10)  # 覆盖为更小值
            self.assertLess(shard.total_size, after_first)
            self.assertEqual(shard.total_size, shard._estimate_size("k", "y" * 10))
        asyncio.run(run())

    def test_cleanup_expired_frees_size(self):
        async def run():
            shard = LRUCacheShard(max_size=10)
            await shard.set("alive", "a" * 50, ttl=1000)
            await shard.set("dead", "d" * 50, ttl=-1)  # 立即过期
            cleaned, freed = await shard.cleanup_expired()
            self.assertEqual(cleaned, 1)
            self.assertGreater(freed, 0)
            self.assertEqual(shard.total_size, shard._estimate_size("alive", "a" * 50))
        asyncio.run(run())

    def test_total_size_never_negative(self):
        async def run():
            shard = LRUCacheShard(max_size=10)
            await shard.set("k", "v", ttl=-1)
            await shard.cleanup_expired()
            self.assertGreaterEqual(shard.total_size, 0)
        asyncio.run(run())

    def test_get_stats_hot_keys_sorted_desc(self):
        async def run():
            cache = ShardedTTLCache(max_size=64, shard_count=4)
            try:
                for _ in range(5):
                    await cache.get("hot")
                await cache.get("cold")
                stats = await cache.get_stats()
                counts = [h["access_count"] for h in stats["hot_keys"]]
                self.assertEqual(counts, sorted(counts, reverse=True))
                self.assertEqual(stats["hot_keys"][0]["key"], "hot")
            finally:
                await cache.close()
        asyncio.run(run())


class TestUserStateSaving(unittest.TestCase):
    def _with_manager(self, body, **config):
        async def run():
            repository = AsyncMock()
            manager = UserStateManager(repository, PluginConfig(**config))
            try:
                await body(manager, repository)
            finally:
                await manager.close()
        asyncio.run(run())

    def test_dirty_limit_flushes_without_deadlock(self):
        async def body(manager, repository):
            state = EnhancedEmotionalState(user_key="session_user")
            await asyncio.wait_for(
                manager.update_user_state(state.user_key, state), timeout=1
            )
            repository.save_updated_user_states_only.assert_awaited_once_with(
                {state.user_key: state}
            )
            self.assertEqual(manager.dirty_keys, set())
            self.assertEqual(manager.user_id_index["user"], state.user_key)
        self._with_manager(body, max_dirty_keys=1)

    def test_dirty_limit_persists_state_to_disk(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                repository = UserStateRepository(Path(directory))
                manager = UserStateManager(repository, PluginConfig(max_dirty_keys=1))
                try:
                    state = EnhancedEmotionalState(user_key="user")
                    state.favor = 15
                    await asyncio.wait_for(
                        manager.update_user_state(state.user_key, state), timeout=2
                    )
                    reloaded = await UserStateRepository(Path(directory)).get_user_state(state.user_key)
                    self.assertIsNotNone(reloaded)
                    self.assertEqual(reloaded.favor, 15)
                finally:
                    await manager.close()
        asyncio.run(run())

    def test_close_retries_cancelled_auto_save(self):
        async def body(manager, repository):
            state = EnhancedEmotionalState(user_key="user")
            await manager.update_user_state(state.user_key, state)
            started = asyncio.Event()
            never_finish = asyncio.Event()

            async def save(states):
                if repository.save_updated_user_states_only.await_count == 1:
                    started.set()
                    await never_finish.wait()

            repository.save_updated_user_states_only.side_effect = save
            await asyncio.wait_for(started.wait(), timeout=1)
            await asyncio.wait_for(manager.close(), timeout=1)
            self.assertEqual(repository.save_updated_user_states_only.await_count, 2)
            self.assertEqual(manager.dirty_keys, set())
            self.assertTrue(manager.auto_save_task.done())
            self.assertTrue(manager.monitor_task.done())
        self._with_manager(body, auto_save_interval=0)

    def test_below_limit_defers_write_until_flush(self):
        async def body(manager, repository):
            state = EnhancedEmotionalState(user_key="user")
            await manager.update_user_state(state.user_key, state)
            repository.save_updated_user_states_only.assert_not_awaited()
            await manager.force_save()
            repository.save_updated_user_states_only.assert_awaited_once_with(
                {state.user_key: state}
            )
            await manager.force_save()
            self.assertEqual(repository.save_updated_user_states_only.await_count, 1)
        self._with_manager(body)

    def test_cancelled_save_restores_dirty_keys_and_propagates(self):
        async def body(manager, repository):
            state = EnhancedEmotionalState(user_key="user")
            await manager.update_user_state(state.user_key, state)
            repository.save_updated_user_states_only.side_effect = asyncio.CancelledError
            with self.assertRaises(asyncio.CancelledError):
                await manager.force_save()
            self.assertEqual(manager.dirty_keys, {state.user_key})
            self.assertEqual(manager.save_count, 0)
            repository.save_updated_user_states_only.side_effect = None
            await manager.force_save()
            self.assertEqual(manager.dirty_keys, set())
            self.assertEqual(manager.save_count, 1)
        self._with_manager(body)

    def test_cancelled_cache_read_restores_dirty_keys(self):
        async def body(manager, repository):
            state = EnhancedEmotionalState(user_key="user")
            await manager.update_user_state(state.user_key, state)
            with patch.object(manager.cache, "get", side_effect=asyncio.CancelledError):
                with self.assertRaises(asyncio.CancelledError):
                    await manager.force_save()
            self.assertEqual(manager.dirty_keys, {state.user_key})
            await manager.force_save()
            repository.save_updated_user_states_only.assert_awaited_once_with(
                {state.user_key: state}
            )
        self._with_manager(body)

    def test_cache_read_failure_retries_only_failed_user(self):
        async def body(manager, repository):
            first = EnhancedEmotionalState(user_key="first")
            second = EnhancedEmotionalState(user_key="second")
            await manager.update_user_state(first.user_key, first)
            await manager.update_user_state(second.user_key, second)
            original_get = manager.cache.get

            async def get(key):
                if key == "state_first":
                    raise OSError("temporary read failure")
                return await original_get(key)

            with patch.object(manager.cache, "get", side_effect=get):
                await manager.force_save()
            repository.save_updated_user_states_only.assert_awaited_once_with(
                {second.user_key: second}
            )
            self.assertEqual(manager.dirty_keys, {first.user_key})
            await manager.force_save()
            repository.save_updated_user_states_only.assert_awaited_with(
                {first.user_key: first}
            )
            self.assertEqual(manager.dirty_keys, set())
        self._with_manager(body)

    def test_save_failure_preserves_new_dirty_keys(self):
        async def body(manager, repository):
            first = EnhancedEmotionalState(user_key="first")
            second = EnhancedEmotionalState(user_key="second")
            await manager.update_user_state(first.user_key, first)

            async def fail_after_update(states):
                await manager.update_user_state(second.user_key, second)
                raise OSError("temporary write failure")

            repository.save_updated_user_states_only.side_effect = fail_after_update
            await manager.force_save()
            self.assertEqual(manager.dirty_keys, {first.user_key, second.user_key})
            repository.save_updated_user_states_only.side_effect = None
            await manager.force_save()
            repository.save_updated_user_states_only.assert_awaited_with(
                {first.user_key: first, second.user_key: second}
            )
            self.assertEqual(manager.dirty_keys, set())
        self._with_manager(body)

    def test_update_during_save_remains_dirty(self):
        async def body(manager, repository):
            state = EnhancedEmotionalState(user_key="user")
            await manager.update_user_state(state.user_key, state)

            async def update_during_save(states):
                state.favor = 10
                await manager.update_user_state(state.user_key, state)

            repository.save_updated_user_states_only.side_effect = update_during_save
            await manager.force_save()
            self.assertEqual(manager.dirty_keys, {state.user_key})
            repository.save_updated_user_states_only.side_effect = None
            await manager.force_save()
            self.assertEqual(manager.dirty_keys, set())
        self._with_manager(body)


class TestRankingWarmCache(unittest.TestCase):
    def _with_ranking(self, body, states):
        async def run():
            user_manager = AsyncMock()
            user_manager.repository.get_all_user_states.return_value = states
            ranking = RankingManager(user_manager)
            try:
                await body(ranking, user_manager.repository)
            finally:
                await ranking.cache.close()
        asyncio.run(run())

    def test_warm_cache_reuses_largest_ranking(self):
        states = {}
        for i in range(25):
            state = EnhancedEmotionalState(user_key=f"user_{i}")
            state.favor = i // 2
            state.intimacy = i % 3
            state.stats.total_count = i
            states[state.user_key] = state

        async def body(ranking, repository):
            expected = {}
            for reverse in (True, False):
                ordered = sorted(states.values(), key=lambda state: (
                    (state.favor * 0.6 + state.intimacy * 0.4)
                    * (1 + min(1.0, state.stats.total_count / 100.0) * 0.1)
                ), reverse=reverse)
                expected[reverse] = [state.user_key for state in ordered]
            await ranking.warm_cache()
            self.assertEqual(repository.get_all_user_states.await_count, 2)
            for limit in (5, 10, 20):
                for reverse in (True, False):
                    entries = await ranking.get_enhanced_ranking(limit, reverse)
                    self.assertEqual([entry.user_key for entry in entries], expected[reverse][:limit])
                    self.assertEqual([entry.rank for entry in entries], list(range(1, limit + 1)))
            await ranking.warm_cache()
            self.assertEqual(repository.get_all_user_states.await_count, 2)
        for hash_available in (True, False):
            with self.subTest(hash_available=hash_available):
                with patch("emotionai_pro.cache.XXHASH_AVAILABLE", hash_available):
                    self._with_ranking(body, states)

    def test_empty_ranking_is_cached(self):
        async def body(ranking, repository):
            self.assertEqual(await ranking.get_enhanced_ranking(), [])
            self.assertEqual(await ranking.get_enhanced_ranking(), [])
            repository.get_all_user_states.assert_awaited_once()
        self._with_ranking(body, {})


class TestStorageOptimized(unittest.TestCase):

    def test_save_writes_valid_utf8_and_checksum(self):
        async def run():
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "data.json"
                st = AtomicJSONStorage(path)
                data = {"名字": "小助手", "值": 42}
                await st.save(data)

                raw = path.read_bytes()
                # 校验和文件应与落盘字节的 md5 一致
                checksum_file = path.with_suffix('.checksum')
                if checksum_file.exists():
                    stored = checksum_file.read_text(encoding='utf-8').strip()
                    self.assertIn(hashlib.md5(raw).hexdigest(), stored)

                # 内容是合法 JSON 且能往返
                loaded = json.loads(raw.decode('utf-8'))
                self.assertEqual(loaded, data)
        asyncio.run(run())

    def test_backup_created_on_second_save(self):
        async def run():
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "data.json"
                st = AtomicJSONStorage(path)
                await st.save({"v": 1})
                await st.save({"v": 2})
                self.assertTrue(path.with_suffix('.bak').exists())
                self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {"v": 2})
        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
