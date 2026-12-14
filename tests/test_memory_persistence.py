# tests/test_memory_persistence.py
"""短期记忆持久化与重要事件口径回归测试。

覆盖：
1. 短期记忆写入磁盘并在重启后恢复（包括未达长期阈值的普通互动）；
2. 短期记忆窗口过滤与每用户条数上限；
3. 旧存档无短期记忆文件时，用窗口内的长期记录补种；
4. 重要事件（意义≥7）从持久化长期记忆统计，按用户区分、重启不丢。
"""
import asyncio
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tests.astrbot_stub  # noqa: F401
import tests.bootstrap  # noqa: F401

from emotionai_pro.constants import PathConstants  # noqa: E402
from emotionai_pro.memory import (  # noqa: E402
    IMPORTANT_SIGNIFICANCE_THRESHOLD,
    SHORT_TERM_LIMIT_PER_USER,
    SHORT_TERM_RETENTION_HOURS,
    EnhancedMemorySystem,
    InteractionRecord,
)
from emotionai_pro.storage import UserStateRepository  # noqa: E402


def _make_record(msg, timestamp, significance=8):
    return InteractionRecord(
        user_msg=msg,
        ai_response="回复",
        timestamp=timestamp,
        significance=significance,
        emotional_changes={"favor": 1},
        valence=1,
        kind="event",
    )


class TestShortTermPersistence(unittest.TestCase):
    def test_short_term_persists_across_restart(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                mem1 = EnhancedMemorySystem(
                    UserStateRepository(data_dir), significance_threshold=5
                )
                try:
                    await mem1.add_interaction(
                        "u1", "今天有点累", "休息一下吧", 1, {"sadness": 1},
                        favor=20, intimacy=10,
                    )
                    result = await mem1.add_interaction(
                        "u1", "我喜欢草莓蛋糕", "记住啦", 8, {"favor": 2, "joy": 2},
                        favor=20, intimacy=10,
                    )
                finally:
                    await mem1.close()

                short_file = data_dir / PathConstants.SHORT_TERM_MEMORY_FILE
                short_exists = short_file.exists()

                mem2 = EnhancedMemorySystem(
                    UserStateRepository(data_dir), significance_threshold=5
                )
                try:
                    await mem2.ensure_loaded()
                    stats = await mem2.get_user_memory_stats("u1")
                    recent_text = await mem2.get_recent_context("u1")
                finally:
                    await mem2.close()

                return result, short_exists, stats, recent_text

        result, short_exists, stats, recent_text = asyncio.run(run())
        self.assertTrue(short_exists, "短期记忆应持久化为独立文件")
        self.assertTrue(result["written"])
        self.assertEqual(stats["long_term_count"], 1)
        self.assertEqual(stats["recent_count"], 2, "普通互动与重要互动都应恢复短期记忆")
        self.assertEqual(stats["important_count"], 1)
        self.assertIn("今天有点累", recent_text)
        self.assertIn("我喜欢草莓蛋糕", recent_text)

    def test_short_term_limit_and_retention(self):
        async def run():
            mem = EnhancedMemorySystem(None, significance_threshold=5)
            try:
                for index in range(SHORT_TERM_LIMIT_PER_USER + 2):
                    await mem.add_interaction(
                        "u1", f"msg{index}", "ok", 1, {"joy": 0},
                        favor=20, intimacy=10,
                    )
                stats = await mem.get_user_memory_stats("u1")
                kept = list(mem._short_term_memory.get("u1", []))

                now = time.time()
                old = _make_record(
                    "过期消息",
                    now - (SHORT_TERM_RETENTION_HOURS + 1) * 3600,
                )
                mem._short_term_memory["old_user"] = [old]
                mem._short_term_memory["u1"] = [old] + kept[-1:]
                removed = mem._prune_short_term_memory()
                return stats["recent_count"], kept, mem._short_term_memory, removed
            finally:
                await mem.close()

        recent_count, kept, after, removed = asyncio.run(run())
        self.assertEqual(recent_count, SHORT_TERM_LIMIT_PER_USER)
        self.assertEqual(len(kept), SHORT_TERM_LIMIT_PER_USER)
        self.assertEqual(kept[0].user_msg, "msg2")
        self.assertEqual(kept[-1].user_msg, f"msg{SHORT_TERM_LIMIT_PER_USER + 1}")
        self.assertEqual(removed, 2)
        self.assertNotIn("old_user", after)
        self.assertEqual(len(after["u1"]), 1)

    def test_seed_short_term_from_legacy_long_term(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                repo = UserStateRepository(data_dir)
                now = time.time()
                record_recent = _make_record("最近的重要互动", now - 600)
                record_old = _make_record(
                    "很久以前的重要互动",
                    now - (SHORT_TERM_RETENTION_HOURS + 2) * 3600,
                )
                await repo.save_memory_data({
                    "u1": [record_old.to_dict(), record_recent.to_dict()]
                })

                mem = EnhancedMemorySystem(repo, significance_threshold=5)
                try:
                    await mem.ensure_loaded()
                    stats = await mem.get_user_memory_stats("u1")
                    recent_text = await mem.get_recent_context("u1")
                finally:
                    await mem.close()
                short_file = data_dir / PathConstants.SHORT_TERM_MEMORY_FILE
                return stats, recent_text, short_file.exists()

        stats, recent_text, short_exists = asyncio.run(run())
        self.assertEqual(stats["long_term_count"], 2)
        self.assertEqual(stats["recent_count"], 1, "只补种仍在 72 小时窗口内的记录")
        self.assertEqual(stats["important_count"], 2)
        self.assertIn("最近的重要互动", recent_text)
        self.assertNotIn("很久以前的重要互动", recent_text)
        self.assertTrue(short_exists, "补种后的短期记忆应写盘")


class TestImportantEvents(unittest.TestCase):
    def test_important_events_are_per_user_and_survive_restart(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                mem1 = EnhancedMemorySystem(
                    UserStateRepository(data_dir), significance_threshold=5
                )
                try:
                    await mem1.add_interaction(
                        "u1", "重要一", "好", 8, {"favor": 2}, favor=0, intimacy=0
                    )
                    await mem1.add_interaction(
                        "u1", "重要二", "好", 9, {"favor": 2}, favor=0, intimacy=0
                    )
                    await mem1.add_interaction(
                        "u1", "普通一", "好", 5, {"joy": 1}, favor=0, intimacy=0
                    )
                    await mem1.add_interaction(
                        "u2", "他人的重要事", "好", 8, {"favor": 2}, favor=0, intimacy=0
                    )
                finally:
                    await mem1.close()

                mem2 = EnhancedMemorySystem(
                    UserStateRepository(data_dir), significance_threshold=5
                )
                try:
                    await mem2.ensure_loaded()
                    stats_u1 = await mem2.get_user_memory_stats("u1")
                    stats_u2 = await mem2.get_user_memory_stats("u2")
                    context_u1 = mem2.get_relationship_context("u1")
                finally:
                    await mem2.close()
                return stats_u1, stats_u2, context_u1

        stats_u1, stats_u2, context_u1 = asyncio.run(run())
        self.assertEqual(stats_u1["long_term_count"], 3)
        self.assertEqual(
            stats_u1["important_count"], 2,
            f"意义≥{IMPORTANT_SIGNIFICANCE_THRESHOLD} 的持久化事件都应计入",
        )
        self.assertEqual(stats_u2["important_count"], 1)
        self.assertIn("近期重要互动: 2次", context_u1)
        self.assertNotIn("重要时刻", context_u1)

    def test_no_volatile_important_heap_dependency(self):
        async def run():
            mem = EnhancedMemorySystem(None, significance_threshold=5)
            try:
                return (
                    hasattr(mem, "important_events"),
                    hasattr(mem, "important_events_lock"),
                )
            finally:
                await mem.close()

        has_heap, has_lock = asyncio.run(run())
        self.assertFalse(has_heap)
        self.assertFalse(has_lock)


if __name__ == "__main__":
    unittest.main()
