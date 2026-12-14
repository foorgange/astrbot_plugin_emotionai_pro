# command_handlers.py
import re
import time
from typing import Any, AsyncGenerator

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent

from .models import EnhancedEmotionalState
from .config import PrivacyLevel
from .global_mood import preview_time_decayed, MOOD_TIME_DECAY_UNIT
from . import relationship_style
from .memory import IMPORTANT_SIGNIFICANCE_THRESHOLD


_DEBUG_UPDATE_SOURCE_LABELS = {
    "llm_analysis": "专家 LLM",
    "smart_fallback": "本地兜底（smart_fallback）",
    "emergency_fallback": "紧急兜底（emergency_fallback）",
    "empty": "分析返回空结果",
    "error": "分析异常",
}
_DEBUG_CHANGE_LABELS = {
    "favor": "好感",
    "intimacy": "亲密",
    "joy": "喜悦",
    "trust": "信任",
    "fear": "恐惧",
    "surprise": "惊讶",
    "sadness": "悲伤",
    "disgust": "厌恶",
    "anger": "愤怒",
    "anticipation": "期待",
}


def markdown_hard_breaks(text: str) -> str:
    """把单换行升级成 markdown 硬换行（行尾补两个空格，v4.2.9）

    AstrBot 的文转图模板用 marked.js 渲染 markdown（``base.html`` 里
    ``contentElement.innerHTML = marked.parse(source)``），按 CommonMark
    规则单个换行属于「软换行」、会被渲染成空格，整块面板会挤成一段；
    行尾两个空格才是硬换行。纯文本渲染器看不到行尾空格，所以这个转换
    对纯文本与 markdown 两条渲染路径都安全。

    空行（段落分隔）保持原样，只给「有内容的行」补标记。
    """
    return re.sub(r"(?<!\n)[ \t]*\n(?!\n)", "  \n", text)


def _format_duration(seconds: float) -> str:
    """秒数 → 「45 分钟」「3 小时」（心情命令用）"""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} 秒"
    if seconds < 3600:
        return f"{seconds // 60} 分钟"
    return f"{seconds // 3600} 小时"


def _format_relative_time(timestamp: float) -> str:
    """时间戳 → 「刚刚」「5 分钟前」「3 小时前」「2 天前」（心情命令用）"""
    delta = max(0.0, time.time() - timestamp)
    if delta < 60:
        return "刚刚"
    if delta < 3600:
        return f"{int(delta // 60)} 分钟前"
    if delta < 86400:
        return f"{int(delta // 3600)} 小时前"
    return f"{int(delta // 86400)} 天前"

class BaseCommandHandler:
    """基础命令处理器"""

    def __init__(self, plugin):
        self.plugin = plugin
        self.config = plugin.config
        self.user_manager = plugin.user_manager

    def _result(self, event: AstrMessageEvent, text: str):
        """统一输出出口：多行文本转成 markdown 安全换行后再发送"""
        return event.plain_result(markdown_hard_breaks(text))

    def _is_admin(self, event: AstrMessageEvent) -> bool:
        """检查管理员权限"""
        return event.role == "admin" or event.get_sender_id() in self.config.admin_qq_list

    def _admin_denied_message(self, event: AstrMessageEvent) -> str:
        """权限不足时给出可自助排查的提示

        历史坑：配置校验失败会让整份配置回退成默认值，admin_qq_list 变空，
        用户看到「需要管理员权限」却完全不知道原因（他明明在配置界面填了 QQ 号）。
        所以这里把**当前实际生效的管理员列表**和当前发送者 ID 一并打出来。
        """
        sender_id = event.get_sender_id()
        admins = self.config.admin_qq_list or []
        if admins:
            return (
                "【错误】需要管理员权限\n"
                f"当前发送者: {sender_id}\n"
                f"当前生效的管理员列表: {', '.join(str(a) for a in admins)}\n"
                "提示: 若上面没有你的 QQ 号，说明配置未生效——"
                "请检查插件配置里「管理员QQ号列表」是否已保存，"
                "并确认其它数值项（好感/亲密度上下限等）填写合法，"
                "否则整份配置会被判定无效而回退为默认值。"
            )
        return (
            "【错误】需要管理员权限\n"
            f"当前发送者: {sender_id}\n"
            "当前生效的管理员列表为空 —— 说明插件配置未能加载，"
            "已回退为默认配置。请检查插件配置界面中的数值项"
            "（好感度/亲密度上下限、单次变化范围等）是否填写合法。"
        )

    def _resolve_user_key(self, user_input: str) -> str:
        """解析用户标识符"""
        return self.user_manager.resolve_user_key(user_input, self.config.session_based)

class UserCommandHandler(BaseCommandHandler):
    """用户命令处理器"""
    
    def __init__(self, plugin):
        super().__init__(plugin)
        self.ranking_manager = plugin.ranking_manager
        self.weight_manager = plugin.weight_manager
        self.analyzer = plugin.analyzer
    
    async def show_emotional_state(self, event: AstrMessageEvent) -> AsyncGenerator[Any, None]:
        """显示情感状态"""
        user_key = self.plugin._get_user_key(event)
        state = await self.user_manager.get_user_state(user_key)
    
        # 获取基础情感状态文本
        response_text = self.plugin._format_emotional_state(state)
    
        # 在回复开头添加用户标识（压缩成短标签：长会话串在窄渲染器里会被折行撕碎）
        if '_' in user_key:
            try:
                session_id, user_id = user_key.split('_', 1)
                short_session = session_id.rsplit(':', 1)[-1]
                user_identifier = f"群聊 {short_session} · 用户 {user_id}"
            except ValueError:
                user_identifier = f"用户 {user_key}"
        else:
            user_identifier = f"用户 {user_key}"
    
        # 在原有回复前添加用户标识
        response_text = f"{user_identifier}\n\n{response_text}"
    
        yield self._result(event, response_text)
        event.stop_event()
    
    async def toggle_status_display(self, event: AstrMessageEvent) -> AsyncGenerator[Any, None]:
        """切换状态显示开关"""
        user_key = self.plugin._get_user_key(event)
        state = await self.user_manager.get_user_state(user_key)
        state.show_status = not state.show_status
        await self.user_manager.update_user_state(user_key, state)
        
        status_text = "开启" if state.show_status else "关闭"
        yield self._result(event, f"【状态显示】已{status_text}状态显示")
        event.stop_event()
    
    async def show_favor_ranking(self, event: AstrMessageEvent, num: str = "10") -> AsyncGenerator[Any, None]:
        """显示好感度排行榜"""
        try:
            limit = min(int(num), 20)
            if limit <= 0:
                raise ValueError
        except ValueError:
            yield self._result(event, "【错误】排行数量必须是一个正整数（最大20）。")
            event.stop_event()
            return

        rankings = await self.ranking_manager.get_enhanced_ranking(limit, True)
        
        if not rankings:
            yield self._result(event, "【排行榜】当前没有任何用户数据。")
            event.stop_event()
            return

        response_lines = [f"【情感状态 TOP {limit} 排行榜】"]
        for entry in rankings:
            trend = "↑" if entry.average_score > 0 else "↓"
            response_lines.append(
                f"{entry.rank}. {entry.display_name}\n"
                f"   综合 {entry.average_score:.1f} {trend} · 好感 {entry.favor} · 亲密 {entry.intimacy}\n"
                f"   态度：{entry.attitude}\n"
                f"   关系：{entry.relationship}"
            )
        
        yield self._result(event, "\n".join(response_lines))
        event.stop_event()
    
    async def show_negative_favor_ranking(self, event: AstrMessageEvent, num: str = "10") -> AsyncGenerator[Any, None]:
        """显示负好感排行榜"""
        try:
            limit = min(int(num), 20)
            if limit <= 0:
                raise ValueError
        except ValueError:
            yield self._result(event, "【错误】排行数量必须是一个正整数（最大20）。")
            event.stop_event()
            return

        rankings = await self.ranking_manager.get_enhanced_ranking(limit, False)
        
        if not rankings:
            yield self._result(event, "【排行榜】当前没有任何用户数据。")
            event.stop_event()
            return

        response_lines = [f"【情感状态 BOTTOM {limit} 排行榜】"]
        for entry in rankings:
            response_lines.append(
                f"{entry.rank}. {entry.display_name}\n"
                f"   综合 {entry.average_score:.1f} · 好感 {entry.favor} · 亲密 {entry.intimacy}\n"
                f"   态度：{entry.attitude}\n"
                f"   关系：{entry.relationship}"
            )
        
        yield self._result(event, "\n".join(response_lines))
        event.stop_event()
    
    async def show_relationship_stage(self, event: AstrMessageEvent) -> AsyncGenerator[Any, None]:
        """显示关系阶段详情"""
        user_key = self.plugin._get_user_key(event)
        state = await self.user_manager.get_user_state(user_key)
        
        # 这里需要原有的 weight_manager 逻辑，保持原有实现
        stage_info = self.weight_manager.get_stage_info(state)
        stage_advice = self.weight_manager.get_stage_progression_advice(state)
        
        response_lines = [
            "【关系发展阶段分析】",
            f"当前阶段：{stage_info['stage_name']}",
            f"阶段描述：{stage_info['description']}",
            f"权重：好感 {stage_info['favor_weight']*100:.0f}% · 亲密 {stage_info['intimacy_weight']*100:.0f}%",
            f"复合评分：{stage_info['composite_score']:.1f} / {stage_info['current_stage_threshold']}",
            f"阶段进度：{stage_info['progress_to_next']:.1f}%",
        ]
        
        # 添加过渡状态信息
        if stage_info['is_transitioning']:
            if stage_info.get('intimacy_gate_blocked'):
                # v4.1.0：亲密度门槛卡住时，以前会落进下面的「正在适应新阶段」
                # 分支，但过渡实际被门槛挡住了，那句话有误导。这里按门槛口径
                # 显示目标阶段与还差多少点，与【阶段进阶建议】保持同一套数字。
                gate = stage_info.get('intimacy_gate') or {}
                target_display = gate.get('to_stage') or '下一阶段'
                response_lines.extend([
                    "",
                    "【阶段过渡状态】",
                    f"目标阶段：{target_display}",
                    f"亲密度：{gate.get('current', 0)} / {gate.get('required', 0)}"
                    f"（还差 {gate.get('gap', 0)} 点）",
                    f"状态：亲密度未达标，过渡暂时卡住"
                ])
            elif stage_info['intimacy_boost_active']:
                response_lines.extend([
                    "",
                    "【阶段过渡状态】",
                    f"过渡进度：{stage_info['transition_progress']:.1f}%",
                    f"需要亲密度提升：{stage_info['needed_intimacy_boost']}点",
                    f"状态：正在适应新阶段"
                ])
            else:
                response_lines.extend([
                    "",
                    "【阶段过渡状态】",
                    f"状态：过渡完成，关系已稳定"
                ])
        
        response_lines.extend([
            "",
            "【阶段进阶建议】",
            stage_advice,
        ])
        
        yield self._result(event, "\n".join(response_lines))
        event.stop_event()

    async def show_global_mood(self, event: AstrMessageEvent) -> AsyncGenerator[Any, None]:
        """查看 bot 当前全局心情与最近三次变化原因（v4.1.5 新增，v4.1.6 改三次）"""
        if self.config.global_privacy_level == PrivacyLevel.FULL_SECRET:
            yield self._result(event, "【当前心情】*保密*")
            event.stop_event()
            return

        # 时间衰减是惰性的（只在下次更新时生效），查询时按同一套规则
        # 做只读预览，避免展示明显高估的存档强度
        mood = preview_time_decayed(self.plugin.get_mood_sync())
        mood_label = self.plugin._get_mood_label(mood.intensity, mood.dominant_emotion)

        lines = [
            "【当前心情】",
            f"主导情绪：{mood.dominant_emotion}（{mood_label}）",
            f"强度：{mood.intensity:.2f} / 1.0",
        ]

        # 静默较久时说明强度是衰减预览，避免用户误解为当前真实值
        if mood.updated_at > 0:
            silent = time.time() - mood.updated_at
            if silent >= MOOD_TIME_DECAY_UNIT:
                lines.append(f"（已静默 {_format_duration(silent)}，心情正在自行平复）")

        # 最近三次变化（v4.1.6）：新的在前。
        # 旧存档（v4.1.5 及之前）只有单条 last_change_reason、没有
        # mood_history，from_dict 会迁移成一条；这里再兜底一次，
        # 保证任何来源的心情对象都能展示。
        entries = [e for e in mood.mood_history if isinstance(e, dict)]
        if not entries and mood.last_change_reason:
            entries = [{"reason": mood.last_change_reason, "at": mood.last_change_at}]

        lines.extend(["", "【最近三次变化】"])
        if entries:
            for i, entry in enumerate(entries, 1):
                lines.append(f"{i}. {entry.get('reason', '')}")
                at = entry.get("at", 0)
                if isinstance(at, (int, float)) and not isinstance(at, bool) and at > 0:
                    lines.append(f"   （{_format_relative_time(at)}）")
        else:
            lines.append("还没有值得记录的心情变化")

        yield self._result(event, "\n".join(lines))
        event.stop_event()

class AdminCommandHandler(BaseCommandHandler):
    """管理员命令处理器"""
    
    def __init__(self, plugin):
        super().__init__(plugin)
        self.ranking_manager = plugin.ranking_manager
        self.weight_manager = plugin.weight_manager
        self.analyzer = plugin.analyzer

    async def set_favor(self, event: AstrMessageEvent, user_input: str, value: str) -> AsyncGenerator[Any, None]:
        """设置好感度"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
            
        if not user_input or not user_input.strip():
            yield self._result(event, "【错误】用户标识符不能为空")
            event.stop_event()
            return
            
        try:
            favor_value = int(value)
            if not self.config.favour_min <= favor_value <= self.config.favour_max:
                yield self._result(event, f"【错误】好感度值必须在 {self.config.favour_min} 到 {self.config.favour_max} 之间。")
                event.stop_event()
                return
        except ValueError:
            yield self._result(event, "【错误】好感度值必须是数字")
            event.stop_event()
            return
            
        # 解析用户标识符
        user_key = self._resolve_user_key(user_input)

        state = await self.user_manager.get_user_state(user_key)
        old_intimacy = state.intimacy
        state.favor = favor_value

        await self.user_manager.update_user_state(user_key, state)
        await self.plugin.invalidate_state_cache(user_key)

        mode_info = "（会话模式）" if self.config.session_based else ""
        message = f"【成功】用户 {user_input}{mode_info} 的好感度已设置为 {favor_value}"
        # v4.1.3：好感度转负 → 亲密度同步清零（模型层约束，见
        # EnhancedEmotionalState.__setattr__）。清零是静默发生的，
        # 这里补一句说明，免得下次看面板以为亲密度「莫名其妙没了」。
        if favor_value < 0 and old_intimacy:
            message += f"；好感度已为负，亲密度同步清零（原 {old_intimacy}）"
        yield self._result(event, message)
        event.stop_event()
    
    async def set_intimacy(self, event: AstrMessageEvent, user_input: str, value: str) -> AsyncGenerator[Any, None]:
        """设置亲密度"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
            
        if not user_input or not user_input.strip():
            yield self._result(event, "【错误】用户标识符不能为空")
            event.stop_event()
            return
            
        try:
            intimacy_value = int(value)
            if not self.config.intimacy_min <= intimacy_value <= self.config.intimacy_max:
                yield self._result(event, f"【错误】亲密度值必须在 {self.config.intimacy_min} 到 {self.config.intimacy_max} 之间。")
                event.stop_event()
                return
        except ValueError:
            yield self._result(event, "【错误】亲密度值必须是数字")
            event.stop_event()
            return
            
        # 解析用户标识符
        user_key = self._resolve_user_key(user_input)

        state = await self.user_manager.get_user_state(user_key)

        # v4.1.3：负好感阶段亲密度固定为 0，且规则高于管理员手动设置
        # （亲密度只在好感度为正时才累积）。真设了也会被模型层夹成 0，
        # 不如在这里讲清楚，免得提示「已设置成功」而实际是 0。
        if state.favor < 0:
            yield self._result(event, 
                f"【提示】用户 {user_input} 当前好感度为负（{state.favor}），"
                f"处于负好感阶段：亲密度固定为 0 且不随互动变化，无法手动设置。\n"
                f"可先用「设置好感」命令把好感度调到 0 以上，再设置亲密度。"
            )
            event.stop_event()
            return

        state.intimacy = intimacy_value

        await self.user_manager.update_user_state(user_key, state)
        await self.plugin.invalidate_state_cache(user_key)

        mode_info = "（会话模式）" if self.config.session_based else ""
        yield self._result(event, f"【成功】用户 {user_input}{mode_info} 的亲密度已设置为 {intimacy_value}")
        event.stop_event()
    
    async def set_attitude(self, event: AstrMessageEvent, user_input: str, attitude: str) -> AsyncGenerator[Any, None]:
        """设置态度"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
            
        if not user_input or not user_input.strip():
            yield self._result(event, "【错误】用户标识符不能为空")
            event.stop_event()
            return
            
        # 解析用户标识符
        user_key = self._resolve_user_key(user_input)

        state = await self.user_manager.get_user_state(user_key)
        try:
            state.descriptions.update_attitude(attitude)
        except ValueError as e:
            yield self._result(event, f"【错误】无效的态度描述格式：{e}")
            event.stop_event()
            return

        await self.user_manager.update_user_state(user_key, state)
        await self.plugin.invalidate_state_cache(user_key)

        mode_info = "（会话模式）" if self.config.session_based else ""
        yield self._result(event, f"【成功】用户 {user_input}{mode_info} 的态度已设置为 {attitude}")
        event.stop_event()
    
    async def set_relationship(self, event: AstrMessageEvent, user_input: str, relationship: str) -> AsyncGenerator[Any, None]:
        """设置关系"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
            
        if not user_input or not user_input.strip():
            yield self._result(event, "【错误】用户标识符不能为空")
            event.stop_event()
            return
            
        # 解析用户标识符
        user_key = self._resolve_user_key(user_input)

        state = await self.user_manager.get_user_state(user_key)
        try:
            state.descriptions.update_relationship(relationship)
        except ValueError as e:
            yield self._result(event, f"【错误】无效的关系描述格式：{e}")
            event.stop_event()
            return

        await self.user_manager.update_user_state(user_key, state)
        await self.plugin.invalidate_state_cache(user_key)

        mode_info = "（会话模式）" if self.config.session_based else ""
        yield self._result(event, f"【成功】用户 {user_input}{mode_info} 的关系已设置为 {relationship}")
        event.stop_event()
    
    async def set_global_privacy_level(self, event: AstrMessageEvent, level: str) -> AsyncGenerator[Any, None]:
        """设置全局隐私级别"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
        
        try:
            privacy_level = int(level)
            if not 0 <= privacy_level <= 2:
                raise ValueError
        except ValueError:
            yield self._result(event, "【错误】隐私级别必须是 0、1 或 2\n0=完全保密, 1=基础显示, 2=详细显示")
            event.stop_event()
            return
        
        # 更新全局配置
        self.config.global_privacy_level = PrivacyLevel(privacy_level)
        level_names = {0: "完全保密", 1: "基础显示", 2: "详细显示"}

        # 落盘持久化（避免重启后丢失）
        try:
            raw_config = self.plugin._get_raw_config()
            if raw_config is not None:
                raw_config.update({"global_privacy_level": privacy_level})
                await raw_config.save_config_async()
        except Exception as e:
            logger.error(f"隐私级别配置落盘失败: {e}")

        logger.info(f"管理员更新全局隐私级别: {level_names[privacy_level]}")
        yield self._result(event, f"【全局设置】隐私级别已设置为: {level_names[privacy_level]}（全员生效）")
        event.stop_event()
    
    async def reset_favor(self, event: AstrMessageEvent, user_input: str) -> AsyncGenerator[Any, None]:
        """重置用户好感度状态"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
            
        if not user_input or not user_input.strip():
            yield self._result(event, "【错误】用户标识符不能为空")
            event.stop_event()
            return
            
        # 解析用户标识符
        user_key = self._resolve_user_key(user_input)
        new_state = EnhancedEmotionalState(user_key=user_key)

        await self.user_manager.update_user_state(user_key, new_state)
        await self.plugin.invalidate_state_cache(user_key)

        mode_info = "（会话模式）" if self.config.session_based else ""
        yield self._result(event, f"【成功】用户 {user_input}{mode_info} 的情感状态已完全重置")
        event.stop_event()
    
    async def view_favor(self, event: AstrMessageEvent, user_input: str) -> AsyncGenerator[Any, None]:
        """管理员查看指定用户的好感状态"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
            
        if not user_input or not user_input.strip():
            yield self._result(event, "【错误】用户标识符不能为空")
            event.stop_event()
            return
        
        # 解析用户标识符
        user_key = self._resolve_user_key(user_input)
        state = await self.user_manager.get_user_state(user_key)
        
        # 使用动态权重计算情感档案
        stage_info = self.weight_manager.get_stage_info(state)
        profile = self.analyzer.get_emotional_profile(state, stage_info['favor_weight'], stage_info['intimacy_weight'])

        # 心情/强度：统一从全局心情读取（与 /好感度 同一口径，全用户共享）
        mood = self.plugin.get_mood_sync()
        global_dominant = mood.dominant_emotion
        global_intensity = mood.intensity

        # 格式化显示名称
        display_name = self.ranking_manager._format_user_display(user_input)

        # 清洗描述中的独立"AI"字样为 bot 人设名
        sanitize = self.plugin._sanitize_ai_text
        attitude_display = sanitize(state.descriptions.attitude)
        relationship_display = sanitize(state.descriptions.relationship)

        response_lines = [
            f"【{display_name} 完整情感状态】",
            f"用户标识：{user_key}",
            f"关系阶段：{stage_info['stage_name']}（进度 {stage_info['progress_to_next']:.1f}%）",
            f"权重：好感 {stage_info['favor_weight']*100:.0f}% · 亲密 {stage_info['intimacy_weight']*100:.0f}%",
            f"好感度：{state.favor} · 亲密度：{state.intimacy}",
            f"复合评分：{profile['composite_score']:.1f}",
            f"态度：{attitude_display}",
            f"关系：{relationship_display}",
            f"心情：{global_dominant}（{self.plugin._get_mood_label(global_intensity, global_dominant)}）",
            f"强度：{global_intensity:.2f} / 1.0",
            f"互动：{state.stats.total_count} 次（正面 {state.stats.positive_count} · 负面 {state.stats.negative_count}）",
            f"最后互动：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(state.stats.last_interaction_time)) if state.stats.last_interaction_time > 0 else '从未互动'}",
            f"状态显示：{'开启' if state.show_status else '关闭'}",
        ]
        
        # 添加过渡状态信息
        if stage_info['is_transitioning']:
            gate = stage_info.get('intimacy_gate')
            if gate and not gate['met']:
                response_lines.extend([
                    "【过渡状态】",
                    f"亲密度：{gate['current']} / {gate['required']}（还差 {gate['gap']} 点）",
                    "未达标期间好感度与阶段不变",
                ])
            elif stage_info['intimacy_boost_active']:
                response_lines.extend([
                    "【过渡状态】",
                    f"进度 {stage_info['transition_progress']:.1f}%",
                    f"还需亲密度 +{stage_info['needed_intimacy_boost']}",
                ])
            else:
                response_lines.extend(["【过渡状态】", "已完成"])
        
        response_lines.extend([
            "",
            "【情感维度详情】",
            f"喜悦 {state.emotions.joy} · 信任 {state.emotions.trust} · 恐惧 {state.emotions.fear}",
            f"惊讶 {state.emotions.surprise} · 悲伤 {state.emotions.sadness} · 厌恶 {state.emotions.disgust}",
            f"愤怒 {state.emotions.anger} · 期待 {state.emotions.anticipation}",
        ])
        
        yield self._result(event, "\n".join(response_lines))
        event.stop_event()
    
    async def reset_plugin(self, event: AstrMessageEvent) -> AsyncGenerator[Any, None]:
        """重置插件所有数据"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
            
        # 重置所有数据
        await self.user_manager.clear_all_data()
        
        logger.info("管理员执行了插件重置操作")
        
        yield self._result(event, "【成功】插件所有数据已重置")
        event.stop_event()
    
    async def backup_data(self, event: AstrMessageEvent) -> AsyncGenerator[Any, None]:
        """备份插件数据"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
            
        try:
            backup_name = await self.plugin.backup_manager.create_backup()
            yield self._result(event, f"【成功】数据备份成功: {backup_name}")
            event.stop_event()
        except Exception as e:
            yield self._result(event, f"【错误】备份失败: {str(e)}")
            event.stop_event()

class DebugCommandHandler(BaseCommandHandler):
    """调试命令处理器"""

    def __init__(self, plugin):
        super().__init__(plugin)
        self.memory_system = plugin.memory_system

    # ---------- 调试辅助 ----------

    def _resolve_target_user(
        self, event: AstrMessageEvent, user_input: str = ""
    ) -> str:
        target = (user_input or "").strip()
        if not target:
            return self.plugin._get_user_key(event)
        return self._resolve_user_key(target)

    def _resolve_debug_access(
        self, event: AstrMessageEvent, user_input: str = ""
    ) -> tuple[bool, str, str]:
        """返回 (是否管理员, user_key, 拒绝信息)。

        管理员可指定其他用户；普通用户只能查看自己的数据，显式传入他人标识
        会被拒绝，传入自己的标识则归一化为自己的 user_key。
        """
        target = (user_input or "").strip()
        if self._is_admin(event):
            return True, self._resolve_target_user(event, target), ""
        own_key = self.plugin._get_user_key(event)
        if target and target not in (own_key, str(event.get_sender_id())):
            return False, "", (
                "【错误】只有管理员可以查看其他用户的调试信息\n"
                "普通用户只能查看自己的数据，请直接发送「调试记忆」或「调试事件」。"
            )
        return False, own_key, ""

    async def _load_state_readonly(self, user_key: str):
        """只读加载状态：不创建新用户、不写缓存（调试命令无副作用）。"""
        cache = getattr(self.user_manager, "cache", None)
        if cache is not None:
            try:
                cached = await cache.get(f"state_{user_key}")
                if cached is not None:
                    return cached
            except Exception:
                pass
        repository = getattr(self.user_manager, "repository", None)
        if repository is not None:
            try:
                return await repository.get_user_state(user_key)
            except Exception:
                return None
        getter = getattr(self.user_manager, "get_user_state", None)
        if callable(getter):
            return await getter(user_key)
        return None

    def _stage_info(self, state: EnhancedEmotionalState) -> dict:
        manager = getattr(self.plugin, "weight_manager", None)
        getter = getattr(manager, "get_stage_snapshot", None)
        if not callable(getter):
            return {}
        try:
            snapshot = getter(state)
            return snapshot if isinstance(snapshot, dict) else {}
        except Exception:
            return {}

    def _state_lines(self, state: EnhancedEmotionalState) -> list[str]:
        stage = self._stage_info(state)
        stage_name = stage.get("stage_name") or getattr(
            state, "relationship_stage", "未知"
        )
        composite = float(
            stage.get("composite_score", getattr(state, "stage_composite_score", 0.0))
            or 0.0
        )
        progress = float(
            stage.get("progress_to_next", getattr(state, "stage_progress", 0.0))
            or 0.0
        )
        stats = getattr(state, "stats", None)
        total = int(getattr(stats, "total_count", 0) or 0)
        positive = int(getattr(stats, "positive_count", 0) or 0)
        negative = int(getattr(stats, "negative_count", 0) or 0)
        return [
            "【状态】",
            f"关系阶段：{stage_name}（综合分 {composite:.1f} · 进度 {progress:.1f}%）",
            f"好感度：{state.favor} | 亲密度：{state.intimacy} | "
            f"互动：{total} 次（正 {positive} / 负 {negative}）",
        ]

    async def _memory_stats_lines(
        self, user_key: str, state: EnhancedEmotionalState
    ) -> list[str]:
        stats = await self.memory_system.get_user_memory_stats(user_key)
        base = getattr(self.memory_system, "significance_threshold", 0)
        try:
            effective = relationship_style.effective_threshold(
                int(base), state.favor, state.intimacy
            )
        except (TypeError, ValueError):
            effective = base
        avg = float(stats.get("avg_significance", 0.0) or 0.0)
        important_threshold = getattr(
            self.memory_system,
            "important_significance_threshold",
            IMPORTANT_SIGNIFICANCE_THRESHOLD,
        )
        return [
            "【记忆统计】",
            f"长期记忆：{stats.get('long_term_count', 0)} 条 · "
            f"短期记忆：{stats.get('recent_count', 0)} 条",
            f"重要事件：{stats.get('important_count', 0)} 个"
            f"（意义≥{important_threshold}） · 平均意义：{avg:.1f}/10",
            f"长期写入阈值：基础 {base} → 当前档位 {effective}"
            "（负好感冲突事件再 -2）",
        ]

    def _last_update_lines(self, user_key: str) -> list[str]:
        getter = getattr(self.plugin, "get_debug_update_snapshot", None)
        update = getter(user_key) if callable(getter) else None
        lines = ["【最近一次情感更新】"]
        if not update:
            lines.append("暂无记录（插件本次启动后尚未完成过情感分析）。")
            return lines

        stamp = update.get("at") or 0
        source = str(update.get("source") or "unknown")
        source_label = _DEBUG_UPDATE_SOURCE_LABELS.get(source, source)
        llm_flag = "是" if update.get("llm_available") else "否"
        lines.append(
            f"时间：{time.strftime('%m-%d %H:%M:%S', time.localtime(stamp))}"
            f"（{_format_relative_time(stamp)}）"
        )
        lines.append(f"来源：{source_label} · LLM 可用：{llm_flag}")

        if source == "error":
            lines.append(f"错误：{update.get('error') or '未知错误'}")
            return lines

        significance = update.get("significance")
        memory = update.get("memory")
        if significance is not None:
            line = f"情感意义：{significance}/10"
            if isinstance(memory, dict):
                if memory.get("written"):
                    line += f" → 已写入长期记忆（阈值 {memory.get('threshold', '?')}）"
                else:
                    line += f" → 未写入长期记忆（阈值 {memory.get('threshold', '?')}）"
            else:
                line += " → 记忆写入结果不可用"
            lines.append(line)

        changes = update.get("changes") or {}
        parts = [
            f"{_DEBUG_CHANGE_LABELS.get(key, key)} {value:+d}"
            for key, value in changes.items()
            if isinstance(value, int)
        ]
        lines.append("实际数值变化：" + ("，".join(parts) if parts else "无"))
        return lines

    def _last_decision_lines(self, user_key: str) -> list[str]:
        getter = getattr(self.plugin, "get_debug_decision_snapshot", None)
        decision = getter(user_key) if callable(getter) else None
        lines = ["【最近一次更新判定】"]
        if not decision:
            lines.append("暂无记录（插件本次启动后尚未处理过对话更新判定）。")
            return lines

        stamp = decision.get("at") or 0
        lines.append(
            f"时间：{time.strftime('%m-%d %H:%M:%S', time.localtime(stamp))}"
            f"（{_format_relative_time(stamp)}）"
        )
        reason = decision.get("reason") or "未达到更新条件"
        if decision.get("skipped"):
            lines.append(
                f"判定：跳过 · 原因：{decision['skipped']}（触发原因：{reason}）"
            )
        elif decision.get("needs_update"):
            lines.append(f"判定：触发 · 原因：{reason}")
        else:
            lines.append(f"判定：未触发 · 原因：{reason}")

        details = []
        force_counter = decision.get("force_counter")
        if force_counter is not None:
            details.append(f"强制更新计数：{force_counter}")
        if decision.get("smart_update_enabled") is not None:
            details.append(
                "智能更新=" + ("开" if decision["smart_update_enabled"] else "关")
            )
        if decision.get("secondary_llm_enabled") is not None:
            details.append(
                "辅助LLM=" + ("开" if decision["secondary_llm_enabled"] else "关")
            )
        if details:
            lines.append(" · ".join(details))
        return lines

    async def _build_injection_preview(
        self, event: AstrMessageEvent, state: EnhancedEmotionalState
    ) -> str:
        """复用正式注入的 builder，按当前状态重建注入文本。"""
        memory_context = await self.plugin._build_memory_context(
            event, state, query="", record_recall=False
        )
        return self.plugin._build_enhanced_context(
            state,
            memory_context=memory_context,
            stage_info=self._stage_info(state) or None,
        )

    async def show_cache_stats(self, event: AstrMessageEvent) -> AsyncGenerator[Any, None]:
        """显示缓存统计信息 - 增强版本"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
        try:
            stats = await self.user_manager.cache.get_stats()
            
            response = [
                "【缓存统计信息】",
                f"缓存条目: {stats.get('total_entries', 0)}",
                f"访问次数: {stats.get('access_count', 0)}",
                f"命中次数: {stats.get('hit_count', 0)}",
                f"命中率: {stats.get('hit_rate', 0):.2f}%",
                f"淘汰次数: {stats.get('eviction_count', 0)}",
                f"分片数量: {stats.get('shard_count', 0)}",
            ]
            
            # 添加内存使用信息
            memory_info = stats.get('memory_usage', {})
            if memory_info:
                response.extend([
                    "",
                    "【内存使用】",
                    f"总内存: {memory_info.get('total_bytes', 0) / 1024:.1f} KB",
                    f"最大内存: {memory_info.get('max_bytes', 0) / 1024:.1f} KB",
                    f"使用率: {memory_info.get('usage_percent', 0):.1f}%"
                ])
            
            # 添加分片分布
            distribution = stats.get('shard_stats', [])
            if distribution and len(distribution) > 0:
                response.extend([
                    "",
                    "【分片分布】",
                    f"平均条目: {stats.get('total_entries', 0) / len(distribution):.1f}",
                    f"最小条目: {min(s.get('total_entries', 0) for s in distribution)}",
                    f"最大条目: {max(s.get('total_entries', 0) for s in distribution)}"
                ])
            
            response.extend([
                "",
                "【管理器统计】",
                f"状态加载: {self.user_manager.stats.get('state_loads', 0)}",
                f"状态保存: {self.user_manager.stats.get('state_saves', 0)}",
                f"缓存命中: {self.user_manager.stats.get('cache_hits', 0)}",
                f"缓存未命中: {self.user_manager.stats.get('cache_misses', 0)}",
                f"错误次数: {self.user_manager.stats.get('errors', 0)}",
                "",
                f"提示: 缓存用于提高情感状态读取性能"
            ])
            
            yield self._result(event, "\n".join(response))
            
        except Exception as e:
            yield self._result(event, f"【错误】获取缓存统计失败: {str(e)}")
        
        event.stop_event()
    
    def _debug_event_admin_lines(
        self, user_key: str, snapshot: Any
    ) -> list[str]:
        lines = ["【最近一次 LLM 注入快照】", f"用户标识：{user_key}"]
        if not snapshot:
            lines.extend([
                "",
                "暂无记录：该用户尚未触发过 LLM 请求。",
                "提示：先发送一条消息，或用「调试事件 <用户标识>」指定其他用户。",
            ])
            return lines

        captured_at = snapshot.get("at") or 0
        lines.append(
            f"捕获时间：{time.strftime('%m-%d %H:%M:%S', time.localtime(captured_at))}"
            f"（{_format_relative_time(captured_at)}）"
        )
        umo = snapshot.get("umo")
        if umo:
            lines.append(f"所属会话：{umo}")
        message = snapshot.get("message")
        if message:
            lines.append(f"触发消息：{message}")
        trigger_source = snapshot.get("trigger_source")
        if trigger_source:
            lines.append(f"触发来源：{trigger_source}")

        context_before = snapshot.get("context_before", 0)
        context_after = snapshot.get("context_after", context_before)
        lines.append("")
        lines.append("【请求处理】")
        lines.append(f"上下文消息：{context_before} 条 → 发送 {context_after} 条")

        trimmed = snapshot.get("freshness_trimmed", 0)
        lines.append(
            f"上下文保鲜：丢弃 {trimmed} 条旧历史（仅本轮）"
            if trimmed else "上下文保鲜：未触发"
        )
        sanitized = snapshot.get("legacy_sanitized", 0)
        lines.append(
            f"旧人设清洗：清洗 {sanitized} 条（仅本轮）"
            if sanitized else "旧人设清洗：未触发"
        )
        removed = snapshot.get("images_removed", 0)
        image_notes = []
        if removed:
            image_notes.append(f"移除本回合图片 {removed} 张")
        if snapshot.get("parts_replaced"):
            image_notes.append("替换历史中的不支持图片")
        lines.append("图片守卫：" + ("，".join(image_notes) if image_notes else "未触发"))
        lines.append(
            "临时标记：" + ("是（不写入会话历史）" if snapshot.get("temp_marked") else "否")
        )
        injected_text = str(snapshot.get("text") or "").strip()
        lines.append(f"注入文本：{len(injected_text)} 字符")

        lines.append("")
        lines.append("【实际注入文本】")
        lines.append(injected_text)
        return lines

    def _debug_event_user_lines(
        self, user_key: str, snapshot: Any
    ) -> list[str]:
        """普通用户视图：只给请求摘要，不暴露注入原文与内部处理细节。"""
        lines = ["【最近一次请求摘要】", f"用户标识：{user_key}"]
        if not isinstance(snapshot, dict):
            lines.extend([
                "",
                "暂无记录：尚未捕获到你的对话请求。",
                "提示：先发送一条消息后再查看。",
            ])
            return lines

        captured_at = snapshot.get("at") or 0
        lines.append(
            f"时间：{time.strftime('%m-%d %H:%M:%S', time.localtime(captured_at))}"
            f"（{_format_relative_time(captured_at)}）"
        )
        message = snapshot.get("message")
        if message:
            lines.append(f"触发消息：{message}")

        context_before = snapshot.get("context_before", 0)
        context_after = snapshot.get("context_after", context_before)
        lines.append("")
        lines.append("【上下文】")
        lines.append(f"对话上下文：{context_after} 条")
        if snapshot.get("temp_marked"):
            lines.append("情感参考：已附加（仅本次回复生效，不写入对话历史）")
        else:
            lines.append("情感参考：已附加")
        return lines

    async def debug_event(self, event: AstrMessageEvent, user_input: str = "") -> AsyncGenerator[Any, None]:
        """查看最近一次请求摘要（管理员可查看完整注入快照与他人数据）"""
        is_admin, user_key, denied = self._resolve_debug_access(event, user_input)
        if denied:
            yield self._result(event, denied)
            event.stop_event()
            return

        getter = getattr(self.plugin, "get_debug_injection_snapshot", None)
        snapshot = getter(user_key) if callable(getter) else None
        if is_admin:
            lines = self._debug_event_admin_lines(user_key, snapshot)
        else:
            lines = self._debug_event_user_lines(user_key, snapshot)

        yield self._result(event, "\n".join(lines))
        event.stop_event()

    async def _debug_memory_admin_lines(
        self, event: AstrMessageEvent, user_key: str
    ) -> list[str]:
        lines = ["【记忆系统调试】", f"用户标识：{user_key}"]
        try:
            state = await self._load_state_readonly(user_key)
            if state is None:
                lines.extend([
                    "",
                    "未找到该用户的状态记录。",
                    "提示：检查用户标识；群聊独立会话需要完整的「会话_用户」标识。",
                ])
            else:
                lines.append("")
                lines.extend(self._state_lines(state))
                lines.append("")
                lines.extend(await self._memory_stats_lines(user_key, state))
                lines.append("")
                lines.extend(self._last_decision_lines(user_key))
                lines.append("")
                lines.extend(self._last_update_lines(user_key))

                lines.append("")
                lines.append(await self.memory_system.get_recent_context(user_key))
                lines.append("")
                preview_getter = getattr(
                    self.memory_system, "get_long_term_preview", None
                )
                if callable(preview_getter):
                    lines.append(await preview_getter(user_key, limit=5))
                else:
                    lines.append(self.memory_system.get_relationship_context(user_key))

                lines.append("")
                lines.append("【当前注入预览】")
                lines.append(
                    "说明：按当前状态重建，不含本轮真实消息查询词；真实请求见「调试事件」。"
                )
                lines.append("")
                try:
                    preview = await self._build_injection_preview(event, state)
                    lines.append(str(preview).strip())
                except Exception as exc:
                    lines.append(f"预览生成失败：{exc}")
        except Exception as e:
            lines.append(f"\n调试过程中出错：{e}")
        return lines

    async def _debug_memory_user_lines(
        self, event: AstrMessageEvent, user_key: str
    ) -> list[str]:
        """普通用户视图：自己的状态/记忆摘要，不含内部指标与注入预览。"""
        lines = ["【记忆概览】", f"用户标识：{user_key}"]
        try:
            state = await self._load_state_readonly(user_key)
        except Exception as exc:
            lines.append(f"\n读取失败：{exc}")
            return lines

        if state is None:
            lines.extend([
                "",
                "暂无记录：尚未找到你的情感与记忆数据。",
                "提示：先发送一条消息后再查看。",
            ])
            return lines

        privacy = getattr(
            self.config, "global_privacy_level", PrivacyLevel.DETAILED
        )
        if privacy == PrivacyLevel.FULL_SECRET:
            lines.extend([
                "",
                "当前隐私级别为完全保密，暂不展示情感状态与记忆内容。",
            ])
            return lines

        lines.append("")
        lines.extend(self._state_lines(state))

        try:
            memory_stats = await self.memory_system.get_user_memory_stats(user_key)
            lines.append("")
            lines.append("【记忆统计】")
            lines.append(
                f"长期记忆：{memory_stats.get('long_term_count', 0)} 条 · "
                f"短期记忆：{memory_stats.get('recent_count', 0)} 条"
            )
            lines.append(
                f"重要事件：{memory_stats.get('important_count', 0)} 个"
            )
        except Exception as exc:
            lines.append("")
            lines.append(f"记忆统计读取失败：{exc}")

        lines.append("")
        lines.append("【最近更新】")
        getter = getattr(self.plugin, "get_debug_update_snapshot", None)
        update = getter(user_key) if callable(getter) else None
        if isinstance(update, dict):
            stamp = update.get("at") or 0
            lines.append(
                f"时间：{time.strftime('%m-%d %H:%M:%S', time.localtime(stamp))}"
                f"（{_format_relative_time(stamp)}）"
            )
        else:
            lines.append("暂无记录")

        try:
            lines.append("")
            lines.append(
                await self.memory_system.get_recent_context(
                    user_key, include_metrics=False
                )
            )
        except Exception as exc:
            lines.append("")
            lines.append(f"近期记忆读取失败：{exc}")

        try:
            preview_getter = getattr(
                self.memory_system, "get_long_term_preview", None
            )
            lines.append("")
            if callable(preview_getter):
                lines.append(
                    await preview_getter(user_key, limit=5, include_metrics=False)
                )
            else:
                lines.append(self.memory_system.get_relationship_context(user_key))
        except Exception as exc:
            lines.append("")
            lines.append(f"长期记忆读取失败：{exc}")
        return lines

    async def debug_memory(self, event: AstrMessageEvent, user_input: str = "") -> AsyncGenerator[Any, None]:
        """查看记忆与状态摘要（管理员可查看完整调试信息与他人数据）"""
        is_admin, user_key, denied = self._resolve_debug_access(event, user_input)
        if denied:
            yield self._result(event, denied)
            event.stop_event()
            return

        if is_admin:
            lines = await self._debug_memory_admin_lines(event, user_key)
        else:
            lines = await self._debug_memory_user_lines(event, user_key)

        yield self._result(event, "\n".join(lines))
        event.stop_event()

    async def fix_interaction_stats(self, event: AstrMessageEvent) -> AsyncGenerator[Any, None]:
        """修复互动统计数据"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
        
        user_key = self.plugin._get_user_key(event)
        state = await self.user_manager.get_user_state(user_key)
    
        # 基于当前好感度和亲密度估算正面互动
        if state.stats.total_count > 0:
            # 假设大部分互动都是正面的（因为好感度和亲密度在增长）
            estimated_positive = max(1, int(state.stats.total_count * 0.8))  # 80% 估算为正面
            state.stats.positive_count = min(estimated_positive, state.stats.total_count)
            # 负面互动 = 总数 - 正面（并确保非负，避免估算溢出导致负数）
            state.stats.negative_count = max(0, state.stats.total_count - state.stats.positive_count)

            # 计算正面互动比例
            positive_ratio = state.stats.positive_ratio

            await self.user_manager.update_user_state(user_key, state)

            yield self._result(event, f"【成功】修复互动统计：正面互动 {state.stats.positive_count}/{state.stats.total_count} ({positive_ratio:.1f}%)")
        else:
            yield self._result(event, "【信息】暂无互动数据需要修复")
    
        event.stop_event()

    async def cleanup_initial_users(self, event: AstrMessageEvent):
        """手动清理初始状态用户缓存"""
        if not self._is_admin(event):
            yield self._result(event, self._admin_denied_message(event))
            event.stop_event()
            return
    
        try:
            yield self._result(event, "【清理中】正在扫描和清理初始状态用户缓存...")
        
            cleaned_count = await self.plugin.user_manager.smart_cache_cleanup()
        
            if cleaned_count > 0:
                yield self._result(event, f"【成功】清理了 {cleaned_count} 个初始状态用户缓存")
            else:
                yield self._result(event, "【完成】没有找到需要清理的初始状态用户")
            
        except Exception as e:
            yield self._result(event, f"【错误】清理失败: {e}")
    
        event.stop_event()    