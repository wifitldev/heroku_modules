# meta developer: @wifitldev
# scope: hikka_only
# requires: aiohttp

import os
import re
import html
import asyncio
from typing import Dict, List, Set, Optional, Any

import aiohttp
from .. import loader, utils


# --- Telegram-safe HTML (keep only TG tags) ---
_ALLOWED_TAGS = ("b", "i", "u", "s", "code", "pre", "br")


def tg_safe_html(text: str) -> str:
    """Make model output safe for Telegram HTML parse_mode."""
    if not text:
        return ""

    # Convert fenced code blocks to <pre>...</pre>
    def repl_fence(m):
        code = (m.group(1) or "").strip()
        return f"<pre>{html.escape(code)}</pre>"

    text = re.sub(r"```(?:\w+)?\n([\s\S]*?)```", repl_fence, text)

    # Convert inline code
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)

    # Convert some markdown
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<i>\1</i>", text)
    text = re.sub(r"~~(.+?)~~", r"<s>\1</s>", text)

    # Escape everything
    escaped = html.escape(text)

    # Unescape only allowed tags
    for tag in _ALLOWED_TAGS:
        escaped = escaped.replace(f"&lt;{tag}&gt;", f"<{tag}>")
        escaped = escaped.replace(f"&lt;/{tag}&gt;", f"</{tag}>")

    return escaped


@loader.tds
class OpenRouterAIMod(loader.Module):
    """
    EN/RU OpenRouter AI for Hikka

    Commands:
      .ai            - toggle in current chat
      .aiapi <key>   - set OpenRouter API key (runtime)
      .aipromt <txt> - set system prompt (runtime)
      .aimodel <id>  - set model id (runtime)
      .aiclear       - clear chat history (context)
      .aihist        - show chat history stats
    """

    strings = {"name": "OpenRouterAI"}

    def __init__(self):
        self.enabled_chats: Set[int] = set()

        # Basic config
        self.api_key: Optional[str] = os.getenv("OPENROUTER_API_KEY")
        self.model: str = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")
        self.base_url: str = "https://openrouter.ai/api/v1"

        # Token controls (avoid 402 / huge defaults)
        self.max_tokens: int = int(os.getenv("AI_MAX_TOKENS", "500"))
        self.temperature: float = float(os.getenv("AI_TEMPERATURE", "0.6"))

        # Chat context (per chat)
        self.history_max_messages: int = int(os.getenv("AI_HISTORY_MAX_MESSAGES", "24"))
        self.history_max_chars: int = int(os.getenv("AI_HISTORY_MAX_CHARS", "14000"))
        self._history_by_chat: Dict[int, List[Dict[str, str]]] = {}

        # Rate-limit backoff (for 429)
        self._cooldown_until: Dict[int, float] = {}  # chat_id -> timestamp

        # Locks per chat
        self._locks_by_chat: Dict[int, asyncio.Lock] = {}

        # Your info for mention/reply detection
        self._me_id: Optional[int] = None
        self._me_username: Optional[str] = None

        # Default bilingual system prompt
        self.system_prompt: str = os.getenv(
            "AI_SYSTEM_PROMPT",
            (
                "You are a helpful Telegram chat assistant.\n"
                "- Reply in the same language as the user's message (Russian or English).\n"
                "- Keep responses concise and practical.\n"
                "- Use ONLY Telegram HTML formatting tags: <b>, <i>, <u>, <s>, <code>, <pre>, <br>.\n"
                "- Do NOT use Markdown, LaTeX, or tables.\n"
            ),
        )

    async def client_ready(self, client, db):
        try:
            me = await client.get_me()
            self._me_id = getattr(me, "id", None)
            self._me_username = getattr(me, "username", None)
        except Exception:
            self._me_id = None
            self._me_username = None

    # ---- helpers ----
    def _lock_for_chat(self, chat_id: int) -> asyncio.Lock:
        if chat_id not in self._locks_by_chat:
            self._locks_by_chat[chat_id] = asyncio.Lock()
        return self._locks_by_chat[chat_id]

    def _get_chat_history(self, chat_id: int) -> List[Dict[str, str]]:
        return self._history_by_chat.setdefault(chat_id, [])

    def _trim_chat_history(self, chat_id: int) -> None:
        hist = self._get_chat_history(chat_id)

        if len(hist) > self.history_max_messages:
            hist[:] = hist[-self.history_max_messages :]

        total = 0
        trimmed: List[Dict[str, str]] = []
        for msg in reversed(hist):
            total += len(msg.get("content", ""))
            if total > self.history_max_chars:
                break
            trimmed.append(msg)
        trimmed.reverse()
        self._history_by_chat[chat_id] = trimmed

    def _mentions_me(self, message) -> bool:
        text = (getattr(message, "raw_text", None) or "")
        if not text:
            return False

        if self._me_username and f"@{self._me_username.lower()}" in text.lower():
            return True

        for ent in (getattr(message, "entities", None) or []):
            uid = getattr(ent, "user_id", None)
            if uid and self._me_id and uid == self._me_id:
                return True
        return False

    async def _is_reply_to_me(self, message) -> bool:
        if not getattr(message, "is_reply", False):
            return False
        try:
            rep = await message.get_reply_message()
            if not rep:
                return False
            if self._me_id is not None:
                return getattr(rep, "sender_id", None) == self._me_id
            return bool(getattr(rep, "out", False))
        except Exception:
            return False

    async def _ask_openrouter(self, chat_id: int, user_text: str, timeout_s: int = 60) -> str:
        if not self.api_key:
            return "❌ Set API key: <code>.aiapi &lt;key&gt;</code>"

        user_text = user_text.strip()
        if len(user_text) > 5000:
            user_text = user_text[:5000] + "\n…(truncated)"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        hist = self._get_chat_history(chat_id)
        messages: List[Dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        messages.extend(hist)
        messages.append({"role": "user", "content": user_text})

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        url = f"{self.base_url}/chat/completions"

        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s)) as session:
                async with session.post(url, headers=headers, json=payload) as resp:
                    if resp.status != 200:
                        err = await resp.text()
                        if resp.status == 429:
                            return "⏳ Rate limit. Try again in 30–90s or switch model (<code>.aimodel ...</code>)."
                        if resp.status == 402:
                            return "💳 Not enough credits for this model. Use a :free model or buy credits."
                        if resp.status == 404:
                            return "🔒 Privacy policy blocks this model. Enable free endpoints publication in OpenRouter privacy."
                        return f"❌ OpenRouter error {resp.status}: {err[:400]}"
                    data = await resp.json()

            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            return content or "…"
        except asyncio.TimeoutError:
            return "⏳ Timeout."
        except Exception as e:
            return f"❌ Error: {type(e).__name__}: {e}"

    # ---- commands ----
    async def aicmd(self, message):
        """Toggle AI in current chat"""
        chat_id = utils.get_chat_id(message)
        if chat_id in self.enabled_chats:
            self.enabled_chats.remove(chat_id)
            await utils.answer(message, "🛑 AI disabled in this chat.")
        else:
            self.enabled_chats.add(chat_id)
            await utils.answer(
                message,
                "✅ AI enabled.\n"
                "I reply ONLY if you are replied to or mentioned.\n"
                "Context = whole chat history.",
            )

    async def aiapicmd(self, message):
        """Set OpenRouter API key: .aiapi <key>"""
        key = utils.get_args_raw(message).strip()
        if not key:
            await utils.answer(message, "Usage: <code>.aiapi &lt;key&gt;</code>")
            return
        self.api_key = key
        await utils.answer(message, "✅ API key set.")

    async def aipromtcmd(self, message):
        """Set system prompt: .aipromt <text>"""
        txt = utils.get_args_raw(message).strip()
        if not txt:
            await utils.answer(message, f"Current prompt:\n<code>{utils.escape_html(self.system_prompt)}</code>")
            return
        self.system_prompt = txt
        await utils.answer(message, "✅ Prompt updated.")

    async def aimodelcmd(self, message):
        """Set model: .aimodel <model_id>"""
        mid = utils.get_args_raw(message).strip()
        if not mid:
            await utils.answer(message, f"Current model: <code>{utils.escape_html(self.model)}</code>")
            return
        self.model = mid
        await utils.answer(message, f"✅ Model: <code>{utils.escape_html(self.model)}</code>")

    async def aiclearcmd(self, message):
        """Clear chat context: .aiclear"""
        chat_id = utils.get_chat_id(message)
        self._history_by_chat.pop(chat_id, None)
        await utils.answer(message, "🧹 Chat context cleared.")

    async def aihistcmd(self, message):
        """Show chat context stats: .aihist"""
        chat_id = utils.get_chat_id(message)
        hist = self._get_chat_history(chat_id)
        chars = sum(len(x.get("content", "")) for x in hist)
        await utils.answer(
            message,
            f"🧠 Context stats:\n"
            f"• messages: <b>{len(hist)}</b> / {self.history_max_messages}\n"
            f"• chars: <b>{chars}</b> / {self.history_max_chars}",
        )

    # ---- watcher ----
    @loader.watcher("only_messages")
    async def watcher(self, message):
        if message.out:
            return

        chat_id = utils.get_chat_id(message)
        if chat_id not in self.enabled_chats:
            return

        text = (getattr(message, "raw_text", None) or "").strip()
        if not text or text.startswith("."):
            return

        # reply to you OR mention you
        if not (await self._is_reply_to_me(message) or self._mentions_me(message)):
            return

        lock = self._lock_for_chat(chat_id)
        async with lock:
            # store user message in chat history
            hist = self._get_chat_history(chat_id)
            hist.append({"role": "user", "content": text})
            self._trim_chat_history(chat_id)

            answer = await self._ask_openrouter(chat_id, text)

            # store assistant answer
            hist = self._get_chat_history(chat_id)
            hist.append({"role": "assistant", "content": answer})
            self._trim_chat_history(chat_id)

        safe = tg_safe_html(answer)
        if len(safe) > 3900:
            safe = safe[:3900] + "\n\n…(truncated)"

        await message.reply(safe, parse_mode="html")
