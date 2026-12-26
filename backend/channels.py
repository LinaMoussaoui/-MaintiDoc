from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import discord
import httpx


logger = logging.getLogger("maintidoc.channels")
API_URL = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8001").rstrip("/")


def parse_allowed_users(value: str) -> set[int]:
    try:
        users = {int(item.strip()) for item in value.split(",") if item.strip()}
    except ValueError as error:
        raise ValueError("Les identifiants autorisés doivent être des nombres.") from error
    if any(user_id <= 0 for user_id in users):
        raise ValueError("Les identifiants autorisés doivent être positifs.")
    return users


def format_agent_response(payload: dict[str, Any]) -> str:
    if payload.get("status") == "answered":
        answer = payload.get("answer")
    else:
        answer = payload.get("clarification_question")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("L'API MaintiDoc a renvoyé une réponse vide.")
    return answer.strip()


async def ask_agent(client: httpx.AsyncClient, question: str) -> str:
    response = await client.post(
        "/api/agent/ask",
        data={"q": question, "modality": "hybrid"},
    )
    response.raise_for_status()
    return format_agent_response(response.json())


async def telegram_poll(
    token: str,
    allowed_users: set[int],
    client: httpx.AsyncClient,
) -> None:
    telegram_url = f"https://api.telegram.org/bot{token}"
    offset = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(40.0)) as telegram:
        while True:
            response = await telegram.get(
                f"{telegram_url}/getUpdates",
                params={"offset": offset, "timeout": 30, "allowed_updates": '["message"]'},
            )
            response.raise_for_status()
            updates = response.json()
            if updates.get("ok") is not True:
                raise RuntimeError("Telegram a renvoyé une réponse invalide à getUpdates.")
            for update in updates.get("result", []):
                offset = max(offset, int(update["update_id"]) + 1)
                message = update.get("message", {})
                sender_id = message.get("from", {}).get("id")
                text = message.get("text", "").strip()
                if sender_id not in allowed_users or not text or text == "/start":
                    continue
                try:
                    answer = await ask_agent(client, text)
                except (httpx.HTTPError, RuntimeError):
                    logger.exception("Échec du traitement d'une question Telegram.")
                    answer = "MaintiDoc ne peut pas traiter votre demande pour le moment."
                sent = await telegram.post(
                    f"{telegram_url}/sendMessage",
                    json={"chat_id": message["chat"]["id"], "text": answer[:4000]},
                )
                sent.raise_for_status()


def create_discord_client(
    allowed_users: set[int],
    api_client: httpx.AsyncClient,
) -> discord.Client:
    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready() -> None:
        logger.info("Client Discord connecté.")

    @client.event
    async def on_message(message: discord.Message) -> None:
        if message.author.bot or message.author.id not in allowed_users:
            return
        if not message.content.startswith("!ask "):
            return
        try:
            answer = await ask_agent(api_client, message.content[5:].strip())
        except (httpx.HTTPError, RuntimeError):
            logger.exception("Échec du traitement d'une question Discord.")
            await message.channel.send(
                "MaintiDoc ne peut pas traiter votre demande pour le moment.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return
        for start in range(0, len(answer), 1900):
            await message.channel.send(
                answer[start : start + 1900],
                allowed_mentions=discord.AllowedMentions.none(),
            )

    return client


async def main() -> None:
    telegram_token = os.getenv("MAINTIDOC_TELEGRAM_TOKEN", "").strip()
    discord_token = os.getenv("MAINTIDOC_DISCORD_TOKEN", "").strip()
    if not telegram_token and not discord_token:
        logger.info("Aucun bot configuré; définissez un token pour activer un client.")
        return

    telegram_users = parse_allowed_users(
        os.getenv("MAINTIDOC_TELEGRAM_ALLOWED_USERS", "")
    )
    discord_users = parse_allowed_users(
        os.getenv("MAINTIDOC_DISCORD_ALLOWED_USERS", "")
    )
    if telegram_token and not telegram_users:
        raise ValueError("Configurez la liste MAINTIDOC_TELEGRAM_ALLOWED_USERS.")
    if discord_token and not discord_users:
        raise ValueError("Configurez la liste MAINTIDOC_DISCORD_ALLOWED_USERS.")

    async with httpx.AsyncClient(base_url=API_URL, timeout=60.0) as api_client:
        jobs = []
        if telegram_token:
            jobs.append(telegram_poll(telegram_token, telegram_users, api_client))
        if discord_token:
            discord_client = create_discord_client(
                discord_users,
                api_client,
            )
            jobs.append(discord_client.start(discord_token))
        await asyncio.gather(*jobs)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
