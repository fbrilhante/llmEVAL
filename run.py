import asyncio
from google.genai import types
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from agent import root_agent

APP_NAME = "llm_eval"

async def ask_once(question: str) -> str:
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name=APP_NAME, user_id="u1", state={})

    runner = Runner(app_name=APP_NAME, agent=root_agent, session_service=session_service)

    msg = types.Content(role="user", parts=[types.Part(text=question)])

    out = ""
    async for event in runner.run_async(
        session_id=session.id,
        user_id=session.user_id,
        new_message=msg,
    ):
        if event.content and event.content.parts:
            for p in event.content.parts:
                if getattr(p, "text", None):
                    out += p.text

    return out.strip()

async def main():
    while True:
        q = input("Pergunta (enter pra sair): ").strip()
        if not q:
            break
        result = await ask_once(q)
        print(result)  # já deve vir como JSON final

if __name__ == "__main__":
    asyncio.run(main())