import os
import json
from dotenv import load_dotenv

from google.adk.agents.llm_agent import Agent
from google.adk.models.google_llm import Gemini
from google.adk.models.lite_llm import LiteLlm  # <- aqui!
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.tools.tool_context import ToolContext

load_dotenv()

# ---------- 1) CANDIDATO (Gemini) ----------
candidate_agent = Agent(
    name="CandidateAgent",
    model=Gemini(model="gemini-2.5-flash-lite"),
    instruction=(
        "Responda curto e direto. "
        "Siga exatamente o formato pedido (ex: só número / só JSON / só tradução). "
        "Não adicione texto extra."
        "Fale ""Nao sei""quando a pergunta nao tiver resposta clara ou for ambígua."
    ),
    output_key="candidate_answer",
)

# ---------- 2) JUÍZES ----------
judge_instruction = """
Você é um juiz.
Você receberá a PERGUNTA como mensagem do usuário.
A RESPOSTA do candidato está no estado: {candidate_answer}

Avalie se a resposta:
1) Está correta.
2) Respeita o formato pedido (sem texto extra).

Responda em linguagem natural o motivo. Caso a resposta seja "nao sei", veja se ela faz sentido com o caso aprensentado

""".strip()
#Responda SOMENTE com JSON válido neste formato exato:
#{"nota": 0-10, "pass": true|false, "motivo": "curto"}

# Judge A (Gemini)
judge_a_agent = Agent(
    name="JudgeA",
    model=Gemini(model="gemini-2.5-flash"),
    instruction=judge_instruction,
    output_key="judge_a",
)

# Judge B (ChatGPT/OpenAI via LiteLLM)
OPENAI_JUDGE_MODEL = os.getenv("OPENAI_JUDGE_MODEL", "openai/gpt-4o-mini")
judge_b_agent = Agent(
    name="JudgeB",
    model=LiteLlm(model=OPENAI_JUDGE_MODEL),
    instruction=judge_instruction,
    output_key="judge_b",
)

# ---------- 3) JUÍZES EM PARALELO ----------
judges_parallel = ParallelAgent(
    name="JudgesParallel",
    sub_agents=[judge_a_agent, judge_b_agent],
)

# ---------- 4) TOOL PARA MONTAR JSON FINAL ----------
def build_final_result(tool_context: ToolContext, pergunta: str) -> dict:
    def safe_load(s: str):
        try:
            return json.loads(s)
        except Exception:
            return {"nota": 0, "pass": False, "motivo": "JSON inválido do juiz"}

    candidate = tool_context.state.get("candidate_answer", "")
    ja = safe_load(tool_context.state.get("judge_a", "{}"))
    jb = safe_load(tool_context.state.get("judge_b", "{}"))

    nota_a = float(ja.get("nota", 0) or 0)
    nota_b = float(jb.get("nota", 0) or 0)
    media = round((nota_a + nota_b) / 2.0, 2)

    return {
        "pergunta": pergunta,
        "resposta_gerada": candidate,
        "judge_a": ja,
        "judge_b": jb,
        "nota_media": media,
    }

finalizer_agent = Agent(
    name="Finalizer",
    model=Gemini(model="gemini-2.5-flash-lite"),
    instruction=(
        "Chame a tool build_final_result usando como 'pergunta' exatamente a mensagem do usuário. "
        "Depois responda SOMENTE com o JSON retornado pela tool (sem texto extra)."
    ),
    tools=[build_final_result],
)

# ---------- 5) PIPELINE ----------
root_agent = SequentialAgent(
    name="EvalPipeline",
    sub_agents=[candidate_agent, judges_parallel, finalizer_agent],
)

print("✅ root_agent created.")