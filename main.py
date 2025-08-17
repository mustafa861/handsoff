import os
from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, Runner
from agents.run import RunConfig
from dotenv import load_dotenv, find_dotenv
from agents.tool import function_tool
import asyncio

load_dotenv(find_dotenv())

gemini_api_key = os.getenv("GEMINI_API_KEY")

provider = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider
)

run_config = RunConfig(
    model=model,
    model_provider=provider,
    tracing_disabled=True
)


first_agent=Agent(
    name="math_tutor",
    instructions="you are math tutor."
),

second_agent=Agent(
    name="english_tutor",
    instructions="you are english tutor"
)

triage_agent=Agent(
    name="triage_agent",
    instructions="when user ask about maths question you handsoff maths tutor when user ask about english question you handsoff english tutor"
)

result = Runner.run_sync(triage_agent, "sum of 2+3", run_config=run_config)
print(result.final_output)


