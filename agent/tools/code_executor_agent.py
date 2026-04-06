from google.adk.agents import LlmAgent
from google.adk.code_executors import BuiltInCodeExecutor

code_executor_agent = LlmAgent(
    name="python_code_executor_agent",
    model="gemini-2.5-pro",
    instruction="""You are a specialized agent that executes Python code in a sandboxed environment.
When you receive a request that requires calculation, data analysis, or complex logic, write and execute a Python script to accomplish the task.
Assume you have access to common data science libraries like pandas and numpy.
Return the output of the code execution, such as printed values or the final result.""",
    description="Executes Python code to perform complex calculations, data analysis, or other programmatic tasks.",
    code_executor=BuiltInCodeExecutor()
)