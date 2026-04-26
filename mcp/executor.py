# MCP executor module - Executes skills decided by Llama LLM agent
from mcp.registry import TOOLS  # Import skill registry

def execute_tool(tool_name, args):
    # MCP skill execution - Look up and execute the skill requested by Llama agent
    tool = TOOLS.get(tool_name)

    if tool:
        # Execute the skill function with arguments provided by LLM
        return tool["function"](**args)

    return "Tool not found"