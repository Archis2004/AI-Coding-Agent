import google.generativeai as genai
import os
from dotenv import load_dotenv
import argparse

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Please set it in your .env file.")

genai.configure(api_key=api_key)

model = genai.GenerativeModel('gemini-2.5-pro')

PROMPTS = {
    "generate": """
        You are an expert software developer and coding assistant.
        Your task is to fulfill the user's request.
        Generate only the code required for the following instruction, with no extra explanation.

        Instruction: "{instruction}"

        Generated Code:
    """,
    "debug": """
        You are an expert software debugger with a keen eye for finding and fixing errors.
        Your task is to analyze the provided code, identify any bugs, and provide the corrected version.
        Provide only the corrected code. You can add brief comments to explain the corrections.

        Buggy Code:
        ---
        {code}
        ---

        Corrected Code:
    """,
    "refactor": """
        You are an expert software developer specializing in writing clean, efficient, and readable code.
        Refactor the following code based on the user's request.
        Provide only the refactored code, with no extra explanation.

        User Request: "{instruction}"
        Original Code:
        ---
        {code}
        ---

        Refactored Code:
    """,
    "optimize": """
        You are an expert in code optimization, skilled in making code run faster and use less memory.
        Analyze the following code and optimize it for performance.
        Provide only the optimized code. You can add brief comments to explain the optimizations.

        Original Code:
        ---
        {code}
        ---

        Optimized Code:
    """
}

def detect_task(query: str, code_provided: bool) -> str:

    print(" Agent is detecting the task type...")
    
    task_detection_prompt = f"""
        You are an intelligent routing agent. Your job is to determine the user's intent and classify it into one of the following categories: 'generate', 'debug', 'refactor', 'optimize'.

        Here are the definitions of each category:
        - 'generate': The user wants to create new code from a description. No existing code is provided.
        - 'debug': The user has provided existing code that is broken or has errors and wants it fixed.
        - 'refactor': The user has provided working code and wants it improved for readability, style, or to follow a specific pattern.
        - 'optimize': The user has provided working code and wants it to be made more performant (faster, less memory).

        Based on the user's query and whether they provided a code file, output ONLY the name of the category.

        ---
        User Query: "{query}"
        Code Provided: {'Yes' if code_provided else 'No'}
        ---
        
        Your output:
    """
    
    try:
        response = model.generate_content(task_detection_prompt)
        detected_task = response.text.strip().lower()

        if detected_task in PROMPTS:
            print(f" Task detected: {detected_task.upper()}")
            return detected_task
        else:
            print(f" Warning: Could not reliably detect task. Defaulting to 'generate' or 'refactor'.")
            return "generate" if not code_provided else "refactor"
            
    except Exception as e:
        print(f" An error occurred during task detection: {e}")
        return None

def run_agent(task: str, instruction: str, code: str = None):
    print(f" Agent starting task: {task.upper()}")

    prompt_template = PROMPTS[task]
    prompt = prompt_template.format(instruction=instruction, code=code)

    try:
        response = model.generate_content(prompt)
        result = response.text.strip().replace("```python", "").replace("```", "").strip()
        
        print(f" Agent finished. Result below:")
        print("------------------------------------")
        print(result)
        print("------------------------------------")
        return result

    except Exception as e:
        print(f" An error occurred while communicating with the AI model: {e}")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="An auto-tasking AI coding agent.")
    parser.add_argument(
        "query",
        type=str,
        help="The natural language instruction for the agent (e.g., 'fix this code', 'make this faster')."
    )
    parser.add_argument(
        "-f", "--file",
        type=str,
        help="Path to the file containing code to process."
    )
    
    args = parser.parse_args()
    
    input_code = None
    if args.file:
        try:
            with open(args.file, 'r') as f:
                input_code = f.read()
        except FileNotFoundError:
            print(f" Error: File not found at '{args.file}'")
            exit(1)
            
    detected_task = detect_task(query=args.query, code_provided=(input_code is not None))
    
    if detected_task:
        run_agent(task=detected_task, instruction=args.query, code=input_code)