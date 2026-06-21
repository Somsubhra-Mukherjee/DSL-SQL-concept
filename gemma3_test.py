from ollama import chat

DEFAULT_MODEL = 'gemma3:1b'

def build_prompt(question: str) -> str:
    return f"""You are a text to sql expert and you generate sql queries from natural language prompts.
Question:
{question}
"""

def run_gemma3_test(question: str, model_name: str = DEFAULT_MODEL) -> str:
    response = chat(
        model=model_name,
        messages=[
            {
                'role': 'user',
                'content': build_prompt(question)
            }
        ]
    )
    return response['message']['content'].strip()

if __name__ == "__main__":
    print(run_gemma3_test("How many orders have a total amount greater than 1000?"))