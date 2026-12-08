import ollama

CHAT_MODEL = "qwen3:4b-instruct"


def multiply(a: int, b: int) -> int:
    """Multiply two whole numbers.

    Args:
        a: The first number
        b: The second number

    Returns:
        The product of the two numbers
    """
    return a * b


messages = [{"role": "user", "content": "What is 4821 times 379?"}]
response = ollama.chat(model=CHAT_MODEL, messages=messages, tools=[multiply])
messages.append(response.message)

print("Did the model ask for a tool?", bool(response.message.tool_calls))

if response.message.tool_calls:
    for call in response.message.tool_calls:
        print("Tool requested:", call.function.name, call.function.arguments)
        result = multiply(**call.function.arguments)
        print("Result from our code:", result)
        messages.append({"role": "tool", "tool_name": call.function.name, "content": str(result)})

    final = ollama.chat(model=CHAT_MODEL, messages=messages, tools=[multiply])
    print("\nFinal answer:", final.message.content)
else:
    print("Answer without a tool:", response.message.content)