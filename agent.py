import ollama
from rag import retrieve, MAX_DISTANCE, WINDOW
import statistics
from datetime import datetime
import re

CHAT_MODEL = "qwen3:4b-instruct"
MAX_STEPS = 6   # safety limit: the loop can never run forever


def search_notes(query: str) -> str:
    """Search the user's study notes on data analysis: the analysis process, data
    cleaning, statistics, pandas, SQL, and charts. Use this for any question about
    those topics. Do not use it for greetings or small talk.

    Args:
        query: Search words. Use technical terms like median, mean, outliers, skewed
            data, missing values, join, IQR, correlation, instead of casual wording.
            For example, write "median outliers skewed data" and not "huge values
            messing up my average".
    Returns:
        Relevant passages from the notes, each with its source file name.
    """
    chunks = retrieve(query)
    good = [c for c in chunks if c["distance"] < MAX_DISTANCE]
    if good:
        best = good[0]["distance"]
        good = [c for c in good if c["distance"] <= best + WINDOW]

    distances = [round(c["distance"], 3) for c in chunks]
    print(f"   search_notes({query!r}) -> distances {distances}, kept {len(good)}")
    print(f"   kept from: {[c['source'] for c in good]}")

    if not good:
        return (
            "No relevant notes found for this query. You may try once more with "
            "different keywords. If it still fails, tell the user the notes do not cover it."
        )
    return "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in good)
def describe_numbers(numbers: str) -> str:
    """Calculate the mean, median and standard deviation of a list of numbers.
    Use this whenever the user gives numbers and asks for statistics.
    It only calculates. It does not explain anything. If the user also asks which
    statistic to use, or why, call search_notes as well.

    Args:
        numbers: The numbers separated by commas, for example "12, 15, 14, 300"

    Returns:
        The count, mean, median and standard deviation as text.
    """
    tokens = [x.strip() for x in numbers.replace(";", ",").split(",") if x.strip()]
    values, bad = [], []
    for t in tokens:
        try:
            values.append(float(t))
        except ValueError:
            bad.append(t)

    if bad:
        return f"Error: these items are not numbers: {', '.join(bad)}. Please fix them and try again."
    if not values:
        return "Error: no numbers were given."

    mean = statistics.mean(values)
    median = statistics.median(values)
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    print(f"   describe_numbers({values})")
    return (f"count={len(values)}, mean={mean:.2f}, median={median:.2f}, "
            f"standard deviation={spread:.2f}")


def save_summary(text: str) -> str:
    """Save a short summary to the file summaries.txt.
    Use this ONLY when the user explicitly asks to save something.

    Args:
        text: The summary text to save.

    Returns:
        A confirmation message.
    """
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open("summaries.txt", "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {text}\n")
    print("   save_summary(...) -> saved to summaries.txt")
    return "Saved to summaries.txt."


TOOLS = {"search_notes": search_notes,
         "describe_numbers": describe_numbers,
         "save_summary": save_summary,}

SYSTEM_PROMPT = """You are a study assistant for the user's notes on data analysis.
You MUST use tools. Never answer a question from memory.

Tools:
- search_notes: use for ANY question about data analysis, statistics, SQL, pandas, data cleaning or charts, including "which should I use" questions.
- describe_numbers: use whenever the user gives numbers. It returns the mean, median and standard deviation.
- save_summary: use ONLY when the user asks to save something.

If a question has several parts, use one tool for each part, then combine the results in your answer.
If the user gives numbers AND asks "which", "why" or "should", call BOTH describe_numbers and search_notes. Base the explanation only on what search_notes returned, and name the source file.
Say "I don't know based on the notes." ONLY after search_notes returned nothing relevant.
For greetings or small talk, answer directly without a tool.
Keep answers short and mention the source file names when you used the notes.
Only mention a file name if it appeared in the search_notes result. Never invent sources or add facts that are not in the result.
Never say "I don't know based on the notes." unless search_notes was called first and returned nothing relevant."""
SMALL_TALK = {
    "hello", "hi", "hey", "hi there", "hello there", "hey there",
    "good morning", "good afternoon", "good evening",
    "thanks", "thank you", "thanks a lot", "bye", "goodbye",
}


def is_small_talk(text):
    return text.strip().lower().strip("!.?, ") in SMALL_TALK
def fallback_results(question):
    """Run the tools in code when the model refuses to call them."""
    parts = []

    # Look for a list of values separated by commas or semicolons, like "5, 10, abc"
    match = re.search(r"[-\w.]+(?:\s*[,;]\s*[-\w.]+)+", question)
    if match:
        tokens = [t.strip() for t in re.split(r"[,;]", match.group(0))]
        numeric = [t for t in tokens if re.fullmatch(r"-?\d+(\.\d+)?", t)]
        if len(numeric) >= 2:   # only treat it as numbers if at least two really are numbers
            parts.append("Result of describe_numbers:\n" + describe_numbers(match.group(0)))

    parts.append("Search results from the notes:\n" + search_notes(question))
    return "\n\n".join(parts)

def run_agent(question):
    # Greetings skip the agent entirely
    if is_small_talk(question):
        reply = ollama.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": "You are a friendly study assistant for the "
                                              "user's data analysis notes. Reply to the user's "
                                              "message in one short sentence and offer to help "
                                              "with their notes."},
                {"role": "user", "content": question},
            ],
            options={"temperature": 0},
        )
        return reply.message.content

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    used_tool = False
    nudged = False

    for step in range(1, MAX_STEPS + 1):
        response = ollama.chat(
            model=CHAT_MODEL,
            messages=messages,
            tools=list(TOOLS.values()),
            options={"temperature": 0},
        )
        messages.append(response.message)

        # The model wants to give a final answer
        if not response.message.tool_calls:
            if not used_tool:
                messages.pop()   # throw away the answer that skipped the tools

                if not nudged:
                    # First time: remind the model
                    nudged = True
                    messages.append({
                        "role": "user",
                        "content": "You answered without using any tool. Pick the right tool and "
                                   "call it now: search_notes for questions about data analysis, "
                                   "describe_numbers when the user gives numbers, save_summary only "
                                   "if the user asked to save something. Only greetings and small "
                                   "talk may be answered without a tool.",
                    })
                    print(f"[step {step}] no tool used, sending the model back")
                    continue

                # Second time: run the tools in code
                print(f"[step {step}] model still skipped the tools, running them in code")
                found = fallback_results(question)
                used_tool = True
                messages.append({
                    "role": "user",
                    "content": found +
                               "\n\nAnswer my question using ONLY the results above, and name the "
                               "source file for anything that came from the notes. If a result is "
                               "an error, tell me what the error says. If nothing relevant was "
                               "found, say: I don't know based on the notes.",
                })
                continue

            return response.message.content

        # The model asked for tools: run them
        for call in response.message.tool_calls:
            used_tool = True
            name = call.function.name
            args = call.function.arguments
            print(f"[step {step}] model calls {name}({args})")

            if name in TOOLS:
                try:
                    result = TOOLS[name](**args)
                except Exception as e:
                    result = f"Error: {e}"
            else:
                result = f"Error: unknown tool '{name}'"

            messages.append({"role": "tool", "tool_name": name, "content": str(result)})

    return "Stopped: reached the step limit without a final answer."

# ------------------------------------------------------------ chat loop

while True:
    q = input("\nQuestion (or 'quit'): ")
    if q.strip().lower() == "quit":
        break
    print("\nAnswer:", run_agent(q))