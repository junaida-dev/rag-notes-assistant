from rag import answer

while True:
    q = input("\nAsk a question (or 'quit'): ")
    if q.strip().lower() == "quit":
        break

    text, all_chunks, used = answer(q)

    print("\n" + text)
    print("\nChunks found (distance):")
    for c in all_chunks:
        mark = "USED   " if c in used else "ignored"
        print(f"  {mark} {c['distance']:.3f}  {c['source']}")