from rag import retrieve

IN_NOTES = [
    "When should I use the median instead of the mean?",
    "What is the difference between WHERE and HAVING?",
    "How do I stop a few huge values from skewing my average?",
    "How do I find outliers using the IQR rule?",
    "Why is correlation not causation?",
    "Should a bar chart start at zero?",
    "What does a left join do in SQL?",
    "What is a p-value?",
    "Why should I convert dates stored as text?",
    "How do I remove duplicate rows in pandas?",
]

NOT_IN_NOTES = [
    "What is a neural network?",
    "What is GraphQL?",
    "How do I write a Spark job?",
    "Who invented Python?",
    "What is the capital of Kerala?",
    "How do I bake a cake?",
]


def best_distance(question):
    return retrieve(question, n_results=1)[0]["distance"]


print("QUESTIONS THAT ARE IN THE NOTES")
in_scores = []
for q in IN_NOTES:
    d = best_distance(q)
    in_scores.append(d)
    print(f"  {d:.3f}  {q}")

print("\nQUESTIONS THAT ARE NOT IN THE NOTES")
out_scores = []
for q in NOT_IN_NOTES:
    d = best_distance(q)
    out_scores.append(d)
    print(f"  {d:.3f}  {q}")

print(f"\nWorst score among covered questions:   {max(in_scores):.3f}")
print(f"Best score among uncovered questions:  {min(out_scores):.3f}")