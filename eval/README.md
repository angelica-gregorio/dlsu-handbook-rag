# Evaluation set

`questions.jsonl` has one question per line:

| field | meaning |
|---|---|
| `question` | phrased the way a real student would ask it |
| `ground_truth` | the correct answer, written from the handbook text |
| `section_id` | the handbook section that contains the answer (used for retrieval hit rate) |
| `category` | academics, discipline, conduct, student-life, out-of-scope, ... |
| `answerable` | `false` for questions the handbook does not answer (tests refusal) |

Target: 50 to 100 questions, about 10% unanswerable. Ask classmates for real
questions; they are more varied than ones you write yourself. Rows whose
`ground_truth` still starts with `TODO` are skipped.
