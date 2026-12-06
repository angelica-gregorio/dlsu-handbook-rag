"""Ask a question from the command line: python scripts/ask.py "How many absences are allowed?" """

import sys

from handbook_rag.pipeline import RAGPipeline

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or input("Question: ")
    ans = RAGPipeline().answer(q)
    print(ans.answer)
    if ans.citations:
        print("\nSources:")
        for c in ans.citations:
            print(f"  - {c}")
