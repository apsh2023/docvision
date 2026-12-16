"""Run manually with the synthetic Task 8I memo and local Ollama."""
import json

from src.pipeline import DocumentPipeline


if __name__ == "__main__":
    pipeline = DocumentPipeline()
    try:
        info = pipeline.prepare("data/raw/holdout-8i/B/upload.pdf")
        print(json.dumps(info), flush=True)
        if info["status"] != "ready":
            raise SystemExit(1)
        for mode, question in [
            ("question", "What was cash at year-end?"),
            ("question", "What share of royalties comes from the largest licensee and what is its name?"),
            ("question", "Who is the lender?"),
            ("summary", ""),
            ("key_information", ""),
        ]:
            result = pipeline.analyze(session_id=info["session_id"], mode=mode, question=question)
            print(json.dumps({k: v for k, v in result.items() if k != "metadata"}), flush=True)
    finally:
        pipeline.clear()
