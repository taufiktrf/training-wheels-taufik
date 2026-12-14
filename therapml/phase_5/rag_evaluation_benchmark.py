from functools import cache
import json
from math import isfinite
from pathlib import Path
from statistics import fmean
import sys
from urllib.request import urlopen

import torch
from json_repair import loads as load_judge_json
from ragas import SingleTurnSample
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
from ragas.metrics.collections import AnswerRelevancy, Faithfulness
from transformers import pipeline

from therapml.phase_5.rag_pipeline import RAGPipeline
from therapml.phase_5.rerank import cross_encoder

DATA_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa"
    "&config=distractor&split=validation&offset=12&length=15"
)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
JUDGE = "Qwen/Qwen2.5-3B-Instruct"
EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REPORT_PATH = Path(__file__).with_name("artifacts") / "rag_evaluation.txt"


def complete(generator, prompt, max_tokens):
    messages = [{"role": "user", "content": prompt}]
    output = generator(
        messages, max_new_tokens=max_tokens, do_sample=False, return_full_text=False
    )
    return output[0]["generated_text"].strip()


class LocalJudge(InstructorBaseRagasLLM):
    def __init__(self, generator):
        self.generator = generator

    @cache
    def generate(self, prompt, response_model):
        reply = complete(
            self.generator,
            prompt + "\nReturn only compact JSON with short verdict reasons.",
            1024,
        )
        text = reply[reply.find("{") : reply.rfind("}") + 1]
        return response_model.model_validate(load_judge_json(text, strict=True))

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)


def evaluate(rows):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    reader = pipeline("text-generation", model=MODEL, device=device, dtype="auto")
    judge = LocalJudge(
        pipeline("text-generation", model=JUDGE, device=device, dtype="auto")
    )
    embeddings = HuggingFaceEmbeddings(model=EMBEDDING, device=device)
    retrieval_metrics = IDBasedContextPrecision(), IDBasedContextRecall()
    faithfulness = Faithfulness(llm=judge)
    relevancy = AnswerRelevancy(llm=judge, embeddings=embeddings, strictness=1)
    configurations = {"Hybrid": None, "Hybrid + reranker": cross_encoder(RERANKER)}
    scores = {name: [] for name in configurations}
    abstentions = dict.fromkeys(configurations, 0)

    for item in rows:
        row = item["row"]
        question = row["question"]
        context = row["context"]
        documents = {
            title: " ".join(sentences)
            for title, sentences in zip(context["title"], context["sentences"])
        }
        rag = RAGPipeline(
            documents,
            embeddings.embed_texts,
            lambda prompt: complete(reader, prompt + "\nUse one short sentence.", 64),
            encode=lambda text: reader.tokenizer.encode(text, add_special_tokens=False),
            decode=reader.tokenizer.decode,
            context_budget=1024,
            min_relevance=0.30,
        )
        for name, score_fn in configurations.items():
            rag.score_fn = score_fn
            result = rag.answer(question)
            sample = SingleTurnSample(
                retrieved_context_ids=result["doc_ids"],
                reference_context_ids=sorted(set(row["supporting_facts"]["title"])),
            )
            p, r = (metric.single_turn_score(sample) for metric in retrieval_metrics)
            answer = result["answer"]
            f = a = 0.0
            if result["abstained"] or not answer:
                abstentions[name] += 1
            else:
                f = faithfulness.score(
                    user_input=question,
                    response=answer,
                    retrieved_contexts=result["contexts"],
                ).value
                a = relevancy.score(user_input=question, response=answer).value
            scores[name].append(
                tuple(value if isfinite(value) else 0.0 for value in (p, r, f, a))
            )
            print(f"Row {item['row_idx']} / {name} scored", file=sys.stderr, flush=True)

    averages = {name: tuple(map(fmean, zip(*items))) for name, items in scores.items()}
    best = max(averages, key=lambda name: fmean(averages[name]))
    row_numbers = ", ".join(str(item["row_idx"]) for item in rows)
    table_row = "{:<19}" + "  {:>17}" * 5 + "  {:>11}"
    lines = [
        "Task 9 — Ragas evaluation",
        f"HotpotQA distractor validation rows {row_numbers}. Ten passages per question, up to five retrieved.",
        f"Reader {MODEL}. Judge {JUDGE}. Embedder {EMBEDDING}.",
        f"Hybrid + reranker uses {RERANKER}. Both use a 1,024-token context budget and short answers.",
        "Precision and recall use labeled passage IDs. Abstentions score zero on answer metrics. Undefined scores count as zero.",
        f"Best on this sample — {best} (highest mean of the four scores).",
        "",
        table_row.format(
            "Configuration",
            "Context precision",
            "Context recall",
            "Faithfulness",
            "Answer relevancy",
            "Mean",
            "Abstained",
        ),
    ]
    for name, metrics in averages.items():
        values = [f"{value:.3f}" for value in (*metrics, fmean(metrics))]
        lines.append(
            table_row.format(name, *values, f"{abstentions[name]}/{len(rows)}")
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    source = (
        Path(sys.argv[1]).open(encoding="utf-8")
        if sys.argv[1:]
        else urlopen(DATA_URL, timeout=30)
    )
    with source:
        rows = json.load(source)["rows"]
    report = evaluate(rows)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report, end="")
