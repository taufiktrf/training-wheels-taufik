import torch
import torch.nn.functional as F

LETTERS = "ABCD"


def _block(question, choices):
    opts = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, choices))
    return f"{question}\n{opts}\nAnswer:"


def format_mmlu_prompt(subject, question, choices, few_shot):
    header = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
    shots = "".join(
        f"{_block(ex['question'], ex['choices'])} {LETTERS[ex['answer']]}\n\n"
        for ex in few_shot
    )
    return header + shots + _block(question, choices)


def continuation_logprob(model, context_ids, continuation_ids, context_length):
    t = next(iter(model.state_dict().values()), None)
    device = t.device if t is not None else torch.device("cpu")

    # Left-truncate
    window = (context_ids + continuation_ids)[:-1][-context_length:]
    idx = torch.tensor([window], dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(idx)[0]

    n = len(continuation_ids)
    log_probs = F.log_softmax(logits[-n:].double(), dim=-1)
    return float(log_probs[range(n), continuation_ids].sum().item())


def mmlu_eval(model, encode, dev, test, *, num_shots, context_length):
    choice_ids = [encode(" " + l) for l in LETTERS]
    predictions, per_subject = {}, {}
    total_hits = total_questions = 0

    for subject, questions in test.items():
        shots = dev[subject][:num_shots]
        preds = []
        for ex in questions:
            prompt_ids = encode(
                format_mmlu_prompt(subject, ex["question"], ex["choices"], shots)
            )
            scores = [
                continuation_logprob(model, prompt_ids, c, context_length)
                for c in choice_ids
            ]
            preds.append(max(range(4), key=lambda i: (scores[i], -i)))

        hits = sum(p == ex["answer"] for p, ex in zip(preds, questions))
        predictions[subject] = preds
        per_subject[subject] = hits / len(questions)
        total_hits += hits
        total_questions += len(questions)

    return {
        "predictions": predictions,
        "per_subject": per_subject,
        "overall": total_hits / total_questions,
    }
