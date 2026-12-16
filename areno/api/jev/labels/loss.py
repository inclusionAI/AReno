"""Proper scores on restricted answer-position LM-label probabilities."""


def label_distribution(logits, label_ids, temperature=1.0):
    import torch

    if logits.ndim != 1 or not torch.isfinite(logits).all():
        raise ValueError("expected finite one-dimensional vocabulary logits")
    if not 0 < temperature < float("inf"):
        raise ValueError("temperature must be finite and positive")
    if (
        len(label_ids) < 2
        or len(set(label_ids)) != len(label_ids)
        or min(label_ids) < 0
        or max(label_ids) >= logits.numel()
    ):
        raise ValueError("expected distinct valid label IDs")
    selected = logits.float()[label_ids]
    return (
        selected - logits.float().logsumexp(0),
        (selected / temperature).softmax(0),
        (selected.logsumexp(0) - logits.float().logsumexp(0)).exp(),
    )


def _label_rows(pack, logits):
    import torch

    questions = pack["_label_questions"]
    if len(questions) != logits.shape[0]:
        raise ValueError("one answer-position logit row is required per question")
    for row, question in zip(logits, questions, strict=True):
        ids, temperature = question["ids"], question["temperature"]
        _, probabilities, mass = label_distribution(row, ids, temperature)
        target = row.new_tensor(question["target"], dtype=torch.float32)
        if (
            target.shape != probabilities.shape
            or not torch.isfinite(target).all()
            or (target < 0).any()
            or not torch.isclose(target.sum(), target.new_tensor(1.0), atol=1e-5)
        ):
            raise ValueError("invalid target distribution")
        yield row, ids, temperature, probabilities, target, mass


def _label_loss(pack, logits, score, metric):
    import torch

    losses, masses, accuracies = [], [], []
    for row, ids, temperature, probabilities, target, mass in _label_rows(pack, logits):
        losses.append(score(row, ids, temperature, probabilities, target))
        masses.append(mass.detach())
        accuracies.append((probabilities.argmax() == target.argmax()).float().detach())
    mean = torch.stack(losses).mean()
    return mean * pack.get("_label_weight", 1.0), {
        metric: mean.detach(),
        "label_mass": torch.stack(masses).mean(),
        "label_accuracy": torch.stack(accuracies).mean(),
    }


def _cross_entropy(row, ids, temperature, probabilities, target):
    log_probs = (row.float()[ids] / temperature).log_softmax(0)
    return -(target * log_probs).sum()


def label_jev_loss_fn(pack, logits):
    return _label_loss(pack, logits, _cross_entropy, "label_ce")


def rlcd_loss_fn(pack, logits):
    """OpenJev-RLCD Algorithm 1 with a negative multiclass Brier reward."""
    import torch

    from areno.api.backend.cuda.losses import response_layout, sequence_sum

    questions = pack["_label_questions"]
    stage = questions[0]["rlcd_stage"]
    samples = questions[0]["samples"]
    if samples < 2 or len(questions) % samples or stage not in (1, 2):
        raise ValueError("invalid RLCD stage or incomplete rollout group")
    for start in range(0, len(questions), samples):
        group = questions[start : start + samples]
        if any(q != group[0] for q in group) or group[0]["samples"] != samples or group[0]["rlcd_stage"] != stage:
            raise ValueError("RLCD microbatches must preserve complete question groups")

    scores, masses, correct = [], [], []
    for _, _, _, probs, target, mass in _label_rows(pack, logits):
        scores.append((probs - target).square().sum())
        masses.append(mass.detach())
        correct.append((probs.argmax() == target.argmax()).float())
    brier = torch.stack(scores)
    loss = brier.mean()
    metrics = {
        "rlcd_stage": float(stage),
        "rlcd_brier": loss.detach(),
        "rlcd_reward": -loss.detach(),
        "rlcd_rollout_tokens": pack["packed_response_mask"].float().sum() / len(questions),
        "label_mass": torch.stack(masses).mean(),
        "label_accuracy": torch.stack(correct).mean(),
    }
    if stage == 2:
        actions = pack["_rlcd_actions"]
        layout = response_layout(pack, actions, need_sequences=True)
        logp = sequence_sum(actions, layout)
        reference = sequence_sum(pack["_rlcd_reference"].detach(), layout)
        kl = logp.detach() - reference
        reward = (-brier.detach() - 0.04 * kl).reshape(-1, samples)
        baseline = (reward.sum(1, keepdim=True) - reward) / (samples - 1)
        advantage = (reward - baseline).flatten()
        policy = -(advantage * logp).mean()
        loss = loss + 0.3 * policy
        metrics.update(rlcd_policy_loss=policy.detach(), rlcd_adv_abs=advantage.abs().mean(), rlcd_kl=kl.mean())
    return loss * pack.get("_label_weight", 1.0), metrics
