"""Two-stage OpenJev-RLCD for causal JEV models with a thinking chat template."""

import math

from areno.api.jev.labels.protocol import encode_question, render_question, training_row
from areno.api.jev.labels.trainer import LabelJevTrainer
from areno.api.models import SamplingParams, TrainSequence


class RLCDTrainer(LabelJevTrainer):
    def _prepare_batch(self, indices, tokenizer, step):
        config = self.config
        total = config.epochs * math.ceil(len(self.questions) / config.batch_size)
        if config.max_steps is not None:
            total = min(total, config.max_steps)
        stage = 1 if step < total // 2 else 2
        stop = tokenizer.encode("</think>", add_special_tokens=False)
        if len(stop) != 1:
            raise ValueError("RLCD requires a single </think> token")
        prompts, labels = [], []
        for index in indices:
            question = self.questions[index]
            if isinstance(question, TrainSequence):
                raise ValueError("RLCD requires raw JEV requests and targets")
            state, prompt, target = question
            encoded = encode_question(state, prompt, tokenizer, target=target, max_seq_len=config.max_seq_len)
            if encoded["prompt_token_ids"][-1:] != stop:
                raise ValueError("RLCD needs a JEV template whose answer immediately follows </think>")
            content, _, _ = render_question(state, prompt, tokenizer=tokenizer)
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            if not text.rstrip().endswith("<think>"):
                raise ValueError("RLCD needs a thinking template ending with <think>")
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) > config.max_prompt_tokens or len(tokens) + config.max_new_tokens + 1 > config.max_seq_len:
                raise ValueError("RLCD prompt and rationale exceed token budget; refusing to truncate options")
            prompts.append(tokens)
            labels.append(training_row(encoded, temperature=config.label_temperature).features["label_jev"])

        sampling = SamplingParams(
            max_new_tokens=config.max_new_tokens,
            stop_token_ids=stop,
            seed=(config.seed + step) % (2**32),
        )
        print(
            f"RLCD step={step + 1} stage={stage} rollout_start questions={len(prompts)} M={config.n_samples}",
            flush=True,
        )
        self.instance.begin_rollout_session()
        try:
            results = self.instance.rollout_token_batch(prompts, config.n_samples, sampling)
        finally:
            self.instance.end_rollout_session()

        rows = []
        sampled = 0
        for group, (prefix, label, result) in enumerate(zip(prompts, labels, results, strict=True)):
            if len(result.sequences) != config.n_samples:
                raise ValueError("incomplete RLCD rollout group")
            for sequence in result.sequences:
                response = sequence.resp_tokens
                if not response or len(response) != len(sequence.resp_logprobs):
                    raise ValueError("RLCD requires sampled tokens and their log probabilities")
                # A forced readout delimiter conditions the answer but is not a policy action.
                suffix = [] if response[-1:] == stop else stop
                sampled += len(response)
                rows.append(
                    TrainSequence(
                        tokens=prefix + response + suffix,
                        prompt_mask=[True] * len(prefix) + [False] * len(response) + [True] * len(suffix),
                        logprobs=[0.0] * len(prefix) + sequence.resp_logprobs + [0.0] * len(suffix),
                        features={
                            "label_jev": {
                                **label,
                                "rlcd_stage": stage,
                                "group": group,
                                "samples": config.n_samples,
                            }
                        },
                    )
                )
        print(f"RLCD step={step + 1} rollout_done traces={len(rows)} sampled_tokens={sampled} train_start", flush=True)
        return rows
