"""
Speculative Decoding — from-scratch implementation.

Algorithm: Leviathan et al. (2023) "Fast Inference from Transformers via Speculative Decoding"
https://arxiv.org/abs/2211.17192

How it works:
  1. Draft model generates K candidate tokens autoregressively (cheap)
  2. Target model scores ALL K tokens in ONE forward pass (the key trick)
  3. Each token is accepted or rejected based on min(1, p_target / p_draft)
  4. If all K accepted, target generates one bonus token
  5. Expected tokens per step = (1 - alpha^(K+1)) / (1 - alpha)
     where alpha = average acceptance rate

Why this is lossless:
  The acceptance-rejection scheme guarantees the output distribution
  is IDENTICAL to what the target model would produce alone.
  Speculative decoding is purely a latency optimization, not an approximation.
"""

import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


@dataclass
class SpecDecodingResult:
    """Stats from a single speculative decoding run."""
    generated_ids: torch.Tensor
    generated_text: str
    total_tokens: int
    total_draft_tokens: int
    accepted_tokens: int
    acceptance_rate: float
    num_steps: int                    # number of speculative steps
    avg_tokens_per_step: float        # actual tokens accepted per step


def _sample_from_residual(target_probs: torch.Tensor, draft_probs: torch.Tensor) -> torch.Tensor:
    """
    When a draft token is rejected, sample from the corrected distribution:
        residual = max(0, p_target - p_draft) / Z
    This ensures the overall distribution matches the target.
    """
    residual = torch.clamp(target_probs - draft_probs, min=0.0)
    residual_sum = residual.sum()
    if residual_sum < 1e-8:
        # Fallback: sample from target directly
        return torch.multinomial(target_probs, num_samples=1)
    return torch.multinomial(residual / residual_sum, num_samples=1)


@torch.no_grad()
def speculative_decode(
    target_model,
    draft_model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 200,
    num_speculative_tokens: int = 5,   # K: how many tokens draft proposes per step
    temperature: float = 1.0,          # 1.0 = full sampling, low → more greedy
    greedy: bool = True,               # if True, use argmax (deterministic, reproducible)
    eos_token_id: Optional[int] = None,
) -> SpecDecodingResult:
    """
    Run speculative decoding.

    Args:
        target_model: The large model we want to accelerate
        draft_model:  The small model that proposes tokens
        input_ids:    Tokenized prompt [1, seq_len]
        max_new_tokens: Maximum tokens to generate
        num_speculative_tokens: K — tokens drafted per step
        temperature:  Sampling temperature (only used when greedy=False)
        greedy:       If True, use argmax acceptance (deterministic)
        eos_token_id: Stop generating at this token
    """
    device = input_ids.device
    current_ids = input_ids.clone()

    total_draft_tokens = 0
    accepted_tokens = 0
    num_steps = 0
    tokens_generated = 0

    while tokens_generated < max_new_tokens:
        n_new = min(num_speculative_tokens, max_new_tokens - tokens_generated)
        prompt_len = current_ids.shape[1]

        # --- STEP 1: Draft model generates K tokens ---
        # Each token is generated autoregressively (K forward passes on small model)
        draft_ids = []
        draft_logits_list = []
        draft_input = current_ids.clone()

        for _ in range(n_new):
            draft_out = draft_model(draft_input)
            logits = draft_out.logits[:, -1, :]    # [1, vocab_size]
            draft_logits_list.append(logits.clone())

            if greedy:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            draft_ids.append(next_token)
            draft_input = torch.cat([draft_input, next_token], dim=1)

            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

        num_draft = len(draft_ids)
        total_draft_tokens += num_draft

        # Stack draft tokens: [1, num_draft]
        draft_tokens = torch.cat(draft_ids, dim=1)

        # --- STEP 2: Target model scores draft tokens in ONE forward pass ---
        # Input: [current_ids | draft_tokens], shape [1, prompt_len + num_draft]
        target_input = torch.cat([current_ids, draft_tokens], dim=1)
        target_out = target_model(target_input)

        # Target logits for positions [prompt_len-1 : prompt_len+num_draft-1]
        # Position i predicts token i+1, so:
        #   target_logits[0] predicts draft_ids[0]
        #   target_logits[k-1] predicts draft_ids[k-1]
        #   target_logits[k] is the "bonus token" after all drafts
        target_logits = target_out.logits[:, prompt_len - 1: prompt_len + num_draft, :]

        # --- STEP 3: Accept or reject each draft token ---
        num_accepted = 0

        for i in range(num_draft):
            draft_token = draft_ids[i].item()

            if greedy:
                # Greedy acceptance: accept if target also picks this token
                target_best = target_logits[:, i, :].argmax(dim=-1).item()
                accepted = (draft_token == target_best)
            else:
                # Stochastic acceptance: accept with prob min(1, p_target / p_draft)
                target_probs = F.softmax(target_logits[:, i, :] / temperature, dim=-1)[0]
                draft_probs = F.softmax(draft_logits_list[i] / temperature, dim=-1)[0]
                p_target = target_probs[draft_token].item()
                p_draft = max(draft_probs[draft_token].item(), 1e-8)
                acceptance_prob = min(1.0, p_target / p_draft)
                accepted = (torch.rand(1).item() < acceptance_prob)

            if accepted:
                num_accepted += 1
                current_ids = torch.cat([current_ids, draft_ids[i]], dim=1)
                tokens_generated += 1

                if eos_token_id is not None and draft_token == eos_token_id:
                    break
                if tokens_generated >= max_new_tokens:
                    break
            else:
                # Rejection: sample a replacement token from corrected distribution
                if greedy:
                    replacement = target_logits[:, i, :].argmax(dim=-1, keepdim=True)
                else:
                    t_probs = F.softmax(target_logits[:, i, :] / temperature, dim=-1)[0]
                    d_probs = F.softmax(draft_logits_list[i] / temperature, dim=-1)[0]
                    replacement = _sample_from_residual(t_probs, d_probs).unsqueeze(0)

                current_ids = torch.cat([current_ids, replacement], dim=1)
                tokens_generated += 1
                break  # Stop this step — remaining drafts are invalid

        accepted_tokens += num_accepted
        num_steps += 1

        # --- STEP 4: Bonus token ---
        # If ALL K draft tokens were accepted, target generates one more for free
        # (We already ran the target forward pass — the last logit is the bonus)
        if num_accepted == num_draft and tokens_generated < max_new_tokens:
            bonus_logits = target_logits[:, num_draft, :]
            if greedy:
                bonus_token = bonus_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(bonus_logits / temperature, dim=-1)
                bonus_token = torch.multinomial(probs, num_samples=1)

            current_ids = torch.cat([current_ids, bonus_token], dim=1)
            tokens_generated += 1
            accepted_tokens += 1

            if eos_token_id is not None and bonus_token.item() == eos_token_id:
                break

        if eos_token_id is not None:
            last_token = current_ids[0, -1].item()
            if last_token == eos_token_id:
                break

    generated_ids = current_ids[:, input_ids.shape[1]:]
    acceptance_rate = accepted_tokens / max(total_draft_tokens, 1)
    avg_tokens_per_step = tokens_generated / max(num_steps, 1)

    return SpecDecodingResult(
        generated_ids=generated_ids,
        generated_text="",          # filled in by benchmark.py after decode
        total_tokens=tokens_generated,
        total_draft_tokens=total_draft_tokens,
        accepted_tokens=accepted_tokens,
        acceptance_rate=acceptance_rate,
        num_steps=num_steps,
        avg_tokens_per_step=avg_tokens_per_step,
    )
