#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Minimal, heavily-commented Teacher->Student KD skeleton inspired by OpenSeeker's
"Asymmetric Context Training" description (arXiv:2603.15594, Section 3.3.3).

IMPORTANT:
    - This is a didactic skeleton, not an official reproduction script.
    - The goal is to show *where* teacher/student output comparison happens and
      *where* backpropagation is triggered.
    - To keep this file runnable in isolation, we use tiny placeholder models
      and random toy data.

What this script demonstrates:
    1) Forward pass for the student model.
    2) Forward pass for the teacher model under `torch.no_grad()`.
    3) Teacher-vs-student logit comparison via KL divergence.
    4) Optional supervised next-token loss on student labels.
    5) Combined loss and `loss.backward()` for student-only updates.

If you need production-grade distributed distillation, see Megatron-Bridge's
existing distillation examples under examples/distillation/llama/.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# 1) Configuration dataclass
# -----------------------------
# We centralize all hyperparameters here so the skeleton is easy to tweak.
# In real projects this is usually loaded from YAML/Hydra or argparse.
@dataclass
class TrainConfig:
    """Configuration for the minimal ACT-style KD demo."""

    # Vocabulary size for the toy language modeling task.
    vocab_size: int = 512

    # Sequence length for each synthetic sample.
    seq_len: int = 64

    # Batch size for each training step.
    batch_size: int = 8

    # Hidden dimension of the tiny MLP LM.
    hidden_dim: int = 256

    # Number of toy optimization steps to run.
    train_steps: int = 20

    # Distillation temperature for softened probability distributions.
    # Typical KD values are in [1, 4].
    kd_temperature: float = 2.0

    # Weight for KL distillation term.
    kd_weight: float = 0.7

    # Weight for student supervised CE term.
    ce_weight: float = 0.3

    # Learning rate for student optimizer.
    lr: float = 1e-3

    # Seed for deterministic toy behavior.
    seed: int = 7


# ---------------------------------------------------------
# 2) Tiny language model used as teacher / student backbone
# ---------------------------------------------------------
# This toy LM maps token IDs -> embeddings -> MLP -> logits.
# We intentionally keep architecture tiny so the script focuses on KD flow.
class TinyLM(nn.Module):
    """A tiny token-level model that returns logits of shape [B, T, V]."""

    def __init__(self, vocab_size: int, hidden_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [batch, seq]
        x = self.embedding(input_ids)  # [B, T, H]
        logits = self.ffn(x)  # [B, T, V]
        return logits


# -----------------------------------------------------
# 3) Toy data iterator with "asymmetric context" flavor
# -----------------------------------------------------
# In OpenSeeker ACT, teacher and student may condition on asymmetrical context.
# Here we mimic this idea by giving:
#   - teacher_input_ids: "fuller" context
#   - student_input_ids: context with random masking/dropout
# This is only a stand-in for the real ACT preprocessing pipeline.
def synthetic_act_batch_iterator(cfg: TrainConfig, device: torch.device) -> Iterator[dict[str, torch.Tensor]]:
    """Yield synthetic ACT-style batches forever."""

    while True:
        # Random token sequences as a toy corpus.
        full_context = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.seq_len), device=device)

        # Student receives a degraded version of teacher context to mimic asymmetry.
        student_input = full_context.clone()
        drop_mask = torch.rand_like(student_input.float()) < 0.15
        student_input[drop_mask] = 0

        # Teacher sees full context.
        teacher_input = full_context

        # Standard next-token labels for student CE loss.
        # For simplicity: label_t = token_{t+1}; last token label ignored.
        labels = torch.roll(full_context, shifts=-1, dims=1)
        labels[:, -1] = -100

        yield {
            "teacher_input_ids": teacher_input,
            "student_input_ids": student_input,
            "labels": labels,
        }


# ---------------------------------------------------
# 4) KD loss helper: compare teacher/student logits
# ---------------------------------------------------
# This is the *core* answer to your question:
# "Where is teacher-vs-student output comparison done?"
# -> It is done here via KL divergence between softened distributions.
def kd_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Compute token-level KL(student || teacher) with KD temperature scaling."""

    # Shape assumptions: [B, T, V] for both teacher and student.
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "Teacher and student logits must have the same shape for KL distillation. "
            f"Got student={student_logits.shape}, teacher={teacher_logits.shape}."
        )

    # Apply temperature scaling.
    # Student uses log_softmax for numerical stability in KL input.
    s_log_probs = F.log_softmax(student_logits / temperature, dim=-1)

    # Teacher uses softmax; detached by caller via torch.no_grad().
    t_probs = F.softmax(teacher_logits / temperature, dim=-1)

    # KLDivLoss expects (log_probs, probs).
    # We use reduction='batchmean' to average across batch while preserving scale.
    kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean")

    # Standard KD convention multiplies by T^2 to preserve gradient magnitudes.
    return kl * (temperature**2)


# ----------------------------------------------------------
# 5) One training step: forward, compare, backward, optimize
# ----------------------------------------------------------
def train_one_step(
    *,
    teacher: nn.Module,
    student: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    cfg: TrainConfig,
) -> dict[str, float]:
    """Run one student distillation step and return scalar logs."""

    # Put modules in train/eval mode as appropriate.
    # Teacher is frozen: eval mode + no_grad.
    teacher.eval()
    student.train()

    # Clear previous student gradients.
    optimizer.zero_grad(set_to_none=True)

    # ---------------------------------------------------------
    # A) Teacher forward pass (NO gradient tracking on purpose)
    # ---------------------------------------------------------
    # This ensures no memory/compute is spent on teacher backprop.
    with torch.no_grad():
        teacher_logits = teacher(batch["teacher_input_ids"])  # [B, T, V]

    # ---------------------------------------------------
    # B) Student forward pass (WITH gradient tracking)
    # ---------------------------------------------------
    student_logits = student(batch["student_input_ids"])  # [B, T, V]

    # --------------------------------------------------------
    # C) Teacher-vs-student output comparison (KD objective)
    # --------------------------------------------------------
    loss_kd = kd_kl_loss(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        temperature=cfg.kd_temperature,
    )

    # -------------------------------------------------------------
    # D) Optional supervised CE objective on student next-token LM
    # -------------------------------------------------------------
    # Flatten [B, T, V] -> [B*T, V], labels [B, T] -> [B*T].
    # `ignore_index=-100` skips positions without supervision.
    loss_ce = F.cross_entropy(
        student_logits.view(-1, cfg.vocab_size),
        batch["labels"].view(-1),
        ignore_index=-100,
    )

    # -----------------------------------------------------
    # E) Final weighted loss and BACKPROPAGATION trigger
    # -----------------------------------------------------
    # This is the exact place where student parameters receive gradients.
    loss = cfg.kd_weight * loss_kd + cfg.ce_weight * loss_ce

    # Backprop through student graph only.
    # (Teacher graph does not exist due to torch.no_grad().)
    loss.backward()

    # Update student parameters.
    optimizer.step()

    return {
        "loss_total": float(loss.detach().cpu()),
        "loss_kd": float(loss_kd.detach().cpu()),
        "loss_ce": float(loss_ce.detach().cpu()),
    }


# -----------------------------------------
# 6) Main training loop for the toy example
# -----------------------------------------
def main() -> None:
    """Run the minimal ACT-style teacher-student distillation demo."""

    cfg = TrainConfig()

    # Reproducibility for this toy script.
    torch.manual_seed(cfg.seed)

    # Use CUDA if available; otherwise CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Teacher is deliberately larger than student (common KD setup).
    teacher = TinyLM(vocab_size=cfg.vocab_size, hidden_dim=cfg.hidden_dim * 2).to(device)
    student = TinyLM(vocab_size=cfg.vocab_size, hidden_dim=cfg.hidden_dim).to(device)

    # Freeze teacher parameters permanently.
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Optimizer updates student only.
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr)

    # Synthetic iterator for demo batches.
    data_iter = synthetic_act_batch_iterator(cfg, device)

    print("[INFO] Starting minimal ACT-style KD demo")
    print(f"[INFO] device={device}, steps={cfg.train_steps}")

    for step in range(1, cfg.train_steps + 1):
        batch = next(data_iter)
        logs = train_one_step(
            teacher=teacher,
            student=student,
            optimizer=optimizer,
            batch=batch,
            cfg=cfg,
        )

        # Frequent logging for educational clarity.
        print(
            f"[step {step:03d}] "
            f"loss_total={logs['loss_total']:.4f} "
            f"loss_kd={logs['loss_kd']:.4f} "
            f"loss_ce={logs['loss_ce']:.4f}"
        )

    print("[INFO] Done. This demonstrates teacher/student comparison + backward flow.")


if __name__ == "__main__":
    main()
