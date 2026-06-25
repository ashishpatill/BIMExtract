"""Knowledge distillation from ColQwen2.5 teacher to smaller student model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Optional


class DistillationTrainer:
    """Knowledge distillation trainer."""

    def __init__(
        self,
        teacher_model,
        student_model,
        temperature: float = 4.0,
        alpha: float = 0.5,
    ):
        self.teacher = teacher_model
        self.teacher.eval()
        self.student = student_model
        self.temperature = temperature
        self.alpha = alpha

    def distillation_loss(self, student_logits, teacher_logits, labels):
        """KL-divergence distillation loss."""
        soft_targets = F.softmax(teacher_logits / self.temperature, dim=-1)
        soft_prob = F.log_softmax(student_logits / self.temperature, dim=-1)
        kd_loss = (
            F.kl_div(soft_prob, soft_targets, reduction="batchmean")
            * (self.temperature**2)
        )
        ce_loss = F.cross_entropy(student_logits, labels)
        return self.alpha * kd_loss + (1 - self.alpha) * ce_loss

    def train_epoch(
        self, dataloader: DataLoader, optimizer, device: str = "cpu"
    ):
        """Single training epoch."""
        self.student.train()
        total_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.no_grad():
                teacher_outputs = self.teacher(inputs)

            student_outputs = self.student(inputs)
            loss = self.distillation_loss(
                student_outputs, teacher_outputs, labels
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    def evaluate(self, dataloader: DataLoader, device: str = "cpu") -> dict:
        """Evaluate student vs teacher accuracy."""
        self.student.eval()
        student_correct = 0
        teacher_correct = 0
        total = 0

        with torch.no_grad():
            for batch in dataloader:
                inputs, labels = batch
                inputs = inputs.to(device)
                labels = labels.to(device)

                student_out = self.student(inputs)
                teacher_out = self.teacher(inputs)

                student_correct += (
                    (student_out.argmax(-1) == labels).sum().item()
                )
                teacher_correct += (
                    (teacher_out.argmax(-1) == labels).sum().item()
                )
                total += labels.size(0)

        return {
            "student_accuracy": student_correct / total if total > 0 else 0,
            "teacher_accuracy": teacher_correct / total if total > 0 else 0,
            "retention_rate": (
                student_correct / teacher_correct if teacher_correct > 0 else 0
            ),
        }
