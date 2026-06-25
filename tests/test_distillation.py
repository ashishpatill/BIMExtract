"""Tests for knowledge distillation."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.distillation.teacher_student import DistillationTrainer


def test_distillation_imports():
    assert DistillationTrainer is not None


def test_distillation_loss():
    import torch
    import torch.nn as nn

    teacher = nn.Linear(10, 5)
    student = nn.Linear(10, 5)
    trainer = DistillationTrainer(teacher, student, temperature=4.0, alpha=0.5)

    student_logits = torch.randn(4, 5)
    teacher_logits = torch.randn(4, 5)
    labels = torch.randint(0, 5, (4,))

    loss = trainer.distillation_loss(student_logits, teacher_logits, labels)
    assert loss.item() > 0
    assert isinstance(loss.item(), float)


def test_train_epoch():
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    teacher = nn.Sequential(
        nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 5)
    )
    student = nn.Sequential(
        nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 5)
    )

    trainer = DistillationTrainer(teacher, student, temperature=4.0, alpha=0.5)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.01)

    x = torch.randn(32, 20)
    y = torch.randint(0, 5, (32,))
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=8)

    loss = trainer.train_epoch(loader, optimizer, device="cpu")
    assert loss > 0
    assert isinstance(loss, float)


def test_evaluate():
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    teacher = nn.Linear(20, 5)
    student = nn.Linear(20, 5)

    trainer = DistillationTrainer(teacher, student)

    x = torch.randn(16, 20)
    y = torch.randint(0, 5, (16,))
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=8)

    metrics = trainer.evaluate(loader, device="cpu")
    assert "student_accuracy" in metrics
    assert "teacher_accuracy" in metrics
    assert "retention_rate" in metrics
    assert 0 <= metrics["student_accuracy"] <= 1
    assert 0 <= metrics["teacher_accuracy"] <= 1
