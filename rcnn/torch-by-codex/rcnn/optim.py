import torch
from torch.optim.optimizer import ParamsT


class CaffeSGD(torch.optim.Optimizer):
    """Caffe v0.999 stores learning-rate-scaled updates in its momentum history."""

    def __init__(self, params: ParamsT, momentum: float = 0.9) -> None:
        super().__init__(params, {"momentum": momentum, "weight_decay": 0.0})

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad.add(parameter, alpha=group["weight_decay"])
                state = self.state[parameter]
                if "history" not in state:
                    state["history"] = torch.zeros_like(parameter)
                history = state["history"]
                history.mul_(group["momentum"]).add_(gradient, alpha=group["lr"])
                parameter.add_(history, alpha=-1)
