import torch

state = torch.load(
    "models/model.pth",
    map_location="cpu",
    weights_only=True
)

print(state["visual_encoder.encoder.0.weight"].shape)