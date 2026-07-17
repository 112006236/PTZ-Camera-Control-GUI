import torch
from torch import nn

class SimpleCNN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=(3,3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1,2,2)),  # (D, H, W)
            nn.Conv3d(32, 64, kernel_size=(3,3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2,2,2)),  # 這裡時間也downsample
            nn.Conv3d(64, 128, kernel_size=(3,3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2,2,2)),  # 再縮小
        )

        with torch.no_grad():
            x = torch.zeros(1, in_channels, 64, 18, 32)  # (batch, channels, depth, height, width)
            x = self.encoder(x)
            dim = x.view(1, -1).size(1)

        self.head = nn.Linear(dim, out_channels)

    def forward(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        return self.head(x)

class CRPolicy(nn.Module):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.visual_encoder = SimpleCNN(in_channels=1, out_channels=256)
        self.fc = nn.Sequential(
            nn.Linear(256+2, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def save(self, filepath):
        torch.save(self.state_dict(), filepath)

    def forward(self, batch):
        cnn_inputs = batch['observations']  # (batch, 30, 1, 18, 32)
        cnn_inputs = cnn_inputs.permute(0, 2, 1, 3, 4)  # ➔ (batch, 1, 30, 18, 32)
        state_inputs = batch['states']
        perception_embeds = self.visual_encoder(cnn_inputs)
        fuse_embeds = torch.cat([perception_embeds, state_inputs], dim=-1)
        outputs = self.fc(fuse_embeds)
        return outputs
    
    def act(self, batch):
        outputs = self(batch)
        return dict(
            actions = outputs,
        )