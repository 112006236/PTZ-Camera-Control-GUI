import torch
from policy import CRPolicy

def main():
    model = CRPolicy()
    model.load_state_dict(torch.load('models/model.pth', map_location='cpu'))
    model.eval()

    print("Column | Action")
    print("-------|-------")
    
    for col in range(32):
        obs_list = []
        for _ in range(64):
            hm = torch.zeros(1, 18, 32)
            hm[0, 9, col] = 1.0
            obs_list.append(hm)
            
        observations = torch.stack(obs_list).unsqueeze(0)
        states = torch.tensor([[0.0, 1.0]])
        
        with torch.no_grad():
            out = model.act({'observations': observations, 'states': states})
            action = out['actions'][0][0].item()
            
        # Also let's check with an empty heatmap (no detections)
        print(f"{col:6d} | {action:+.4f}")

    # Empty heatmap test
    obs_list = []
    for _ in range(64):
        obs_list.append(torch.zeros(1, 18, 32))
    with torch.no_grad():
        out = model.act({'observations': torch.stack(obs_list).unsqueeze(0), 'states': torch.tensor([[0.0, 1.0]])})
        action = out['actions'][0][0].item()
    print(f" EMPTY | {action:+.4f}")

if __name__ == "__main__":
    main()
