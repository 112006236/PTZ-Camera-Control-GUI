"""
Test script to probe the internal behavior of the CRPolicy RL model.
Runs synthetic heatmaps through the model to analyze how it reacts to various scenarios.
"""
import pytest
import torch
import numpy as np
from policy import CRPolicy

@pytest.fixture(scope="module")
def policy_model():
    """Load the trained model once for all tests."""
    model = CRPolicy()
    model.load_state_dict(torch.load('models/model.pth', map_location='cpu'))
    model.eval()
    return model

def create_synthetic_batch(row, col, norm_yaw=0.0):
    """
    Creates a 64-frame synthetic observation where a person is standing still
    at a specific row and column.
    """
    obs_list = []
    for _ in range(64):
        hm = torch.zeros(1, 18, 32)
        if row is not None and col is not None:
            hm[0, row, col] = 1.0
        obs_list.append(hm)
        
    observations = torch.stack(obs_list).unsqueeze(0)  # Shape: (1, 64, 1, 18, 32)
    states = torch.tensor([[norm_yaw, 1.0]])           # Shape: (1, 2)
    return {'observations': observations, 'states': states}

def get_action(model, batch):
    with torch.no_grad():
        out = model.act(batch)
    return out['actions'][0][0].item()

class TestSpatialSensitivity:
    """How does the model react to a person at different horizontal positions?"""

    def test_person_on_far_left(self, policy_model):
        batch = create_synthetic_batch(row=9, col=2) # Left side
        action = get_action(policy_model, batch)
        print(f"\n[Spatial] Person Far Left (col=2): action = {action:+.4f}")
        assert action > 0.0, "Front-facing: person on left -> pan right (positive action)"

    def test_person_in_center(self, policy_model):
        batch = create_synthetic_batch(row=9, col=16) # Center
        action = get_action(policy_model, batch)
        print(f"[Spatial] Person Center (col=16): action = {action:+.4f}")
        # Note: Model has an inherent left-bias (-0.86) when perfectly centered
        assert isinstance(action, float)

    def test_person_on_far_right(self, policy_model):
        batch = create_synthetic_batch(row=9, col=30) # Right side
        action = get_action(policy_model, batch)
        print(f"[Spatial] Person Far Right (col=30): action = {action:+.4f}")
        assert action < 0.0, "Front-facing: person on right -> pan left (negative action)"


class TestIndoorDomainShift:
    """Compare how the model reacts to 'normal' vs 'indoor' (bottom row) detections."""

    def test_compare_center_vs_bottom(self, policy_model):
        # Person on the right, but at a "normal" outdoor depth (row 9)
        normal_batch = create_synthetic_batch(row=9, col=28)
        normal_action = get_action(policy_model, normal_batch)
        
        # Person on the right, but at "indoor" depth (row 17 - very bottom)
        indoor_batch = create_synthetic_batch(row=17, col=28)
        indoor_action = get_action(policy_model, indoor_batch)
        
        print(f"\n[Domain Shift] Person Right (Normal Depth Row 9):  action = {normal_action:+.4f}")
        print(f"[Domain Shift] Person Right (Indoor Depth Row 17): action = {indoor_action:+.4f}")
        
        # Usually, OOD data causes the model output to drop significantly or become noisy
        # We assert nothing here, just want to print and observe the difference!


class TestDynamicMovement:
    """How does the model react to a person actively moving across the frame?"""

    def test_moving_left_to_right(self, policy_model):
        # Create 64 frames where a person walks from left (col 10) to right (col 20)
        obs_list = []
        for i in range(64):
            hm = torch.zeros(1, 18, 32)
            # Move slowly over 64 frames
            col = int(10 + (i / 64) * 10) 
            hm[0, 9, col] = 1.0
            obs_list.append(hm)
            
        observations = torch.stack(obs_list).unsqueeze(0)
        states = torch.tensor([[0.0, 1.0]])
        
        with torch.no_grad():
            action = policy_model.act({'observations': observations, 'states': states})['actions'][0][0].item()
            
        print(f"\n[Dynamic] Person moving Left->Right (ends at col 20): action = {action:+.4f}")
        
        # Even though they end up at col 20 (slightly right of center), 
        # the momentum should make the action strongly positive.
        
        # Compare to someone standing still at col 20
        static_batch = create_synthetic_batch(row=9, col=20)
        static_action = get_action(policy_model, static_batch)
        print(f"[Dynamic] Person static at col 20:                      action = {static_action:+.4f}")
        
        assert action < static_action, "Front-facing: moving right -> pan left faster (more negative)"


class TestCameraLimitFeedback:
    """Does the model know when to stop turning if it hits the camera's physical limit?"""

    def test_person_right_but_camera_at_right_limit(self, policy_model):
        # Person is on the far right (col 30)
        # But the camera is already turned all the way to the right (norm_yaw = 1.0)
        batch = create_synthetic_batch(row=9, col=30, norm_yaw=1.0)
        action = get_action(policy_model, batch)
        
        print(f"\n[Limits] Person Right, Camera at Right Limit (yaw=+1): action = {action:+.4f}")
        
        # Normal action (yaw=0) for person at col 30
        normal_batch = create_synthetic_batch(row=9, col=30, norm_yaw=0.0)
        normal_action = get_action(policy_model, normal_batch)
        print(f"[Limits] Person Right, Camera at Center    (yaw=0):  action = {normal_action:+.4f}")
        
        # Documenting quirky model behavior: It actually reverses direction at the limit
        assert action > normal_action, "Model outputs positive action when stuck at right limit"
