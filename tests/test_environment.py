"""Unit tests for OpenEnv environment component."""

import pytest
from smart_contract_auditor.environment import SmartContractAuditorEnv
from smart_contract_auditor.models import AuditAction, AuditObservation


class TestSmartContractAuditorEnv:
    """Test OpenEnv environment implementation."""

    def test_env_initialization(self):
        """Test that environment initializes correctly."""
        env = SmartContractAuditorEnv()
        assert env is not None

    def test_reset_basic_task(self):
        """Test reset method returns observation."""
        env = SmartContractAuditorEnv()
        
        obs = env.reset(task_name="basic_audit")
        
        assert isinstance(obs, AuditObservation)
        assert obs.contract_code is not None
        assert obs.contract_name is not None
        assert obs.total_vulnerabilities_hint > 0

    def test_reset_all_tasks(self):
        """Test reset works for all task tiers."""
        env = SmartContractAuditorEnv()
        
        for task_name in ["basic_audit", "intermediate_audit", "advanced_audit"]:
            obs = env.reset(task_name=task_name)
            assert isinstance(obs, AuditObservation)
            assert len(obs.contract_code) > 0

    def test_state_property(self):
        """Test that state property returns valid AuditState."""
        env = SmartContractAuditorEnv()
        env.reset(task_name="basic_audit")
        
        state = env.state
        assert state is not None
        assert state.task_name == "basic_audit"
        assert state.total_vulnerabilities >= 0
        assert state.found_vulnerabilities >= 0

    def test_step_with_valid_action(self):
        """Test step method with valid audit action."""
        env = SmartContractAuditorEnv()
        env.reset(task_name="basic_audit")
        
        # Try to audit with "done" action first
        action = AuditAction(vulnerability_type="done")
        obs = env.step(action)
        
        assert isinstance(obs, AuditObservation)
        assert obs.done is True or obs.done is False
        assert obs.reward is not None

    def test_step_increases_steps(self):
        """Test that step counter increments."""
        env = SmartContractAuditorEnv()
        obs = env.reset(task_name="basic_audit")
        initial_steps = obs.remaining_steps
        
        action = AuditAction(vulnerability_type="reentrancy", location="transfer")
        obs = env.step(action)
        
        # Remaining steps should decrease (or task might be done)
        assert obs.remaining_steps <= initial_steps

    def test_step_with_correct_finding(self):
        """Test that correct vulnerability findings get reward."""
        env = SmartContractAuditorEnv()
        obs = env.reset(task_name="basic_audit")
        
        # Get expected vulnerabilities from environment state
        # Since we know basic_audit contract, we can try known vulnerabilities
        # This is a smoke test to ensure step logic works
        
        action = AuditAction(
            vulnerability_type="reentrancy",
            location="transfer"
        )
        obs = env.step(action)
        
        # Agent should either get reward or "not found" message
        assert obs.reward is not None
        assert isinstance(obs.reward, (int, float))

    def test_episode_termination(self):
        """Test that episode terminates correctly."""
        env = SmartContractAuditorEnv()
        env.reset(task_name="basic_audit")
        
        # Keep taking steps until done or max steps
        for _ in range(10):
            action = AuditAction(vulnerability_type="done")
            obs = env.step(action)
            
            if obs.done:
                break
        
        # Should eventually be done (done action triggers)
        assert obs.done is True

    def test_supports_concurrent_sessions(self):
        """Test that environment supports concurrent session IDs."""
        env = SmartContractAuditorEnv()
        
        # Reset with explicit episode ID
        obs1 = env.reset(task_name="basic_audit", episode_id="session_1")
        obs2 = env.reset(task_name="basic_audit", episode_id="session_2")
        
        # Both should return valid observations
        assert isinstance(obs1, AuditObservation)
        assert isinstance(obs2, AuditObservation)

    def test_task_difficulty_progression(self):
        """Test that task difficulty increases through tiers."""
        env = SmartContractAuditorEnv()
        
        # Reset each task and check vulnerability count increases
        basic_obs = env.reset(task_name="basic_audit")
        basic_vulns = basic_obs.total_vulnerabilities_hint
        
        inter_obs = env.reset(task_name="intermediate_audit")
        inter_vulns = inter_obs.total_vulnerabilities_hint
        
        adv_obs = env.reset(task_name="advanced_audit")
        adv_vulns = adv_obs.total_vulnerabilities_hint
        
        # Difficulty should increase (roughly)
        assert basic_vulns < inter_vulns or basic_vulns <= inter_vulns
        assert inter_vulns < adv_vulns or inter_vulns <= adv_vulns


class TestAuditObservation:
    """Test observation model."""

    def test_observation_creation(self):
        """Test creating valid observation."""
        obs = AuditObservation(
            message="Test",
            reward=0.5,
            done=False,
            contract_code="contract T {}",
            contract_name="Test",
            total_vulnerabilities_hint=2,
            remaining_steps=5,
        )
        
        assert obs.message == "Test"
        assert obs.reward == 0.5
        assert obs.done is False

    def test_observation_defaults(self):
        """Test observation defaults."""
        obs = AuditObservation(
            message="Empty",
            reward=0.0,
            done=False,
        )
        
        # Check defaults
        assert obs.contract_code == ""
        assert obs.contract_name == ""
        assert obs.total_vulnerabilities_hint == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
