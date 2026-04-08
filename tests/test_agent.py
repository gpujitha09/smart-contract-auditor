"""Unit tests for Q-Learning agent and related components."""

import numpy as np
import pytest
from smart_contract_auditor.agent_learner import (
    ContractStateEncoder,
    VulnerabilityPredictor,
    QLearningAgent,
    AuditorAgent,
)
from smart_contract_auditor.models import AuditAction, AuditObservation


class TestContractStateEncoder:
    """Test feature extraction from contract code."""

    def test_encoder_initialization(self):
        """Test that encoder initializes with correct number of features."""
        encoder = ContractStateEncoder()
        assert encoder.n_features == 16

    def test_encode_simple_contract(self):
        """Test encoding a simple safe contract."""
        encoder = ContractStateEncoder()
        code = "contract Safe { function test() public {} }"
        features = encoder.encode(code)
        
        assert features.shape == (16,)
        assert features.dtype == np.float32
        assert np.all(features >= 0) and np.all(features <= 1)

    def test_encode_risky_contract(self):
        """Test that risky patterns are detected."""
        encoder = ContractStateEncoder()
        code = "contract Risk { function () { .call(); tx.origin; block.timestamp; } }"
        features = encoder.encode(code)
        
        # Expect non-zero features for detected patterns
        assert np.sum(features[:10]) > 0

    def test_encode_size_normalization(self):
        """Test that contract size is properly normalized."""
        encoder = ContractStateEncoder()
        small_code = "contract T {}"
        large_code = "contract T {" + "x" * 2000 + "}"
        
        small_features = encoder.encode(small_code)
        large_features = encoder.encode(large_code)
        
        # Last feature is normalized size
        assert small_features[-1] < large_features[-1]
        assert large_features[-1] <= 1.0


class TestVulnerabilityPredictor:
    """Test pattern-based vulnerability prediction."""

    def test_predict_reentrancy(self):
        """Test detection of reentrancy patterns."""
        code = "contract R { function f() { .call(); mapping[] state; } }"
        predictions = VulnerabilityPredictor.predict_likely_vulnerabilities(code)
        
        assert len(predictions) > 0
        # Should have reentrancy in predictions
        vuln_types = [v for v, _ in predictions]
        assert "reentrancy" in vuln_types

    def test_predict_empty_contract(self):
        """Test that empty contract has no predictions."""
        code = "contract Empty {}"
        predictions = VulnerabilityPredictor.predict_likely_vulnerabilities(code)
        
        # Empty contract shouldn't have vulnerabilities
        assert len(predictions) == 0 or all(conf == 0.0 for _, conf in predictions)

    def test_predictions_sorted_by_confidence(self):
        """Test that predictions are sorted by confidence (descending)."""
        code = "contract Complex { .call(); tx.origin; selfdestruct(); block.timestamp; }"
        predictions = VulnerabilityPredictor.predict_likely_vulnerabilities(code)
        
        # Should be sorted by confidence descending
        confidences = [conf for _, conf in predictions]
        assert confidences == sorted(confidences, reverse=True)


class TestQLearningAgent:
    """Test Q-Learning agent mechanics."""

    def test_agent_initialization(self):
        """Test that Q-Learning agent initializes correctly."""
        agent = QLearningAgent(n_vulnerability_types=14)
        
        assert agent.n_states == 32
        assert agent.n_actions == 14
        assert agent.q_table.shape == (32, 14)
        assert np.all(agent.q_table == 0)  # Initialized to zero

    def test_state_encoding(self):
        """Test that state encoding produces valid indices."""
        agent = QLearningAgent()
        
        for _ in range(100):
            features = np.random.uniform(0, 1, 16)
            state = agent.encode_state(features)
            
            assert 0 <= state < 32
            assert isinstance(state, int)

    def test_action_selection_exploitation(self):
        """Test greedy action selection (exploitation)."""
        agent = QLearningAgent(n_vulnerability_types=5)
        
        # Set up Q-table so action 2 is best in state 0
        agent.q_table[0, :] = [0, 1, 5, 2, 1]  # Action 2 has highest value
        
        # Without training, should always exploit best action
        actions = [agent.select_action(0, [0, 1, 2, 3, 4], training=False) for _ in range(10)]
        assert all(a == 2 for a in actions)

    def test_action_selection_exploration(self):
        """Test that training mode allows exploration."""
        agent = QLearningAgent(n_vulnerability_types=5)
        
        # Better Q-values for action 2
        agent.q_table[0, :] = [0, 1, 5, 2, 1]
        
        # With training, should occasionally explore (not always pick 2)
        actions = [agent.select_action(0, [0, 1, 2, 3, 4], training=True) for _ in range(100)]
        
        # Should have some exploration (not all action 2)
        assert len(set(actions)) > 1

    def test_q_learning_update(self):
        """Test that Q-Learning update changes Q-values correctly."""
        agent = QLearningAgent(n_vulnerability_types=5)
        
        # Initial Q-value should be zero
        assert agent.q_table[0, 1] == 0
        
        # Update with positive reward
        reward = 0.8
        agent.update(state=0, action=1, reward=reward, next_state=1)
        
        # Q-value should increase
        assert agent.q_table[0, 1] > 0
        
        # Q-value should be roughly: alpha * reward (for zero baseline)
        expected_approx = agent.alpha * reward
        assert abs(agent.q_table[0, 1] - expected_approx) < 0.01

    def test_q_learning_discounting(self):
        """Test that future rewards are properly discounted."""
        agent = QLearningAgent(n_vulnerability_types=5)
        agent.q_table[1, :] = [0, 0, 1.0, 0, 0]  # Best action in next state has value 1.0
        
        reward = 0.0
        agent.update(state=0, action=1, reward=reward, next_state=1)
        
        # Q-value should reflect discounted future value
        # new_q = 0 + alpha * (0 + gamma * 1.0 - 0) = alpha * gamma * 1.0
        expected = agent.alpha * agent.gamma * 1.0
        assert abs(agent.q_table[0, 1] - expected) < 0.01


class TestAuditorAgent:
    """Test high-level auditor agent."""

    def test_auditor_initialization(self):
        """Test that auditor agent initializes correctly."""
        agent = AuditorAgent()
        
        assert agent.q_agent is not None
        assert agent.encoder is not None
        assert agent.predictor is not None
        assert len(agent.vulnerability_actions) > 0
        assert len(agent.vulnerability_names) > 0

    def test_auditor_produces_valid_action(self):
        """Test that auditor produces valid audit actions."""
        agent = AuditorAgent()
        
        # Create observation
        obs = AuditObservation(
            message="Test contract",
            reward=0.0,
            done=False,
            contract_code="contract T {}",
            contract_name="Test",
            total_vulnerabilities_hint=1,
            remaining_steps=5,
        )
        
        # Should produce valid action
        action = agent.audit(obs, training=False)
        assert isinstance(action, AuditAction)
        assert action.vulnerability_type is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
