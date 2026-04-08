"""PyTest configuration and fixtures."""

import pytest
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def agent():
    """Fixture: Create a fresh Q-Learning agent for each test."""
    from smart_contract_auditor.agent_learner import AuditorAgent
    return AuditorAgent()


@pytest.fixture
def environment():
    """Fixture: Create a fresh environment for each test."""
    from smart_contract_auditor.environment import SmartContractAuditorEnv
    return SmartContractAuditorEnv()


@pytest.fixture
def sample_contract():
    """Fixture: Provide a sample vulnerable contract."""
    return """
pragma solidity ^0.7.0;

contract VulnerableBank {
    mapping(address => uint) balances;
    
    function deposit() public payable {
        balances[msg.sender] += msg.value;
    }
    
    function withdraw(uint amount) public {
        require(balances[msg.sender] >= amount);
        (bool success, ) = msg.sender.call{value: amount}("");
        require(success);
        balances[msg.sender] -= amount;
    }
}
"""
