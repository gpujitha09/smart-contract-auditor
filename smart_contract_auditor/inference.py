"""
LLM-based Inference for Smart Contract Security Auditor.

Uses Hugging Face Inference Router (FREE) - do NOT use paid OpenAI API.
Models: Qwen, Llama, Mistral via HF token.

Structured stdout logs follow the [START], [STEP], [END] format.
"""

import os
import json
import textwrap
import requests
from typing import List, Optional, Tuple

from .config import config
from .models import AuditAction
from .environment import SmartContractAuditorEnv
from .contracts import TASK_NAMES

# ── Configuration ─────────────────────────────────────────────
API_KEY = config.HF_TOKEN
API_BASE_URL = config.API_BASE_URL
MODEL_NAME = config.MODEL_NAME
BENCHMARK = config.BENCHMARK_NAME
TEMPERATURE = config.TEMPERATURE
MAX_TOKENS = config.MAX_TOKENS
SUCCESS_SCORE_THRESHOLD = config.SUCCESS_SCORE_THRESHOLD

SYSTEM_PROMPT = textwrap.dedent("""\
You are an expert Solidity smart contract security auditor.

TASK: Analyze the provided smart contract and identify security vulnerabilities.

For each vulnerability, respond in EXACTLY this JSON format (one per response):
{
  "vulnerability_type": "<type>",
  "location": "<function_name>",
  "severity": "<critical|high|medium|low>",
  "fix_suggestion": "<brief description of fix>"
}

VALID VULNERABILITY TYPES:
reentrancy, integer_overflow, access_control, unchecked_return, tx_origin,
selfdestruct, timestamp_dependence, front_running, delegatecall,
denial_of_service, precision_loss, flash_loan, oracle_manipulation,
uninitialized_storage

When you have found ALL vulnerabilities, respond with exactly:
{"vulnerability_type": "done", "location": "", "severity": "", "fix_suggestion": ""}

RULES:
- Report ONE vulnerability per response
- Use the exact function name from the code for "location"
- Be precise with vulnerability type — use the valid types listed above
- Provide a concrete fix suggestion
""").strip()


# ── Logging helpers ───────────────────────────────────────────
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ── LLM interaction with retry logic ──────────────────────────────────────────
def query_hf_model(prompt: str, max_retries: int = 3) -> str:
    """
    Query Hugging Face Inference Router with exponential backoff retry logic.
    
    Uses HF's free inference router (no paid OpenAI API).
    Automatically retries on transient failures (rate limits, timeouts).
    
    Args:
        prompt: Input prompt for model
        max_retries: Maximum number of retry attempts (default: 3)
        
    Returns:
        str: Generated text or empty dict ({"vulnerability_type": "done"}) on failure
    """
    import time
    
    api_url = f"{config.API_BASE_URL}/{config.MODEL_NAME}"
    headers = {"Authorization": f"Bearer {config.HF_TOKEN}"}
    
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": config.MAX_TOKENS,
            "temperature": config.TEMPERATURE,
            "top_p": 0.95,
            "do_sample": True,
        }
    }
    
    # Exponential backoff: 1s, 2s, 4s, etc.
    for attempt in range(max_retries):
        try:
            response = requests.post(
                api_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            
            # Handle rate limiting gracefully
            if response.status_code == 429:  # Too Many Requests
                wait_time = 2 ** attempt  # Exponential backoff
                print(
                    f"  [LLM RATE LIMITED] Retrying in {wait_time}s (attempt {attempt+1}/{max_retries})",
                    flush=True
                )
                time.sleep(wait_time)
                continue
            
            # Raise exception for other HTTP errors
            response.raise_for_status()
            
            # Parse successful response
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("generated_text", "")
            elif isinstance(result, dict):
                return result.get("generated_text", "")
            return str(result)
            
        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(
                    f"  [LLM TIMEOUT] Retrying in {wait_time}s (attempt {attempt+1}/{max_retries})",
                    flush=True
                )
                time.sleep(wait_time)
                continue
            else:
                print(f"  [LLM ERROR] Timeout after {max_retries} attempts", flush=True)
                return '{"vulnerability_type": "done"}'
                
        except requests.exceptions.ConnectionError:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(
                    f"  [LLM CONNECTION ERROR] Retrying in {wait_time}s (attempt {attempt+1}/{max_retries})",
                    flush=True
                )
                time.sleep(wait_time)
                continue
            else:
                print(f"  [LLM ERROR] Connection failed after {max_retries} attempts", flush=True)
                return '{"vulnerability_type": "done"}'
                
        except Exception as e:
            print(f"  [LLM ERROR] {type(e).__name__}: {str(e)[:100]}", flush=True)
            return '{"vulnerability_type": "done"}'
    
    # Should not reach here, but fallback just in case
    return '{"vulnerability_type": "done"}'


def parse_llm_response(text: str) -> AuditAction:
    """Parse LLM JSON response into an AuditAction."""
    text = text.strip()
    # Try to find JSON in the response
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start:end])
            return AuditAction(
                vulnerability_type=data.get("vulnerability_type", "done"),
                location=data.get("location", ""),
                severity=data.get("severity", ""),
                fix_suggestion=data.get("fix_suggestion", ""),
            )
        except json.JSONDecodeError:
            pass
    # Fallback: signal done
    return AuditAction(vulnerability_type="done")


# ── Run one task ──────────────────────────────────────────────
def run_task(task_name: str, env: SmartContractAuditorEnv) -> float:
    """Run a single audit task using HF LLM, return final score."""
    log_start(task=task_name, env=config.BENCHMARK_NAME, model=config.MODEL_NAME)

    obs = env.reset(task_name=task_name)
    rewards: List[float] = []
    step_num = 0
    done = False
    score = 0.0

    # Build initial prompt
    initial_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Audit the following Solidity contract.\n"
        f"It has {obs.total_vulnerabilities_hint} known vulnerability(ies).\n\n"
        f"Contract name: {obs.contract_name}\n"
        f"```solidity\n{obs.contract_code}\n```\n\n"
        f"Find vulnerability #1:"
    )

    llm_response = query_hf_model(initial_prompt)

    while not done and step_num < 20:  # safety cap
        step_num += 1
        
        action = parse_llm_response(llm_response)

        # Take step
        error_str = None
        try:
            obs = env.step(action)
            reward = obs.reward if obs.reward is not None else 0.0
            done = obs.done
        except Exception as e:
            error_str = str(e)
            reward = 0.0
            done = True

        rewards.append(reward)

        action_str = f"audit('{action.vulnerability_type}','{action.location}')"
        log_step(step=step_num, action=action_str, reward=reward, done=done, error=error_str)

        if done:
            score = reward
            break

        # Follow-up prompt
        follow_up_prompt = (
            f"Feedback: {obs.message}\n"
            f"Remaining steps: {obs.remaining_steps}\n"
            f"Find the next vulnerability(s), or respond with done when finished."
        )
        
        llm_response = query_hf_model(follow_up_prompt)

    success = score >= config.SUCCESS_SCORE_THRESHOLD
    log_end(success=success, steps=step_num, score=score, rewards=rewards)
    return score


# ── Helper for dashboard ───────────────────────────────────────
def run_task_with_llm(
    contract_code: str,
    contract_name: str,
    max_findings: int = 10,
) -> Tuple[List[dict], str]:
    """
    Audit a custom contract using LLM.
    Used by dashboard.
    
    Returns:
        (findings_list, summary_message)
    """
    findings = []
    
    initial_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Contract name: {contract_name}\n\n"
        f"```solidity\n{contract_code}\n```\n\n"
        f"Find vulnerability #1:"
    )
    
    llm_response = query_hf_model(initial_prompt)
    action = parse_llm_response(llm_response)
    
    step = 1
    while step <= max_findings and action.vulnerability_type.lower() != "done":
        findings.append({
            "type": action.vulnerability_type,
            "location": action.location,
            "severity": action.severity,
            "fix": action.fix_suggestion,
        })
        
        step += 1
        
        follow_up = f"Find vulnerability #{step}, or respond with done if complete:"
        llm_response = query_hf_model(follow_up)
        action = parse_llm_response(llm_response)
    
    summary = f"Found {len(findings)} vulnerabilities"
    return findings, summary
def main():
    """Run LLM-based inference on all tasks using HF Inference Router."""
    env = SmartContractAuditorEnv()

    print(f"{'='*60}", flush=True)
    print(f"Smart Contract Security Auditor — LLM Inference", flush=True)
    print(f"Model: {config.MODEL_NAME}", flush=True)
    print(f"API:   {config.API_BASE_URL}", flush=True)
    print(f"Using HF Inference Router (FREE - no paid OpenAI API)", flush=True)
    print(f"{'='*60}\n", flush=True)

    total_score = 0.0
    for task_name in TASK_NAMES:
        print(f"\n--- Task: {task_name} ---\n", flush=True)
        score = run_task(task_name, env)
        total_score += score

    avg_score = total_score / len(TASK_NAMES) if TASK_NAMES else 0.0
    print(f"\n{'='*60}", flush=True)
    print(f"Overall average score: {avg_score:.3f}", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
