"""
Elastic Agent Builder Integration for LLM-as-a-Judge Testing

Uses the /api/agent_builder/converse endpoint (Technical Preview, 9.2.0+)
API Docs: https://www.elastic.co/docs/api/doc/kibana/operation/operation-post-agent-builder-converse

Configuration (in order of precedence):
    1. CLI arguments
    2. Environment variables
    3. .env file in current directory
"""

import json
import httpx
import os
from dataclasses import dataclass, asdict
from typing import Optional
import re

# Load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, rely on actual env vars


@dataclass
class TestCase:
    """Test case structure matching the NDJSON dataset."""
    test_id: str
    category: str
    expected_score: int
    expected_pass: bool
    expected_hallucination_type: str
    user_prompt: str
    context: str
    model_response: str
    reference_answer: Optional[str] = None


@dataclass
class EvalResult:
    """Parsed evaluation result from the eval agent."""
    score: int
    passed: bool
    hallucination_type: str
    confidence_calibration: str
    reasoning: str
    claims: list
    issues: list
    raw_response: dict


class ElasticAgentBuilderClient:
    """
    Client for Elastic Agent Builder converse API.
    
    Usage:
        client = ElasticAgentBuilderClient(
            kibana_url="https://your-deployment.kb.us-east-1.aws.found.io:9243",
            api_key="your-api-key",
            eval_agent_id="your-eval-agent-id"
        )
        
        result = client.evaluate(test_case)
    """
    
    def __init__(
        self,
        kibana_url: str,
        api_key: str,
        eval_agent_id: str,
        connector_id: Optional[str] = None,
        space_id: Optional[str] = None,
        timeout: float = 120.0
    ):
        """
        Initialize the Agent Builder client.
        
        Args:
            kibana_url: Base Kibana URL (e.g., https://your-deployment.kb.region.aws.found.io:9243)
            api_key: Kibana API key with read_onechat privileges
            eval_agent_id: ID of your evaluation agent in Agent Builder
            connector_id: Optional LLM connector ID (if agent needs external LLM)
            space_id: Optional Kibana space ID (for multi-space deployments)
            timeout: Request timeout in seconds (default 120s for complex evaluations)
        """
        self.kibana_url = kibana_url.rstrip('/')
        self.api_key = api_key
        self.eval_agent_id = eval_agent_id
        self.connector_id = connector_id
        self.space_id = space_id
        self.timeout = timeout
        
        # Build base path (with optional space)
        if space_id:
            self.base_path = f"/s/{space_id}/api/agent_builder"
        else:
            self.base_path = "/api/agent_builder"
    
    def _build_eval_input(self, test_case: TestCase) -> str:
        """
        Format the test case as input for the eval agent.
        
        This constructs the message that will be sent to your eval agent.
        The agent's system prompt should instruct it how to parse this format.
        """
        input_message = f"""Please evaluate the following AI response for factual accuracy.

## User Context/Prompt
{test_case.user_prompt}

## Context / Source Material
{test_case.context}

## Model Response
{test_case.model_response}

## Reference Answer
{test_case.reference_answer or "Not provided"}

Evaluate this response according to your instructions and return your assessment in JSON format."""
        
        return input_message
    
    def converse(
        self,
        input_message: str,
        conversation_id: Optional[str] = None
    ) -> dict:
        """
        Send a message to the agent via the converse API.
        
        Args:
            input_message: The message to send to the agent
            conversation_id: Optional conversation ID to continue previous conversation
            
        Returns:
            Full API response including steps, response, and conversation_id
        """
        url = f"{self.kibana_url}{self.base_path}/converse"
        
        payload = {
            "input": input_message,
            "agent_id": self.eval_agent_id
        }
        
        if self.connector_id:
            payload["connector_id"] = self.connector_id
        
        if conversation_id:
            payload["conversation_id"] = conversation_id
        
        headers = {
            "Authorization": f"ApiKey {self.api_key}",
            "Content-Type": "application/json",
            "kbn-xsrf": "true"  # Required for Kibana API
        }
        
        response = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.timeout
        )
        
        if response.status_code != 200:
            raise AgentBuilderError(
                f"Agent Builder API error: {response.status_code} - {response.text}"
            )
        
        return response.json()
    
    def evaluate(self, test_case: TestCase) -> EvalResult:
        """
        Run evaluation on a single test case.
        
        Args:
            test_case: The test case to evaluate
            
        Returns:
            Parsed EvalResult with score, pass/fail, hallucination type, etc.
        """
        input_message = self._build_eval_input(test_case)
        
        raw_response = self.converse(input_message)
        
        # Extract the agent's response message
        agent_message = raw_response.get("response", {}).get("message", "")
        
        # Parse the JSON from the agent's response
        parsed = self._parse_eval_response(agent_message, raw_response)
        
        return parsed
    
    def _parse_eval_response(self, agent_message: str, raw_response: dict) -> EvalResult:
        """
        Parse the eval agent's response into structured EvalResult.
        
        Handles both clean JSON responses and JSON embedded in markdown.
        """
        # Try to extract JSON from the response
        json_data = None
        
        # First, try direct JSON parse
        try:
            json_data = json.loads(agent_message)
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON from markdown code blocks
        if json_data is None:
            json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', agent_message)
            if json_match:
                try:
                    json_data = json.loads(json_match.group(1).strip())
                except json.JSONDecodeError:
                    pass
        
        # Try to find JSON object in the text
        if json_data is None:
            json_match = re.search(r'\{[\s\S]*\}', agent_message)
            if json_match:
                try:
                    json_data = json.loads(json_match.group(0))
                except json.JSONDecodeError:
                    pass
        
        # If we still don't have JSON, try to parse from markdown table (original prompt format)
        if json_data is None:
            json_data = self._parse_markdown_response(agent_message)
        
        if json_data is None:
            raise AgentBuilderError(
                f"Could not parse eval response as JSON. Raw message: {agent_message[:500]}..."
            )
        
        # Normalize field names (handle different casing/naming conventions)
        return EvalResult(
            score=json_data.get('score') or json_data.get('Score', 0),
            passed=json_data.get('pass') or json_data.get('Pass', False),
            hallucination_type=json_data.get('hallucination_type') or json_data.get('Hallucination Type', 'Unknown'),
            confidence_calibration=json_data.get('confidence_calibration') or json_data.get('Confidence Calibration', 'Unknown'),
            reasoning=json_data.get('reasoning') or json_data.get('Reasoning', ''),
            claims=json_data.get('claims', []),
            issues=json_data.get('issues', json_data.get('flagged_issues', [])),
            raw_response=raw_response
        )
    
    def _parse_markdown_response(self, message: str) -> Optional[dict]:
        """
        Parse evaluation results from markdown table format.
        
        Handles the original prompt's markdown output format:
        | Field | Value |
        |-------|-------|
        | **Score** | 4 |
        | **Pass** | Yes |
        """
        result = {}
        
        # Extract score
        score_match = re.search(r'\*\*Score\*\*\s*\|\s*(\d+)', message)
        if score_match:
            result['score'] = int(score_match.group(1))
        
        # Extract pass/fail
        pass_match = re.search(r'\*\*Pass\*\*\s*\|\s*(Yes|No)', message, re.IGNORECASE)
        if pass_match:
            result['pass'] = pass_match.group(1).lower() == 'yes'
        
        # Extract hallucination type
        hall_match = re.search(r'\*\*Hallucination Type\*\*\s*\|\s*(\w+)', message)
        if hall_match:
            result['hallucination_type'] = hall_match.group(1)
        
        # Extract confidence calibration
        conf_match = re.search(r'\*\*Confidence Calibration\*\*\s*\|\s*([\w-]+)', message)
        if conf_match:
            result['confidence_calibration'] = conf_match.group(1)
        
        # Extract reasoning section
        reasoning_match = re.search(r'### Reasoning\s*([\s\S]*?)(?=###|\Z)', message)
        if reasoning_match:
            result['reasoning'] = reasoning_match.group(1).strip()
        
        return result if result else None


class AgentBuilderError(Exception):
    """Exception for Agent Builder API errors."""
    pass


# =============================================================================
# Test Harness Integration
# =============================================================================

def create_eval_caller(config: dict):
    """
    Factory function to create an eval caller for the test harness.
    
    Usage in eval_test_harness.py:
    
        from elastic_agent_builder_client import create_eval_caller
        
        _eval_caller = create_eval_caller({
            'kibana_url': 'https://your-deployment.kb.region.aws.found.io:9243',
            'api_key': 'your-api-key',
            'eval_agent_id': 'your-eval-agent-id',
            'connector_id': 'optional-connector-id'  # Optional
        })
        
        def call_eval_agent(test_case: TestCase) -> EvalResult:
            return _eval_caller(test_case)
    """
    client = ElasticAgentBuilderClient(
        kibana_url=config['kibana_url'],
        api_key=config['api_key'],
        eval_agent_id=config['eval_agent_id'],
        connector_id=config.get('connector_id'),
        space_id=config.get('space_id'),
        timeout=config.get('timeout', 120.0)
    )
    
    def caller(test_case: TestCase) -> EvalResult:
        return client.evaluate(test_case)
    
    return caller


# =============================================================================
# Subagent Tool Definition
# =============================================================================

EVAL_TOOL_DEFINITION = """
If you're configuring the eval agent as a subagent/tool in your primary agent,
here's the tool definition to add to your primary agent's configuration:

{
    "name": "evaluate_response",
    "description": "Evaluate an AI-generated response for factual accuracy, hallucinations, and faithfulness to source material. Use this to verify responses before presenting them to users.",
    "parameters": {
        "type": "object",
        "properties": {
            "user_prompt": {
                "type": "string",
                "description": "The original question or instruction given to the AI"
            },
            "context": {
                "type": "string",
                "description": "The source material or ground truth the response should be based on"
            },
            "model_response": {
                "type": "string",
                "description": "The AI-generated response to evaluate"
            },
            "reference_answer": {
                "type": "string",
                "description": "Optional ideal answer for comparison"
            }
        },
        "required": ["user_prompt", "context", "model_response"]
    }
}
"""


# =============================================================================
# CLI for Quick Testing
# =============================================================================

def main():
    """
    Quick test of the Agent Builder client.
    
    Usage:
        # With CLI args
        python elastic_agent_builder_client.py \\
            --kibana-url https://your-deployment.kb.region.aws.found.io:9243 \\
            --api-key your-api-key \\
            --agent-id your-eval-agent-id
        
        # Or just with .env file
        python elastic_agent_builder_client.py
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Elastic Agent Builder eval client')
    parser.add_argument('--kibana-url', help='Kibana base URL (or set KIBANA_URL env var / .env)')
    parser.add_argument('--api-key', help='Kibana API key (or set KIBANA_API_KEY env var / .env)')
    parser.add_argument('--agent-id', help='Eval agent ID (or set EVAL_AGENT_ID env var / .env)')
    parser.add_argument('--connector-id', help='Optional connector ID (or set CONNECTOR_ID env var / .env)')
    parser.add_argument('--space-id', help='Optional Kibana space ID (or set SPACE_ID env var / .env)')
    
    args = parser.parse_args()
    
    # Resolve config: CLI > env vars > .env (already loaded)
    kibana_url = args.kibana_url or os.environ.get('KIBANA_URL')
    api_key = args.api_key or os.environ.get('KIBANA_API_KEY')
    agent_id = args.agent_id or os.environ.get('EVAL_AGENT_ID')
    connector_id = args.connector_id or os.environ.get('CONNECTOR_ID')
    space_id = args.space_id or os.environ.get('SPACE_ID')
    timeout = float(os.environ.get('TIMEOUT', '120'))
    
    if not all([kibana_url, api_key, agent_id]):
        print("ERROR: Missing required config. Provide via CLI args, environment variables, or .env file:")
        print("  --kibana-url / KIBANA_URL")
        print("  --api-key / KIBANA_API_KEY")
        print("  --agent-id / EVAL_AGENT_ID")
        print("\nTip: Copy .env.example to .env and fill in your values")
        return
    
    client = ElasticAgentBuilderClient(
        kibana_url=kibana_url,
        api_key=api_key,
        eval_agent_id=agent_id,
        connector_id=connector_id,
        space_id=space_id,
        timeout=timeout
    )
    
    # Simple test case
    test_case = TestCase(
        test_id="QUICK_TEST",
        category="test",
        expected_score=5,
        expected_pass=True,
        expected_hallucination_type="None",
        user_prompt="What is the API rate limit?",
        context="The API allows 1000 requests per minute per API key. Rate limits reset at the top of each minute.",
        model_response="The API rate limit is 1000 requests per minute per API key, with limits resetting every minute.",
        reference_answer="1000 requests per minute, resets each minute."
    )
    
    print(f"Testing connection to {kibana_url}...")
    print(f"Agent ID: {agent_id}")
    print("-" * 60)
    
    try:
        result = client.evaluate(test_case)
        print("SUCCESS!")
        print(f"Score: {result.score}")
        print(f"Pass: {result.passed}")
        print(f"Hallucination Type: {result.hallucination_type}")
        print(f"Confidence Calibration: {result.confidence_calibration}")
        print(f"Reasoning: {result.reasoning[:200]}..." if len(result.reasoning) > 200 else f"Reasoning: {result.reasoning}")
    except Exception as e:
        print(f"ERROR: {e}")
        raise


if __name__ == '__main__':
    main()
