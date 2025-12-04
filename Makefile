setup:
	# Install dependencies
	pip install httpx python-dotenv

	# Copy .env from example only if it doesn't already exist
	if [ ! -f .env ]; then cp .env.example .env && echo ".env created from .env.example"; else echo ".env already exists, skipping"; fi
	# Edit .env with your values

test-setup:
	# Test connection
	python elastic_agent_builder_client.py

test-eval-agent:
	# Run test suite
	python eval_test_harness.py --dataset eval_test_dataset.ndjson

test-eval-dry-run:
	python eval_test_harness.py --dataset eval_test_dataset.ndjson --dry-run


post-subagent-tool:
	@set -a; if [ -f .env ]; then . .env; fi; set +a; \
	curl --request POST "$${KIBANA_URL}/api/agent_builder/tools" \
	--header "Authorization: ApiKey $${KIBANA_API_KEY}" \
	--header "Content-Type: application/json" \
	--header "kbn-xsrf: true" \
	--json @kibana-assets/subagent-tool.json


post-eval-agent:
	@set -a; if [ -f .env ]; then . .env; fi; set +a; \
	curl --request POST "$${KIBANA_URL}/api/agent_builder/agents" \
	--header "Authorization: ApiKey $${KIBANA_API_KEY}" \
	--header "Content-Type: application/json" \
	--header "kbn-xsrf: true" \
	--json @kibana-assets/eval-agent.json

post-primary-agent:
	@set -a; if [ -f .env ]; then . .env; fi; set +a; \
	curl --request POST "$${KIBANA_URL}/api/agent_builder/agents" \
	--header "Authorization: ApiKey $${KIBANA_API_KEY}" \
	--header "Content-Type: application/json" \
	--header "kbn-xsrf: true" \
	--json @kibana-assets/primary-agent.json

post-subagent-workflow:
	@set -a; if [ -f .env ]; then . .env; fi; set +a; \
	curl --request POST "$${KIBANA_URL}/api/workflows" \
	--header "Authorization: ApiKey $${KIBANA_API_KEY}" \
	--header "X-Elastic-Internal-Origin: Kibana" \
	--header "Content-Type: application/json" \
	--header "kbn-xsrf: true" \
	--json @kibana-assets/subagent-workflow.json


setup-kibana: post-subagent-workflow post-subagent-tool post-eval-agent post-primary-agent