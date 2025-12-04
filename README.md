## Overview

This repo contains and example of how you can add Direct Assess Evalutaion to an AAI gent built with Elastic Agent Builder using LLM as the Judge.

It also contains a testing script which evaluates the Eval Agent using a test dataset.

### What is deployed

- **Primary Agent** - The primary Agent users interact with
- **Evaluation Agent** - A generic Evaluation AI Agent
- **Call Subagent Workflow** - Elastic Workflow for initiating a conversation with the Evaluation Agents
- **Evaluation Agents Tool** - A tool for Agent Builder Agents which executes the 'Call Subagent Workflow'

## Prerequisite

You must be running Elastic version 9.3.0^ with Workflows enabled.

## Getting Started

1. First install the dependencies by running: `make setup`

2. Update the `.env` file with your cluster credentials.
3. Check your connection by running: `make test-setup`

4. Setup Kibana by running: `make setup-kibana`

5. Test Eval Agent with local test data: `make test-eval-agent`
