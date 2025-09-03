# AI Agent Creator SaaS

Create and manage AI agents with custom tools and configurations using FastAPI, MongoDB, and LangChain.

## Features

- **User Authentication**: Register and login with JWT-based authentication.
- **Agent Management**: Create, update, delete, and list AI agents.
- **Custom Tools**: Add Python functions as tools for agents.
- **Chat API**: Chat with agents, with session and memory support.
- **Public/Private Agents**: Share agents publicly or keep them private.
- **Usage Logging**: Track agent usage and API calls.
- **Health Check**: `/health` endpoint for service status.

## Tech Stack

- **FastAPI**: Web framework for building APIs.
- **MongoDB**: Database for users, agents, sessions, and logs.
- **LangChain**: Framework for LLMs and agent tools.
- **Supported LLMs**: OpenAI, Google, Anthropic.

## Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/yourusername/LangchainCreatedAgent.git
   cd LangchainCreatedAgent
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set environment variables**
   - Update `SECRET_KEY` in `main.py`.
   - Set your MongoDB connection string.

4. **Run the server**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

## API Endpoints

- `POST /auth/register` — Register a new user
- `POST /auth/login` — Login and get JWT token
- `GET /users/me` — Get current user info
- `POST /agents` — Create a new agent
- `GET /agents/me` — List your agents
- `GET /agents/public` — List public agents
- `GET /agents/{agent_id}` — Get agent details
- `PUT /agents/{agent_id}` — Update agent
- `DELETE /agents/{agent_id}` — Delete agent
- `POST /agents/{agent_id}/chat` — Chat with agent
- `GET /health` — Health check

## Usage

1. **Register and login** to get your token.
2. **Create agents** with custom tools and prompts.
3. **Chat** with agents using the chat endpoint.

## Notes

- For production, change all secrets and secure the MongoDB connection.
- Tool code execution is sandboxed only minimally; do not use unsafe code.

